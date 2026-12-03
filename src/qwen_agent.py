"""Call a hosted Qwen model for code generation and repair."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request


class QwenError(RuntimeError):
    """A safe-to-display configuration or request error."""


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        # Never forward an Authorization header to a redirect destination.
        return None


def validate_base_url(base_url):
    parts = urllib.parse.urlsplit(base_url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise QwenError("QWEN_BASE_URL must use HTTPS (HTTP is allowed only on localhost).")
    if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise QwenError("QWEN_BASE_URL must contain only a service origin and API path.")
    if base_url.rstrip("/").endswith("/chat/completions"):
        raise QwenError("Use the API base URL, without /chat/completions.")
    return base_url.rstrip("/")


def extract_code(response_text):
    """Remove a single Markdown code fence without running or rewriting code."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response_text, re.DOTALL)
    return (blocks[0] if blocks else response_text).strip() + "\n"


CONFIG_NAMES = {"QWEN_BASE_URL", "QWEN_MODEL", "QWEN_API_KEY", "QWEN_TEMPERATURE",
                "QWEN_MAX_TOKENS", "QWEN_TIMEOUT_SECONDS", "QWEN_INPUT_USD_PER_MILLION",
                "QWEN_OUTPUT_USD_PER_MILLION"}


def read_config(config_file=None):
    """Read literal key=value settings, never shell commands or substitutions.

    Environment values take precedence. The private file is optional and is
    never copied into logs or into a candidate execution container.
    """
    settings = {}
    if config_file is not None and Path(config_file).exists():
        path = Path(config_file)
        if path.stat().st_mode & 0o077:
            raise QwenError("Private configuration must have permissions 600; run chmod 600 .env.")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            raise QwenError("Unable to read the private configuration file as UTF-8.") from None
        for line_number, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                raise QwenError(f"Invalid private configuration syntax at line {line_number}.")
            name, value = line.split("=", 1)
            name, value = name.strip(), value.strip()
            if name not in CONFIG_NAMES:
                raise QwenError(f"Unrecognized private configuration setting at line {line_number}.")
            if value.startswith(("'", '"')):
                if len(value) < 2 or value[-1] != value[0]:
                    raise QwenError(f"Unclosed private configuration quote at line {line_number}.")
                value = value[1:-1]
            settings[name] = value
    settings.update({name: os.environ[name] for name in CONFIG_NAMES if name in os.environ})
    return settings


def number_from_env(name, default, minimum=0, settings=None):
    try:
        value = float((os.environ if settings is None else settings).get(name, default))
    except ValueError:
        raise QwenError(f"{name} must be a number.") from None
    if not math.isfinite(value) or value < minimum:
        raise QwenError(f"{name} must be finite and at least {minimum}.")
    return value


def public_prompt(problem):
    """Build from an explicit allowlist; hidden tests/solutions are never used."""
    return (f"Task: {problem['task_id']}\n\n{problem['prompt']}\n\n"
            f"Required function: {problem['entry_point']}\n\n"
            "Visible tests (these do not cover every case):\n"
            + "\n".join(problem["visible_tests"]))


class QwenAgent:
    def __init__(self, base_url, model, api_key, temperature=0.2, max_tokens=1024,
                 timeout=90, input_price=None, output_price=None):
        self.base_url = validate_base_url(base_url)
        if not model.strip() or not api_key.strip():
            raise QwenError("QWEN_MODEL and QWEN_API_KEY must be configured.")
        if not 0 <= temperature <= 2 or not 1 <= max_tokens <= 16384 or not 1 <= timeout <= 300:
            raise QwenError("Use temperature 0..2, max_tokens 1..16384, and timeout 1..300 seconds.")
        self.model = model
        self._api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.input_price = input_price
        self.output_price = output_price
        self.last_request = None

    @classmethod
    def from_env(cls, config_file=None):
        settings = read_config(config_file)
        names = ("QWEN_BASE_URL", "QWEN_MODEL", "QWEN_API_KEY")
        missing = [name for name in names if not settings.get(name, "").strip()]
        if missing:
            raise QwenError("Set " + ", ".join(missing) + ". Never paste a key into a trajectory or commit it.")
        if any("YOUR_" in settings[name] or "REPLACE_" in settings[name] for name in names):
            raise QwenError("Replace the placeholder endpoint, model ID, and key in the private configuration.")
        input_price = settings.get("QWEN_INPUT_USD_PER_MILLION")
        output_price = settings.get("QWEN_OUTPUT_USD_PER_MILLION")
        if bool(input_price) != bool(output_price):
            raise QwenError("Set both token prices, or leave both unset.")
        tokens = number_from_env("QWEN_MAX_TOKENS", "1024", 1, settings)
        if not tokens.is_integer():
            raise QwenError("QWEN_MAX_TOKENS must be an integer.")
        return cls(*(settings[name] for name in names),
                   temperature=number_from_env("QWEN_TEMPERATURE", "0.2", settings=settings),
                   max_tokens=int(tokens), timeout=number_from_env("QWEN_TIMEOUT_SECONDS", "90", 1, settings),
                   input_price=number_from_env("QWEN_INPUT_USD_PER_MILLION", "0", settings=settings) if input_price else None,
                   output_price=number_from_env("QWEN_OUTPUT_USD_PER_MILLION", "0", settings=settings) if output_price else None)

    def complete(self, messages, seed=None, max_tokens=None):
        decoding = {"temperature": self.temperature,
                    "max_tokens": max_tokens or self.max_tokens}
        if seed is not None:
            decoding["seed"] = seed
        payload = {"model": self.model, "messages": messages, **decoding}
        self.last_request = {"requested_model": self.model, "messages": messages,
                             "decoding": decoding}
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + self._api_key,
                     "Content-Type": "application/json"}, method="POST")
        # Explicitly disable redirects and environment proxy inheritance.
        opener = urllib.request.build_opener(NoRedirects(), urllib.request.ProxyHandler({}))
        start = time.monotonic()
        try:
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(2_000_001)
        except urllib.error.HTTPError as error:
            # Provider error bodies can echo request data; do not log them.
            status_code = error.code
            error.close()
            raise QwenError(f"Qwen HTTP {status_code}; check endpoint, model access, quota, and key.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise QwenError("Qwen request failed or timed out; no automatic retry was made.") from None
        latency = time.monotonic() - start
        if len(raw) > 2_000_000:
            raise QwenError("Qwen response exceeded the 2 MB limit.")
        try:
            result = json.loads(raw)
            choice = result["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty content")
        except (ValueError, KeyError, TypeError, IndexError):
            raise QwenError("Qwen returned an invalid chat-completion response.") from None
        usage = result.get("usage") or {}
        cost = None
        if self.input_price is not None and self.output_price is not None:
            if isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
                cost = (usage["prompt_tokens"] * self.input_price
                        + usage["completion_tokens"] * self.output_price) / 1_000_000
        return {"code": extract_code(content), "messages": messages,
                "raw_response": content, "model": result.get("model", self.model),
                "requested_model": self.model, "usage": usage,
                "latency_seconds": latency, "cost_usd": cost,
                "cost_basis": "token estimate from configured prices" if cost is not None else "unavailable",
                "decoding": decoding, "finish_reason": choice.get("finish_reason"),
                "response_id": result.get("id"),
                "system_fingerprint": result.get("system_fingerprint")}

    def generate_solution(self, problem, seed=None):
        messages = [
            {"role": "system", "content": "Write a complete Python 3.11 solution with the required function, using only the standard library. Return only Python code, including necessary imports. Do not include tests or call input()."},
            {"role": "user", "content": public_prompt(problem)},
        ]
        return self.complete(messages, seed=seed)

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        messages = [
            {"role": "system", "content": "Repair the Python 3.11 solution using only the problem and visible feedback. Use only the standard library. Return the complete corrected Python file, including imports. Do not include tests or call input()."},
            {"role": "user", "content": public_prompt(problem) + "\n\nCurrent code:\n" + code
             + "\n\nVisible feedback:\n" + json.dumps(visible_feedback, ensure_ascii=False)},
        ]
        return self.complete(messages, seed=seed)


def generate_solution(problem):
    return QwenAgent.from_env().generate_solution(problem)


def repair_solution(problem, code, visible_feedback):
    return QwenAgent.from_env().repair_solution(problem, code, visible_feedback)


def main():
    parser = argparse.ArgumentParser(description="Validate Qwen configuration without printing credentials.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Optional private literal configuration file")
    parser.add_argument("--ping", action="store_true", help="Make one small, potentially billable request; execute no code.")
    args = parser.parse_args()
    try:
        agent = QwenAgent.from_env(args.env_file)
        print("Qwen configuration is valid. Requested model:", agent.model)
        if args.ping:
            result = agent.complete([{"role": "user", "content": "Reply with OK."}], max_tokens=8)
            print("Endpoint responded. Reported model:", result["model"])
            print("Usage:", json.dumps(result["usage"]))
    except QwenError as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
