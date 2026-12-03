"""Run the synthetic policy comparison and save results and figures."""
import argparse
import csv
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from recovery import Settings, run_episode, DEBUG_TRANSITIONS

POLICIES = ('submit_now', 'fixed_retry', 'three_retries', 'fixed_escalation',
            'rollback_rule', 'one_step_voi', 'short_lookahead', 'pomdp')
LABELS = {
    'submit_now': 'Submit now', 'fixed_retry': 'Fixed retry (2)',
    'three_retries': 'Fixed retry (3)', 'fixed_escalation': 'Fixed escalation',
    'rollback_rule': 'Fixed rollback', 'one_step_voi': 'One-step VoI',
    'short_lookahead': 'Lookahead (2)', 'pomdp': 'POMDP (5)',
}


def wilson_interval(successes, total):
    """95% binomial interval; return None when there is no denominator."""
    if total == 0:
        return None
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2))
    return [max(0, center - radius / denominator),
            min(1, center + radius / denominator)]


def summarize(records):
    summary = {}
    for policy in POLICIES:
        rows = [r for r in records if r['policy'] == policy]
        if not rows:
            continue
        recovery_n = sum(r['initially_incorrect'] for r in rows)
        recovered = sum(r['recovered'] for r in rows)
        summary[policy] = {
            'n': len(rows), 'success_rate': mean(r['correct'] for r in rows),
            'success_ci95': wilson_interval(sum(r['correct'] for r in rows), len(rows)),
            'recovery_n': recovery_n,
            'recovery_rate': recovered / recovery_n if recovery_n else None,
            'recovery_ci95': wilson_interval(recovered, recovery_n),
        }
        for field in ('reward', 'cost', 'actions', 'tests', 'debugs', 'rollbacks', 'asks'):
            summary[policy]['mean_' + field] = mean(r[field] for r in rows)
    return summary


def paired_comparison(records, first, second, draws=2000):
    """Resample complete seed pairs, preserving within-task dependence."""
    left = {r['seed']: r for r in records if r['policy'] == first}
    right = {r['seed']: r for r in records if r['policy'] == second}
    seeds = sorted(left.keys() & right.keys())
    answer = {'first': first, 'second': second, 'n': len(seeds),
              'bootstrap_draws': draws, 'bootstrap_seed': 837}
    rng = random.Random(837)
    for field in ('correct', 'cost', 'reward'):
        differences = [left[s][field] - right[s][field] for s in seeds]
        means = sorted(mean(rng.choices(differences, k=len(seeds))) for _ in range(draws))
        answer[field + '_difference'] = mean(differences)
        answer[field + '_difference_ci95'] = [means[int(.025 * draws)],
                                               means[int(.975 * draws) - 1]]
    answer['identical_action_traces'] = sum(left[s]['trace'] == right[s]['trace']
                                           for s in seeds)
    return answer


def save_csv(path, records):
    columns = ['policy', 'seed', 'correct', 'reward', 'cost', 'actions', 'tests',
               'debugs', 'rollbacks', 'asks', 'initially_incorrect', 'recovered',
               'initial_state_for_grading_only', 'final_state_for_grading_only']
    extras = sorted({key for row in records for key in row}
                    - set(columns) - {'trace'})
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns + extras, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def run_main(n):
    return [run_episode(policy, seed, Settings(), save_trace=True)
            for policy in POLICIES for seed in range(n)]


def run_human_sensitivity(n):
    summaries, records = [], []
    for accuracy in (.55, .75, .95):
        for cost in (.3, .9, 1.5):
            settings = Settings(human_accuracy=accuracy, human_cost=cost)
            rows = [run_episode('pomdp', seed + 100000, settings) for seed in range(n)]
            metadata = {'accuracy': accuracy, 'human_cost': cost}
            records.extend(dict(r, **metadata) for r in rows)
            summaries.append(dict(summarize(rows)['pomdp'], **metadata))
    return summaries, records


def run_model_shift(n):
    cases = {
        'correct_model': Settings(),
        'pessimistic_repair': Settings(
            model_debug=((.80, .15, .05), (.03, .35, .62), (.01, .09, .90)),
            model_alternative_debug=((.80, .15, .05), (.10, .30, .60), (.02, .08, .90))),
        'uninformative_tests': Settings(model_test_pass=(.80, .75, .70)),
    }
    summaries, records = [], []
    for case, settings in cases.items():
        rows = [run_episode('pomdp', seed + 200000, settings) for seed in range(n)]
        records.extend(dict(r, case=case) for r in rows)
        summaries.append(dict(summarize(rows)['pomdp'], case=case))
    return summaries, records


def run_ablations(n):
    cases = {
        'default': Settings(),
        'no_rollback_bonus': Settings(model_alternative_debug=DEBUG_TRANSITIONS,
                                      environment_alternative_debug=DEBUG_TRANSITIONS),
        'no_human': Settings(allow_human=False),
    }
    summaries, records = [], []
    for case, settings in cases.items():
        for policy in ('one_step_voi', 'short_lookahead', 'pomdp'):
            rows = [run_episode(policy, seed + 300000, settings) for seed in range(n)]
            records.extend(dict(r, case=case) for r in rows)
            summaries.append(dict(summarize(rows)[policy], policy=policy, case=case))
    return summaries, records


def plot_results(summary, human, shift, ablations, figures):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9})
    names = list(summary)
    rates = [100 * summary[k]['success_rate'] for k in names]
    errors = [[100 * (summary[k]['success_rate'] - summary[k]['success_ci95'][0])
               for k in names],
              [100 * (summary[k]['success_ci95'][1] - summary[k]['success_rate'])
               for k in names]]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.bar(range(len(names)), rates, yerr=errors, capsize=3)
    ax.set_xticks(range(len(names)), [LABELS[k] for k in names], rotation=25, ha='right')
    ax.set(ylabel='Final correctness (%)', ylim=(0, 105),
           title='Synthetic simulation: correctness (95% Wilson intervals)')
    fig.tight_layout()
    fig.savefig(figures / 'success_rate.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    # Group exactly overlapping aggregate points, based on current data.
    # Do not assume that two planning methods will always be identical.
    groups = {}
    for name in names:
        row = summary[name]
        point = (row['mean_cost'], row['success_rate'] * 100)
        groups.setdefault(point, []).append(LABELS[name])
    for point, labels in groups.items():
        ax.scatter(*point, s=55, label=' / '.join(labels))
    ax.legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
    ax.set(xlabel='Mean action cost (arbitrary simulated units)',
           ylabel='Final correctness (%)', ylim=(0, 105),
           title='Synthetic simulation: reliability and action cost')
    ax.margins(x=.25)
    fig.tight_layout()
    fig.savefig(figures / 'tradeoff.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1))
    for accuracy in (.55, .75, .95):
        rows = [r for r in human if r['accuracy'] == accuracy]
        for ax, field in zip(axes, ('mean_asks', 'success_rate')):
            ax.plot([r['human_cost'] for r in rows], [r[field] for r in rows],
                    marker='o', label=f'Accuracy {accuracy:.2f}')
            ax.set_xlabel('Simulated human cost')
    axes[0].set_ylabel('Requests per episode')
    axes[1].set_ylabel('Final correctness (fraction)')
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7)
    fig.suptitle('Synthetic simulation: noisy diagnostic help')
    fig.tight_layout()
    fig.savefig(figures / 'human_sensitivity.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    ax.bar([r['case'] for r in shift], [r['mean_reward'] for r in shift])
    ax.set(ylabel='Mean reward', title='Synthetic simulation: incorrect planner assumptions')
    fig.tight_layout()
    fig.savefig(figures / 'model_shift.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    cases = ('default', 'no_rollback_bonus', 'no_human')
    for index, policy in enumerate(('one_step_voi', 'short_lookahead', 'pomdp')):
        rows = [next(r for r in ablations if r['case'] == c and r['policy'] == policy)
                for c in cases]
        ax.bar([i + (index - 1) * .23 for i in range(len(cases))],
               [r['success_rate'] * 100 for r in rows], width=.23, label=LABELS[policy])
    ax.set_xticks(range(len(cases)), ['Default', 'No rollback repair bonus', 'No human'])
    ax.set(ylabel='Final correctness (%)', ylim=(0, 105),
           title='Synthetic simulation: assumptions and action ablations')
    ax.legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(figures / 'ablations.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=160)
    parser.add_argument('--sensitivity-episodes', type=int, default=36)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'results/audited_simulation')
    args = parser.parse_args()
    if min(args.episodes, args.sensitivity_episodes) < 1:
        parser.error('Episode counts must be positive')
    results = args.output_dir.resolve()
    figures = results / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    records = run_main(args.episodes)
    summary = summarize(records)
    human, human_records = run_human_sensitivity(args.sensitivity_episodes)
    shift, shift_records = run_model_shift(args.sensitivity_episodes)
    ablations, ablation_records = run_ablations(args.sensitivity_episodes)
    comparisons = [paired_comparison(records, 'pomdp', other)
                   for other in ('three_retries', 'one_step_voi', 'short_lookahead')]
    data = {
        'experiment_type': 'SYNTHETIC_SIMULATION_NOT_REAL_LLM',
        'revision': 'audited_v2', 'settings': asdict(Settings()),
        'main': summary, 'paired_comparisons': comparisons,
        'human_sensitivity': human, 'model_shift': shift, 'ablations': ablations,
        'notes': {
            'reward': '+10 correct / -10 incorrect minus action costs',
            'cost_units': 'arbitrary simulated units, not dollars/tokens/time',
            'seeds': 'main: 0..N-1; human: 100000+; shift: 200000+; ablation: 300000+',
            'pairing': 'Shared initial state and independent nth-action RNG streams per seed',
            'uncertainty': 'Wilson correctness/recovery intervals; paired percentile bootstrap, 2000 draws, seed 837',
            'human': 'No real humans: noisy hidden-state diagnostic labels',
            'rollback': 'Original checkpoint; default has assumed alternative repair bonus',
            'no_rollback_bonus': 'Both actual and assumed post-rollback transitions equal ordinary repair',
            'one_step_voi': 'One observation then best terminal submit/repair/rollback; replans after each action',
            'short_lookahead': 'Generic depth-2 planning; old results called this myopic_voi',
            'model': 'Hand-chosen parameters; known dynamics except in model-shift conditions',
            'testing': 'Each simulated test is a fresh noisy signal, not rerunning identical deterministic tests',
            'held_out': 'No learned parameters or real coding tasks; seeds are simulation evaluation draws',
        },
    }
    for filename, rows in [('episodes.csv', records), ('human_sensitivity_episodes.csv', human_records),
                           ('model_shift_episodes.csv', shift_records), ('ablation_episodes.csv', ablation_records)]:
        save_csv(results / filename, rows)
    (results / 'summary.json').write_text(json.dumps(data, indent=2) + '\n')
    (results / 'trajectories.json').write_text(json.dumps(records, indent=2) + '\n')
    plot_results(summary, human, shift, ablations, figures)
    print('AUDITED SYNTHETIC SIMULATION (NOT QWEN)')
    for name, row in summary.items():
        print(f"{name:20s} n={row['n']} correct={100 * row['success_rate']:.1f}% "
              f"cost={row['mean_cost']:.2f} reward={row['mean_reward']:.2f}")
    print(f'Results and figures: {results}')


if __name__ == '__main__':
    main()
