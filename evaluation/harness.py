"""Repeatable external-simulator evaluation (Python standard library only).

Create manifests: python evaluation/harness.py init --out experiments
Run: python evaluation/harness.py run --manifest experiments/dev.json
     --agent group1.py --runner path/to/mable_adapter.py --out results/baseline
Compare: python evaluation/harness.py compare results/baseline results/candidate

Runner contract: a Python script accepts --request PATH --result PATH. Request
JSON contains agent (absolute path), case, and protocol_version. It must run the
specified MABLE scenario and write {income: number, penalty: nonnegative number}.
Optional diagnostics are retained. Exceptions/nonzero exits/timeouts fail cases.
The adapter must freeze exogenous trades/initial fleets independently of agent
randomness; merely seeding a shared random generator is NOT sufficient pairing.
Use public simulator APIs. External process isolation belongs to this harness,
never to the submitted agent. Supply the course MABLE wheel before integration.

Development is for tuning, validation for occasional selection, test for the
final frozen comparison. Repeatedly tuning against test invalidates holdout claims.
The bootstrap interval measures scenario uncertainty, not a proof of optimality.
"""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def make_manifest(split, count=10):
    offset = {'dev': 1000, 'validation': 2000, 'test': 3000}[split]
    # Each seed is an independent block; strata within it remain paired.
    return {'protocol_version': 1, 'split': split, 'cases': [
        {'id': f'{split}-{seed}-{size}-{profile}', 'block': seed,
         'seed': seed, 'months': 12, 'trades_per_auction': size,
         'fleet': {'suezmax': 1, 'aframax': 1, 'vlcc': 1},
         'second_opponent': 'arch_enemy' if size >= 50 else 'scheduler',
         'opponents': profile, 'callback_timeout_seconds': 60}
        for seed in range(offset, offset + count)
        for size in (20, 50, 140)
        for profile in ('standard', 'low_markup', 'high_markup')]}


def make_tournament_manifest(split, count=10):
    """A separate suite; rotations stay in the same statistical seed block."""
    offset = {'dev': 4000, 'validation': 5000, 'test': 6000}[split]
    fleet_pool = [{'suezmax': 0, 'aframax': 1, 'vlcc': 0},
                  {'suezmax': 1, 'aframax': 1, 'vlcc': 1},
                  {'suezmax': 2, 'aframax': 2, 'vlcc': 2}]
    lineups = {'dev': [('cost', 'selective'), ('cost', 'switching')],
               'validation': [('selective', 'switching'), ('cost', 'selective')],
               'test': [('selective', 'switching'), ('switching', 'switching')]}
    cases = []
    for seed in range(offset, offset + count):
        for size in (20, 50, 140):
            for lineup, policies in enumerate(lineups[split]):
                for rotation in range(3):
                    assigned = [fleet_pool[(slot + rotation) % 3] for slot in range(3)]
                    cases.append({'id': f'{split}-{seed}-{size}-lineup{lineup}-rotation{rotation}',
                                  'block': seed, 'seed': seed, 'months': 12,
                                  'trades_per_auction': size, 'fleet': assigned[0],
                                  'fleet_assignments': assigned, 'rotation': rotation,
                                  'opponents': 'standard', 'opponent_policies': list(policies),
                                  'callback_timeout_seconds': 60})
    return {'protocol_version': 1, 'split': split, 'suite': 'tournament-v1', 'cases': cases}


def income_ranks(incomes):
    """Descending income, exact ties share the average occupied rank."""
    if not incomes or any(not math.isfinite(x) for x in incomes.values()):
        raise ValueError('finite company incomes required')
    return {name: 1 + sum(x > value for x in incomes.values())
            + (sum(x == value for x in incomes.values()) - 1) / 2
            for name, value in incomes.items()}


def validate_metrics(value):
    if not isinstance(value, dict):
        raise ValueError('metrics must be a JSON object')
    for key in ('income', 'penalty'):
        x = value.get(key)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f'{key} must be a finite number')
    if value['penalty'] < 0:
        raise ValueError('penalty must be nonnegative')
    return value


def validate_manifest(manifest):
    if manifest.get('protocol_version') != 1 or not manifest.get('cases'):
        raise ValueError('expected protocol version 1 and nonempty cases')
    ids = []
    for case in manifest['cases']:
        ids.append(case['id'])
        for key in ('seed', 'block'):
            if not isinstance(case[key], int) or isinstance(case[key], bool) or case[key] < 0:
                raise ValueError(f'{key} must be a nonnegative integer')
        for key in ('months', 'trades_per_auction', 'callback_timeout_seconds'):
            if not isinstance(case[key], int) or isinstance(case[key], bool) or case[key] <= 0:
                raise ValueError(f'{key} must be a positive integer')
        assignments = case.get('fleet_assignments', [case['fleet']] * 3)
        if len(assignments) != 3 or assignments[0] != case['fleet']:
            raise ValueError('three fleet assignments required, candidate fleet first')
        for fleet in assignments:
            if (set(fleet) != {'suezmax', 'aframax', 'vlcc'} or
                    any(type(x) is not int or x < 0 for x in fleet.values()) or sum(fleet.values()) == 0):
                raise ValueError('fleets must contain nonnegative counts and at least one vessel')
        if 'opponent_policies' in case:
            if len(case['opponent_policies']) != 2 or any(
                    p not in ('cost', 'selective', 'switching', 'insertion') for p in case['opponent_policies']):
                raise ValueError('two supported opponent policies required')
        if sorted(case.get('company_order',[0,1,2])) != [0,1,2]:
            raise ValueError('company_order must permute [0,1,2]')
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate case identifiers')
    return manifest


def run(args):
    started = time.monotonic()
    manifest = validate_manifest(read(args.manifest))
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError('timeout must be positive and finite')
    agent, runner = Path(args.agent).resolve(), Path(args.runner).resolve()
    metadata = {'manifest': manifest, 'agent_sha256': digest(agent),
                'agent_class': getattr(args, 'agent_class', None),
                'runner_sha256': digest(runner), 'python': sys.version,
                'harness_sha256': digest(__file__), 'timeout_seconds': args.timeout,
                'status': 'running'}
    out = Path(args.out).resolve()
    rows = []
    if getattr(args,'resume',False) and out.exists():
        previous = read(out / 'run.json')
        if any(previous.get(k) != v for k,v in metadata.items() if k != 'status'):
            raise ValueError('cannot resume: manifest, source, environment or settings changed')
        if digest(out/'agent.py') != metadata['agent_sha256']:
            raise ValueError('saved agent changed')
        rows = read(out/'results.json') if (out/'results.json').exists() else []
        if [r['case'] for r in rows] != manifest['cases'][:len(rows)]:
            raise ValueError('invalid resume prefix')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'agent.py').write_bytes(agent.read_bytes())
        (out / 'runner.py').write_bytes(runner.read_bytes())
    write(out / 'run.json', metadata)
    for index, case in enumerate(manifest['cases'][len(rows):],start=len(rows)):
        if time.monotonic()-started+args.timeout > getattr(args,'budget_seconds',math.inf):
            return False  # Keep status running; resume continues the same prefix.
        folder = out / f'case-{index:04d}'
        attempt = 0
        while folder.exists():
            attempt += 1
            folder = out / f'case-{index:04d}-attempt{attempt}'
        folder.mkdir()
        request, result = folder / 'request.json', folder / 'result.json'
        write(request, {'protocol_version': 1, 'agent': str(out / 'agent.py'), 'case': case,
                        'agent_class': getattr(args, 'agent_class', None)})
        start = time.monotonic()
        row = {'case': case, 'status': 'failed'}
        try:
            if digest(runner) != metadata['runner_sha256']:
                raise ValueError('runner changed during experiment')
            env = dict(os.environ, PYTHONHASHSEED=str(case['seed'] % 4294967296))
            with (folder / 'stdout.log').open('w', encoding='utf-8') as stdout, \
                 (folder / 'stderr.log').open('w', encoding='utf-8') as stderr:
                subprocess.run([sys.executable, str(runner), '--request', str(request),
                                '--result', str(result)], cwd=folder, stdout=stdout,
                               stderr=stderr, timeout=args.timeout, check=True, env=env)
            if digest(runner) != metadata['runner_sha256']:
                raise ValueError('runner changed during experiment')
            row.update(metrics=validate_metrics(read(result)), status='ok')
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            row['error'] = str(exc)
        row['seconds'] = time.monotonic() - start
        rows.append(row)
        write(out / 'results.json', rows)
        print(case['id'], row['status'], flush=True)
    metadata['status'] = 'complete'
    write(out / 'run.json', metadata)
    return not any(r['status'] != 'ok' for r in rows)


def compare(base, candidate, resamples=10000):
    if resamples < 100:
        raise ValueError('at least 100 bootstrap samples required')
    bm, cm = read(Path(base) / 'run.json'), read(Path(candidate) / 'run.json')
    if bm['status'] != 'complete' or cm['status'] != 'complete':
        raise ValueError('cannot compare incomplete runs')
    if bm['manifest'] != cm['manifest'] or bm['runner_sha256'] != cm['runner_sha256']:
        raise ValueError('comparison requires identical scenarios and runner')
    for key in ('python', 'harness_sha256', 'timeout_seconds'):
        if bm.get(key) != cm.get(key):
            raise ValueError(f'comparison requires identical {key}')
    br, cr = read(Path(base) / 'results.json'), read(Path(candidate) / 'results.json')
    expected = bm['manifest']['cases']
    if [r['case'] for r in br] != expected or [r['case'] for r in cr] != expected:
        raise ValueError('missing, duplicate or reordered cases')
    failures = {'baseline': sum(r['status'] != 'ok' for r in br),
                'candidate': sum(r['status'] != 'ok' for r in cr)}
    if any(failures.values()):
        return {'decision': 'inconclusive: repair failures and rerun', 'failures': failures}
    blocks, deltas, penalties = {}, [], []
    for b, c in zip(br, cr):
        validate_metrics(b['metrics']); validate_metrics(c['metrics'])
        for key in ('scenario_sha256', 'simulator_sha256', 'resources_sha256', 'environment','audit_sha256'):
            if b['metrics'].get(key) != c['metrics'].get(key):
                raise ValueError(f'Unpaired simulator inputs: {key}')
        delta = c['metrics']['income'] - b['metrics']['income']
        deltas.append(delta)
        blocks.setdefault(str(b['case']['block']), []).append(delta)
        penalties.append(c['metrics']['penalty'] - b['metrics']['penalty'])
    values = list(blocks.values())
    if len(values) < 2:
        return {'decision': 'inconclusive: need at least two independent seed blocks'}
    rng = random.Random(982451653)
    boot = sorted(statistics.mean(x for block in rng.choices(values, k=len(values)) for x in block)
                  for _ in range(resamples))
    lo, hi = boot[int(.025 * resamples)], boot[int(.975 * resamples)]
    penalty_delta = statistics.mean(penalties)
    decision = ('inconclusive: fewer than 10 independent seed blocks' if len(values) < 10 else
                'promising improvement' if lo > 0 and penalty_delta <= 0 else
                'worse income' if hi < 0 else
                'penalty regression' if penalty_delta > 0 else 'inconclusive')
    report = {'decision': decision, 'cases': len(deltas), 'independent_seed_blocks': len(values),
            'mean_income_difference': statistics.mean(deltas),
            'seed_block_bootstrap_95_percent_interval': [lo, hi],
            'fraction_cases_improved': sum(d > 0 for d in deltas) / len(deltas),
            'mean_penalty_difference': penalty_delta,
            'worst_case_income_difference': min(deltas),
            'baseline_mean_income': statistics.mean(r['metrics']['income'] for r in br),
            'candidate_mean_income': statistics.mean(r['metrics']['income'] for r in cr),
            'candidate_max_seconds': max(r['seconds'] for r in cr),
            'baseline_mean_seconds': statistics.mean(r['seconds'] for r in br),
            'candidate_mean_seconds': statistics.mean(r['seconds'] for r in cr)}
    if all('rank' in r['metrics'] for r in br + cr):
        rank_blocks = {}
        for b, c in zip(br, cr):
            rank_blocks.setdefault(str(b['case']['block']), []).append(c['metrics']['rank'] - b['metrics']['rank'])
        rank_values = list(rank_blocks.values())
        rank_rng = random.Random(982451653)
        rank_boot = sorted(statistics.mean(x for block in rank_rng.choices(rank_values, k=len(rank_values))
                                           for x in block) for _ in range(resamples))
        report['rank'] = {
            'baseline_mean': statistics.mean(r['metrics']['rank'] for r in br),
            'candidate_mean': statistics.mean(r['metrics']['rank'] for r in cr),
            'difference_candidate_minus_baseline': statistics.mean(x for block in rank_values for x in block),
            'bootstrap_95_percent_interval': [rank_boot[int(.025 * resamples)], rank_boot[int(.975 * resamples)]],
            'interpretation': 'negative difference is better; income verdict above is separate'}
    report['by_auction_size'] = {str(size): {
        'mean_income_difference': statistics.mean(d for d, r in zip(deltas, br) if r['case']['trades_per_auction'] == size)
    } for size in sorted({r['case']['trades_per_auction'] for r in br})}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init'); init.add_argument('--out', required=True)
    init.add_argument('--tournament', action='store_true')
    run_parser = commands.add_parser('run')
    for name in ('manifest', 'agent', 'runner', 'out'):
        run_parser.add_argument('--' + name, required=True)
    run_parser.add_argument('--timeout', type=float, default=3600)
    run_parser.add_argument('--agent-class', default=None)
    run_parser.add_argument('--resume', action='store_true')
    run_parser.add_argument('--budget-seconds', type=float, default=math.inf)
    cmp = commands.add_parser('compare'); cmp.add_argument('baseline'); cmp.add_argument('candidate')
    args = parser.parse_args()
    if args.command == 'init':
        out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
        for split in ('dev', 'validation', 'test'):
            factory = make_tournament_manifest if args.tournament else make_manifest
            write(out / f'{split}.json', factory(split))
    elif args.command == 'run':
        if not run(args):
            raise SystemExit(1)
    else:
        print(json.dumps(compare(args.baseline, args.candidate), indent=2))


if __name__ == '__main__':
    main()
