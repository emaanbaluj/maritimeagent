"""Sequential, resumable local campaign. No validation/test tuning automation.

Example: .venv/Scripts/python evaluation/campaign.py --stage screen --hours 8
Run validation only after explicitly choosing finalists on development evidence.
"""
import argparse
import copy
from argparse import Namespace
import itertools
from pathlib import Path
import sys
import time

try:
    from .harness import run, read, write, make_tournament_manifest, compare
except ImportError:
    from harness import run, read, write, make_tournament_manifest, compare

VARIANTS = {'half':'CompanyHalf','robust':'Company1','standalone':'CompanyStandalone',
            'prior':'CompanyPrior','learned':'CompanyLearned'}


def release_resource_copies(run_directory):
    # Each completed variant otherwise retains ~9 GB of identical resource files.
    # Keep all logs, scenarios, results and source snapshots; the original archive
    # and its recorded SHA256 remain the reproducible source of these six files.
    names = ('ports.csv','precomputed_routes.pickle','routing_graph_world_mask.pkl',
             'time_transition_distribution.csv','port_cargo_weight_distribution.csv',
             'port_trade_frequency_distribution.csv')
    root = run_directory.resolve()
    for folder in root.glob('case-*'):
        for name in names:
            path = folder / name
            if path.is_file() and path.resolve().is_relative_to(root):
                path.unlink()


def manifest(stage):
    split = 'dev' if stage in ('smoke','screen') else stage
    count = 1 if stage == 'smoke' else 3 if stage == 'screen' else 10
    data = make_tournament_manifest(split,count)
    # No multiplication by six orders: balance all six across independent blocks,
    # preserving paired comparisons and rotating candidate order across fleet runs.
    orders = list(itertools.permutations(range(3)))
    for index,case in enumerate(data['cases']):
        case['company_order'] = list(orders[(case['seed']+case['rotation']) % 6])
    if stage in ('validation','test'):
        extra = []
        for case in data['cases']:
            if '-lineup1-' in case['id']:
                heldout = copy.deepcopy(case)
                heldout['id'] += '-insertion'
                heldout['opponent_policies'] = ['cost','insertion']
                extra.append(heldout)
        data['cases'].extend(extra)
    if stage == 'smoke':
        data['cases'] = [data['cases'][1],data['cases'][5],data['cases'][14]]
        data['cases'][0].update(months=3,trades_per_auction=20)
        data['cases'][1].update(months=7,trades_per_auction=5)
        data['cases'][2].update(months=1,trades_per_auction=140)
    data['stage'] = stage
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke','screen','validation','test'),required=True)
    parser.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=['robust','prior','learned'])
    parser.add_argument('--hours',type=float,default=8)
    parser.add_argument('--out',default=None)
    args = parser.parse_args()
    if not 0 < args.hours <= 8:
        parser.error('hours must be positive and at most eight')
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out or root/'results'/f'campaign-{args.stage}').resolve()
    out.mkdir(parents=True,exist_ok=True)
    path = out/'manifest.json'
    expected = manifest(args.stage)
    if path.exists() and read(path) != expected:
        raise ValueError('campaign manifest changed; choose a new output directory')
    if not path.exists():
        write(path,expected)
    deadline = time.monotonic()+args.hours*3600
    for variant in args.variants:
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            print('Campaign stopped: time budget exhausted before all variants completed.')
            return 1
        ok = run(Namespace(manifest=path,agent=root/'bidding_agent.py',runner=root/'evaluation/mable_adapter.py',
                           out=out/variant,agent_class=VARIANTS[variant],timeout=300,
                           resume=True,budget_seconds=remaining))
        release_resource_copies(out/variant)
        if not ok:
            print('Campaign stopped: inspect failed cases or resume a budget-limited run.')
            return 1
    reports = {}
    for variant in args.variants:
        if variant == args.variants[0]:
            continue
        if (out/variant/'run.json').exists() and read(out/variant/'run.json')['status'] == 'complete':
            reports[variant] = compare(out/args.variants[0],out/variant)
    write(out/'comparisons.json',reports)
    return 0


if __name__ == '__main__':
    sys.exit(main())
