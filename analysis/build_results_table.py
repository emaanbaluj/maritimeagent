"""Flatten our local test games (results/*/*/result.json) into one row per game, for the report.

Usage:
    python3 analysis/build_results_table.py [results_dir] [out_csv]

Defaults read results/ (written by evaluation/tournament_sim.py; not in git, about 2 GB) and write
analysis/our_test_results.csv. Each row is our agent's (Company1's) outcome in one game. score is the
prelim marking rule within the game: best income = 100, mean income = 65. Standard library only.
"""
import csv
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(ROOT, 'analysis', 'our_test_results.csv')

COLUMNS = ['experiment', 'field', 'candidate', 'scenario', 'seed', 'trades', 'companies',
           'rank', 'score', 'income', 'payments', 'fuel', 'penalty', 'won', 'undelivered', 'paid_reserve',
           'bids', 'unscheduled_awards', 'inform_max_seconds', 'wall_seconds']


def score(companies, name='Company1'):
    incomes = [c['income'] for c in companies.values()]
    best, mean = max(incomes), statistics.mean(incomes)
    if best - mean < 1e-9:
        return 100.0
    return 65 + 35 * (companies[name]['income'] - mean) / (best - mean)


def rows(results_dir):
    for path in sorted(glob.glob(os.path.join(results_dir, '*', '*', 'result.json'))):
        try:
            with open(path) as handle:
                game = json.load(handle)
            me = game['companies']['Company1']
        except (OSError, ValueError, KeyError):
            continue                                    # crashed or unfinished game
        diagnostics = game.get('candidate_diagnostics', {})
        inform = game.get('candidate_call_seconds', {}).get('inform', {})
        yield {
            'experiment': os.path.basename(os.path.dirname(os.path.dirname(path))),
            'field': game.get('field', ''),
            'candidate': game.get('candidate', ''),
            'scenario': game.get('scenario', ''),
            'seed': game.get('seed', ''),
            'trades': game.get('trades', ''),
            'companies': len(game['companies']),
            'rank': me.get('rank', ''),
            'score': round(score(game['companies']), 2),
            'income': round(me.get('income', 0.0), 1),
            'payments': round(me.get('payments', 0.0), 1),
            'fuel': round(me.get('fuel', 0.0), 1),
            'penalty': round(me.get('penalty', 0.0), 1),
            'won': me.get('won', ''),
            'undelivered': me.get('undelivered', ''),
            'paid_reserve': me.get('paid_reserve', ''),
            'bids': diagnostics.get('bids', ''),
            'unscheduled_awards': diagnostics.get('unscheduled_awards', ''),
            'inform_max_seconds': inform.get('max', ''),
            'wall_seconds': round(game.get('wall_seconds', 0.0), 1),
        }


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else RESULTS
    out = sys.argv[2] if len(sys.argv) > 2 else OUT
    count = 0
    with open(out, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows(results_dir):
            writer.writerow(row)
            count += 1
    print(f'{count} games -> {out}')


if __name__ == '__main__':
    main()
