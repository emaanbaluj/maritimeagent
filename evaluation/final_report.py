"""Score the simulated final (tournament_sim.py --field final) like the real tournament.

Per game, Company1 (the candidate) gets:
  rank    its income rank among all 23 companies (1 = best)
  score   the spec's scaling: best income = 100, cohort average = 65, linear in between
Scenarios are weighted by how often each role came up in the prelim (FINAL_WEIGHTS),
so e.g. "one rival has the big fleet" counts 22 times as much as "we have the big fleet".

    .venv/bin/python evaluation/final_report.py results/sim-final
"""
import collections
import glob
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('tournament_sim', HERE / 'tournament_sim.py')
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
WEIGHTS = sim.FINAL_WEIGHTS


def score(companies, name='Company1'):
    incomes = [c['income'] for c in companies.values()]
    best, mean = max(incomes), statistics.mean(incomes)
    if best - mean < 1e-9:
        return 100.0
    return 65 + 35 * (companies[name]['income'] - mean) / (best - mean)


def load(out):
    games = collections.defaultdict(dict)   # candidate -> (scenario, seed, trades) -> row
    for path in glob.glob(str(Path(out) / '*' / 'result.json')):
        r = json.load(open(path))
        me = r['companies']['Company1']
        games[r['candidate']][(r['scenario'], r['seed'], r['trades'])] = {
            'rank': me['rank'], 'score': score(r['companies']), 'income': me['income'],
            'n': len(r['companies']), 'go_big': r.get('candidate_diagnostics', {}).get('go_big_bids', 0)}
    return games


def weighted(rows, key, sizes=None):
    """Weighted mean over scenarios (prelim weights), equal weight per size, mean over seeds."""
    by = collections.defaultdict(list)
    for (scenario, seed, trades), row in rows.items():
        if sizes is None or trades in sizes:
            by[(scenario, trades)].append(row[key])
    total = weight = 0.0
    for (scenario, trades), values in by.items():
        w = WEIGHTS.get(scenario, 0)
        total += w * statistics.mean(values)
        weight += w
    return total / weight if weight else float('nan')


def main(out):
    games = load(out)
    if not games:
        print('no results yet')
        return
    sizes = sorted({k[2] for rows in games.values() for k in rows})
    print(f'Simulated final ({out}): rank among {next(iter(next(iter(games.values())).values()))["n"]} '
          f'companies, score 100 = best income, 65 = average. Weighted like the prelim.\n')
    print(f'{"candidate":10} {"games":>5} {"avg rank":>9} {"score":>7}   ' +
          '   '.join(f'{"t" + str(s) + " rank/score":>16}' for s in sizes))
    for name, rows in sorted(games.items()):
        per_size = '   '.join(f'{weighted(rows, "rank", {s}):8.2f} /{weighted(rows, "score", {s}):6.1f}' for s in sizes)
        print(f'{name:10} {len(rows):5} {weighted(rows, "rank"):9.2f} {weighted(rows, "score"):7.1f}   {per_size}')

    print('\nAverage rank by scenario (all sizes and seeds; weight = share of real runs):')
    scenarios = sorted({k[0] for rows in games.values() for k in rows}, key=lambda s: -WEIGHTS.get(s, 0))
    names = sorted(games)
    print(f'{"scenario":20} {"weight":>6} ' + ' '.join(f'{n:>9}' for n in names))
    for scenario in scenarios:
        cells = []
        for name in names:
            ranks = [row['rank'] for k, row in games[name].items() if k[0] == scenario]
            cells.append(f'{statistics.mean(ranks):9.2f}' if ranks else f'{"-":>9}')
        print(f'{scenario:20} {WEIGHTS.get(scenario, 0):6} ' + ' '.join(cells))

    if 'group1' in games:
        for name in names:
            if name == 'group1':
                continue
            common = sorted(games['group1'].keys() & games[name].keys())
            if not common:
                continue
            diffs = [games[name][k]['income'] - games['group1'][k]['income'] for k in common]
            ranks = [games['group1'][k]['rank'] - games[name][k]['rank'] for k in common]
            print(f'\n{name} vs group1 on the same {len(common)} games: better income in {sum(d > 1 for d in diffs)}, '
                  f'same in {sum(abs(d) <= 1 for d in diffs)}, worse in {sum(d < -1 for d in diffs)}; '
                  f'total {sum(diffs):+,.0f}; rank better in {sum(r > 0 for r in ranks)}, worse in {sum(r < 0 for r in ranks)}')
            for k, d in zip(common, diffs):
                if abs(d) > 1:
                    print(f'    {k[0]:18} s{k[1]} t{k[2]:<3} {games["group1"][k]["income"]:10,.0f} -> '
                          f'{games[name][k]["income"]:10,.0f} ({d:+,.0f})  rank {games["group1"][k]["rank"]} -> '
                          f'{games[name][k]["rank"]}  go-big bids {games[name][k]["go_big"]}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/sim-final')
