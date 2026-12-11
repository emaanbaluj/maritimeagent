"""One small CSV per plot, with averages and 95% bootstrap intervals. Data only. Run after eval_export.py."""
import collections, csv, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from eval_overall import ci
D = Path('results/plot_data'); OUT = D / 'ready'; OUT.mkdir(exist_ok=True)
read = lambda n: list(csv.DictReader(open(D / n)))
def write(name, header, rows):
    with open(OUT / name, 'w', newline='') as f: csv.writer(f).writerows([header] + rows)
    print(f'\n{name}'); [print('  ', *r, sep=' | ') for r in [header] + rows]
V, T = ['Preliminary', 'Integration', 'Final'], ['20', '50', '140']
games = [r for r in read('versions_by_game.csv') if r['field'] == 'no_reckless']
get = lambda v, t, c: [float(r[c]) for r in games if r['version'] == v and r['trades'] == t]
rows = []
for t in T:
    row = [t]
    for v in V:
        x = get(v, t, 'rank'); lo, hi = ci(x); m = st.mean(x); row += [round(m, 2), round(m - lo, 2), round(hi - m, 2)]
    rows.append(row)
write('plot1_rank.csv', ['trades'] + [h for v in V for h in (v, v + ' err down', v + ' err up')], rows)
B = {(r['field'], r['trades'], r['rival'], int(r['month'])): r for r in read('beliefs_by_month.csv')}
write('plot2_beliefs_50_trades.csv', ['month', 'Reckless rival: reckless', '50% markup rival: conservative', 'Rival bidding at cost: conservative'],
      [[m, B['reckless', '50', 'Reckless', m]['p_reckless'], B['no_reckless', '50', 'Margin150', m]['p_conservative'],
        B['no_reckless', '50', 'Pro1', m]['p_conservative']] for m in range(1, 14)])
write('plot5_payments_fuel.csv', ['trades', 'version', 'mean payments (k)', 'mean fuel (k)', 'mean penalty (k)', 'mean trades won'],
      [[t, v] + [round(st.mean(get(v, t, c)) / d, 1) for c, d in (('payments', 1000), ('fuel', 1000), ('penalty', 1000), ('won', 1))] for t in T for v in V])
A = collections.defaultdict(list)
for r in read('ablations_by_game.csv'):
    if r['variant'] != 'Full agent': A[r['trades'], r['variant']].append(float(r['income_minus_full']) / 1000)
rows = []
for (t, v), x in sorted(A.items(), key=lambda i: (int(i[0][0]), i[0][1])):
    if len(x) >= 5:
        lo, hi = ci(x); m = st.mean(x); rows.append([t, v, len(x), round(m, 2), round(m - lo, 2), round(hi - m, 2), round(st.median(x), 2)])
write('plot3_ablations.csv', ['trades', 'variant', 'games', 'mean income change (k)', 'err down', 'err up', 'median'], rows)
