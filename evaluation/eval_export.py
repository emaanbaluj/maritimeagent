"""Export plot-ready CSV data to results/plot_data/. Data only, no figures. Rerun as more games finish."""
import collections, csv, glob, json, math, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from eval_overall import load, rank
OUT = Path('results/plot_data'); OUT.mkdir(exist_ok=True)
def write(name, header, rows):
    rows = list(rows)
    with open(OUT / name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f'{name}: {len(rows)} rows')
us = lambda r: r['companies']['Company1']
cols = ['trades', 'scenario', 'seed', 'income', 'payments', 'fuel', 'penalty', 'won', 'bids', 'rank']
def row(k, r):
    c = us(r); return [k[2], k[0], k[1], round(c['income']), round(c['payments']), round(c['fuel']), round(c['penalty']),
                       c['won'], r['candidate_diagnostics']['bids'], rank(r)]
FIELDS = {'no_reckless': ('sim-mix-final_noreckless', {'Preliminary': 'prelim', 'Integration': 'trimmed', 'Final': 'value_first'}),
          'reckless': ('sim-final-3way', {'Preliminary': 'prelim', 'Integration': 'trimmed', 'Final': 'group1'})}
rows = []
for field, (folder, versions) in FIELDS.items():
    data = {v: load(folder, c) for v, c in versions.items()}
    for k in sorted(set.intersection(*map(set, data.values()))):
        rows += [[field, v] + row(k, data[v][k]) for v in data]
write('versions_by_game.csv', ['field', 'version'] + cols, rows)

# Beliefs by month, averaged over games
acc = collections.defaultdict(list)
for field, (folder, versions) in FIELDS.items():
    for k, r in load(folder, versions['Final']).items():
        for m in r['belief_trace']:
            for name, b in m['rivals'].items(): acc[(field, k[2], name, m['month'])].append([*b['k'], b['reckless'], b['q']])
write('beliefs_by_month.csv', ['field', 'trades', 'rival', 'month', 'games', 'p_aggressive', 'p_rational', 'p_conservative', 'p_reckless', 'stay_out_rate'],
      ([*k, len(v)] + [round(st.mean(x), 4) for x in zip(*v)] for k, v in sorted(acc.items())))

# From the logged games
L = 'sim-eval-noreckless'
NAMES = {'full': 'Full agent', 'nolearn': 'No belief updates', 'nostay': 'No stay-out model', 'plancost': 'Plan cost only',
         'expcost': 'Expected-cost bid', 'greedy': 'One insertion order', 'multistart': 'No annealing'}
full, rows = load(L, 'eval_full'), []
for c, name in NAMES.items():
    for k, r in sorted(load(L, f'eval_{c}').items()):
        if k in full: rows.append([name] + row(k, r) + [round(us(r)['income'] - us(full[k])['income']), r['candidate_diagnostics'].get('unscheduled_awards', 0)])
write('ablations_by_game.csv', ['variant'] + cols + ['income_minus_full', 'unscheduled'], rows)
bins, out, source = collections.defaultdict(list), collections.defaultdict(lambda: [0, 0, []]), collections.defaultdict(lambda: [0, 0., 0., 0])
ngames = collections.Counter(k[2] for k in full)
for k, r in full.items():
    for m in json.load(open(f'results/{L}/eval_full__{k[0]}__s{k[1]}__t{k[2]}/trades.json')):
        for x in m['trades']:
            rivals = x['rival_bids']; low = min(rivals.values(), default=math.inf)
            if x['pred']: bins[(k[2], min(9, int(10 * x['pred'][1])))].append((x['pred'][1], low > x['pred'][2]))
            for n in x['capable']: out[(k[2], n)][0] += n not in rivals; out[(k[2], n)][1] += 1
            if x['bid'] is not None and x['winner']:
                if x['winner'] == 'Company1': kind = 'won contested' if set(rivals) - {'Company0'} else 'won alone'
                else: kind = 'lost, floor raised' if x['plan_cost'] is not None and x['plan_cost'] < min(low, x['safe_cost'] - 1e-6) else 'lost, other'
                s = source[(k[2], kind)]; s[0] += 1
                if x['winner'] == 'Company1':
                    s[1] += x['payment']
                    if x['real_cost'] is not None: s[2] += x['payment'] - x['real_cost']; s[3] += 1
    for n, b in r['belief_trace'][-1]['rivals'].items(): out[(k[2], n)][2].append(b['q'])
write('win_chance_calibration.csv', ['trades', 'bin', 'count', 'mean_predicted', 'actual_rate'],
      ([t, f'{b / 10:.1f}-{b / 10 + .1:.1f}', len(v), round(st.mean(p for p, _ in v), 4), round(st.mean(a for _, a in v), 4)] for (t, b), v in sorted(bins.items())))
write('stay_out_learned_vs_real.csv', ['trades', 'rival', 'learned_final_month', 'real'],
      ([*k, round(st.mean(v[2]), 4), round(v[0] / v[1], 4)] for k, v in sorted(out.items()) if v[1] and v[2]))
write('income_sources.csv', ['trades', 'outcome', 'games', 'trades_per_game', 'payment_per_trade', 'margin_per_trade'],
      ([*k, ngames[k[0]], round(v[0] / ngames[k[0]], 2)] + ([round(v[1] / v[0]), round(v[2] / max(1, v[3]))] if k[1].startswith('won') else ['', '']) for k, v in sorted(source.items())))
