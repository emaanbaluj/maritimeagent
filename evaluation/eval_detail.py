"""Measurements from the logged games (trades.json): ablations, income sources, rival model, scheduling.
Usage: eval_detail.py <results folder>. Prints numbers only."""
import collections, glob, json, math, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from eval_overall import ci, rank
FOLDER = sys.argv[1] if len(sys.argv) > 1 else 'results/sim-eval-noreckless'
K = (0.8, 1.0, 1.4)
games = collections.defaultdict(dict)
for f in glob.glob(FOLDER + '/eval_*/result.json'):
    r = json.load(open(f)); games[r['candidate']][(r['scenario'], r['seed'], r['trades'])] = (r, f)
if FOLDER.rstrip('/').endswith('noreckless'):      # earlier versions, already played on the same games
    for f in glob.glob('results/sim-mix-final_noreckless/*/result.json'):
        if Path(f).parent.name.split('__')[0] in ('prelim', 'trimmed'):
            r = json.load(open(f)); games[r['candidate']][(r['scenario'], r['seed'], r['trades'])] = (r, f)
us = lambda r: r['companies']['Company1']
mean = lambda xs: st.mean(xs) if xs else float('nan')
pct = lambda a, b: f'{100 * a / b:.0f}%' if b else '-'

print('== ABLATIONS (paired with the full agent; income in thousands)')
full = games['eval_full']
for t in (20, 50, 140, None):
    print(f' {t or "all"} trades')
    for c in sorted(games, key=lambda c: c != 'eval_full'):
        ks = [k for k in games[c] if k in full and t in (None, k[2])]
        if not ks: continue
        d = [(us(games[c][k][0])['income'] - us(full[k][0])['income']) / 1000 for k in ks]
        dr = [rank(games[c][k][0]) - rank(full[k][0]) for k in ks]
        lo, hi = ci(d); rl, rh = ci(dr)
        g = [games[c][k][0] for k in ks]
        bids, won = sum(r['candidate_diagnostics']['bids'] for r in g), sum(us(r)['won'] for r in g)
        print(f'  {c:16} n={len(ks):2} d-income {mean(d):8.1f} [{lo:.1f}, {hi:.1f}] median {st.median(d):7.1f} better/same/worse '
              f'{sum(x > .001 for x in d)}/{sum(abs(x) <= .001 for x in d)}/{sum(x < -.001 for x in d)}  rank {mean([rank(r) for r in g]):5.2f} '
              f'(diff {mean(dr):+.2f} [{rl:.2f}, {rh:.2f}])  won/bids {pct(won, bids)}  unscheduled/game '
              f'{mean([r["candidate_diagnostics"].get("unscheduled_awards", 0) for r in g]):.2f}  fuel {mean([us(r)["fuel"] for r in g]) / 1000:.1f}')

for t in (20, 50, 140, None):
    src = collections.defaultdict(lambda: [0, 0.0, 0.0, 0]); floor = []
    cal_est, cal_bid = collections.defaultdict(list), collections.defaultdict(list)
    out, learned = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(list)
    truth, belief = collections.defaultdict(list), collections.defaultdict(list)
    months_all, n = [], 0
    for key, (r, f) in full.items():
        if t not in (None, key[2]): continue
        n += 1; months = json.load(open(Path(f).with_name('trades.json'))); months_all += months
        ratios = collections.defaultdict(list)
        for m in months:
            for x in m['trades']:
                rb = x['rival_bids']; low = min(rb.values(), default=math.inf)
                if x['bid'] is not None and x['winner'] is not None:
                    if x['winner'] == 'Company1':
                        s = src['won alone' if not set(rb) - {'Company0'} else 'won contested']; s[1] += x['payment']
                        if x['real_cost'] is None: s[3] += 1
                        else: s[2] += x['payment'] - x['real_cost']
                    else:
                        p = x['plan_cost']
                        raised = p is not None and p < x['safe_cost'] - 1e-6 and p < low
                        s = src['lost, floor raised' if raised else 'lost, other']
                        if raised: floor.append((low - p, low - x['safe_cost']))
                    s[0] += 1
                if x['pred']:
                    cal_est[min(9, int(10 * x['pred'][1]))].append((x['pred'][1], low > x['pred'][2]))
                    if x['bid'] is not None: cal_bid[min(9, int(10 * x['pred'][1]))].append((x['pred'][1], x['winner'] == 'Company1'))
                for name in x['capable']:
                    out[name][0] += name not in rb; out[name][1] += 1
                for name, bid in rb.items():
                    if x['rival_cost'].get(name) and bid > 0: ratios[name].append(math.log(bid / x['rival_cost'][name]))
        trace = r['belief_trace']
        for name in trace[-1]['rivals']: learned[name].append(trace[-1]['rivals'][name]['q'])
        for name, xs in ratios.items():
            if name == 'Company0' or len(xs) < 5: continue
            k = math.exp(st.median(xs)); truth[name].append(k)
            i = min(range(3), key=lambda i: abs(math.log(k / K[i])))
            for row in trace: belief[(name, row['month'])].append(row['rivals'][name]['k'][i])
    if not n: continue
    print(f'\n== FULL AGENT, {t or "all"} trades, {n} games')
    total = sum(s[1] for s in src.values())
    for k in ('won alone', 'won contested', 'lost, floor raised', 'lost, other'):
        s = src[k]; w = s[0] - s[3]
        print(f'  {k:20} {s[0] / n:7.1f}/game  ' + (f'paid {s[1] / max(1, s[0]):7.0f}  margin {s[2] / max(1, w):7.0f} each, {s[2] / n / 1000:7.1f}k/game, '
              f'{pct(s[1], total)} of payments, {s[3]} without a schedule' if k.startswith('won') else ''))
    if floor: print(f'  floor-raised losses: bidding plan cost instead would earn {mean([a for a, _ in floor]):.0f} each if the whole plan is won, '
                    f'{mean([b for _, b in floor]):.0f} each if it is won alone')
    for label, cal in (('lowest rival bid above our cost estimate', cal_est), ('trades we bid on: did we win', cal_bid)):
        print('  win chance, ' + label + ': ' + '  '.join(f'{mean([p for p, _ in v]):.2f}->{mean([w for _, w in v]):.2f}(n{len(v)})' for _, v in sorted(cal.items())))
        allv = [x for v in cal.values() for x in v]
        if allv: print(f'    mean predicted {mean([p for p, _ in allv]):.2f}, actual {mean([w for _, w in allv]):.2f}, Brier {mean([(p - w) ** 2 for p, w in allv]):.3f}')
    print('  rival: real bid/estimated cost | belief in the nearest archetype, month 1, 3, 6, 13 | stay-out learned vs real')
    for name in sorted(truth):
        b = lambda m: mean(belief[(name, m)])
        print(f'    {name:14} {mean(truth[name]):5.2f} | {b(1):.2f} {b(3):.2f} {b(6):.2f} {b(13):.2f} | {mean(learned[name]):.2f} vs {out[name][0] / max(1, out[name][1]):.2f}')
    M = months_all; fleet = sum(m['ships'] for m in M); plans = [m['plan'] for m in M if m['plan']]
    print(f'  scheduling: ships without work before the auction {pct(sum(m["empty_before"] for m in M), fleet)}, after {pct(sum(m["empty_after"] for m in M), fleet)}; '
          f'auctions ending with the whole fleet idle {pct(sum(m["empty_after"] == m["ships"] for m in M), len(M))}; awards unscheduled {sum(m["unscheduled"] for m in M)}')
    sec = [m['inform_seconds'] + m['receive_seconds'] for m in M]
    print(f'  time per round: mean {mean(sec):.2f}s, max {max(sec):.2f}s; search budget used up in {pct(sum(p["evaluations"] >= 15000 for p in plans), len(plans))} of rounds, '
          f'{mean([p["plans"] for p in plans]):.1f} plans tried; chosen: {collections.Counter(p["label"].split()[0] for p in plans).most_common(4)}')
