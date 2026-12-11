"""Income, fuel and rank per version and per setting, from saved games (ties share the average rank)."""
import glob, json, random, statistics as st, sys
def load(folder, cand):
    out = {}
    for f in glob.glob(f'results/{folder}/{cand}__*/result.json'):
        r = json.load(open(f)); out[(r['scenario'], r['seed'], r['trades'])] = r
    return out
def rank(r, who='Company1'):
    x = r['companies'][who]['income']; inc = [c['income'] for c in r['companies'].values()]
    return 1 + sum(i > x + 1e-6 for i in inc) + (sum(abs(i - x) <= 1e-6 for i in inc) - 1) / 2
def ci(xs, n=4000):
    rng = random.Random(0); b = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return b[int(.025 * n)], b[int(.975 * n)]
if __name__ == '__main__':
    fields = {'no reckless rival (22 companies)': ('sim-mix-final_noreckless', ['prelim', 'trimmed', 'value_first']),
              'reckless rival (23 companies)': ('sim-final-3way', ['prelim', 'trimmed', 'group1'])}
    names = {'prelim': 'Preliminary', 'trimmed': 'Integration', 'value_first': 'Final', 'group1': 'Final'}
    for title, (folder, cands) in fields.items():
        data = {c: load(folder, c) for c in cands}
        keys = sorted(set.intersection(*(set(d) for d in data.values())))
        print(f'\n{title}: {len(keys)} games played by all three')
        for t in (20, 50, 140, None):
            ks = [k for k in keys if t in (None, k[2])]
            print(f'  {t or "all"} trades, n={len(ks)}')
            for c in cands:
                cs = [data[c][k]['companies']['Company1'] for k in ks]
                inc = [x['income'] / 1000 for x in cs]; lo, hi = ci(inc)
                print(f'    {names[c]:12} income mean {st.mean(inc):9.1f}k [{lo:.1f}, {hi:.1f}] median {st.median(inc):8.1f}k'
                      f'  rank {st.mean(rank(data[c][k]) for k in ks):5.2f}  won {st.mean(x["won"] for x in cs):6.1f}'
                      f'  paid {st.mean(x["payments"] for x in cs)/1000:8.1f}k  fuel {st.mean(x["fuel"] for x in cs)/1000:6.1f}k'
                      f'  penalty {st.mean(x["penalty"] for x in cs)/1000:5.1f}k')
