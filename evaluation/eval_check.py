"""Check the per-trade logs: payments - realised costs - idle fuel should equal the simulator's income."""
import glob, json, sys
from pathlib import Path
for f in sorted(glob.glob(sys.argv[1] + '/eval_*/result.json')):
    r = json.load(open(f)); months = json.load(open(Path(f).with_name('trades.json')))
    rows = [t for m in months for t in m['trades']]; ours = [t for t in rows if t['winner'] == 'Company1']
    c = r['companies']['Company1']
    idle = [v['income'] for v in r['companies'].values() if v['won'] == 0]
    margin = sum(t['payment'] - t['real_cost'] for t in ours if t['real_cost'] is not None)
    print(Path(f).parent.name, 'won', c['won'], len(ours), 'no cost', sum(t['real_cost'] is None for t in ours),
          'income', round(c['income']), 'margin', round(margin), 'idle', round(max(idle)) if idle else None,
          'sum', round(margin + max(idle)) if idle else None, 'log_errors', r['candidate_diagnostics'].get('log_errors', 0),
          'empty after', [m['empty_after'] for m in months], 'empty before', [m['empty_before'] for m in months])
