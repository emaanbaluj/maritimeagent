"""Conservative held-out promotion gates; never changes the submission file."""
import argparse
import json
from pathlib import Path
import random
import statistics

try:
    from .harness import compare, read
except ImportError:
    from harness import compare, read


def interval(rows, value):
    blocks = {}
    for b, c in rows:
        blocks.setdefault(str(b['case']['block']), []).append(value(b['metrics'], c['metrics']))
    if len(blocks) < 10:
        return None
    groups = list(blocks.values())
    rng = random.Random(982451653)
    samples = sorted(statistics.mean(x for group in rng.choices(groups, k=len(groups)) for x in group)
                     for _ in range(10000))
    return [samples[250], samples[9750]]


def gates(rows, split):
    metrics = [r['metrics'] for pair in rows for r in pair]
    required = ('callback_timings', 'callback_failures', 'own_bid_payment_revenue', 'rank')
    if not rows or any(any(k not in m for k in required) for m in metrics):
        return {'eligible': False, 'reason': 'missing selection diagnostics'}
    income = interval(rows, lambda b,c: c['income']-b['income'])
    ranking = interval(rows, lambda b,c: c['rank']-b['rank'])
    adjusted = interval(rows, lambda b,c: (c['income']-c['own_bid_payment_revenue'])-
                        (b['income']-b['own_bid_payment_revenue']))
    families = {}
    for pair in rows:
        family = '/'.join(pair[0]['case'].get('opponent_policies', []))
        families.setdefault(family, []).append(pair)
    family_intervals = {name: interval(pairs, lambda b,c: c['income']-b['income'])
                        for name,pairs in families.items()}
    checks = {
        'held_out': split in ('validation','test'),
        'callback_reliability': all(not m['callback_failures'] and m['callback_timings'] for m in metrics)
            and all(t['seconds'] < r['case']['callback_timeout_seconds']
                    for pair in rows for r in pair for t in r['metrics']['callback_timings']),
        # Zero tolerance until a materiality threshold is agreed BEFORE examining holdout data.
        'penalties': all(c['metrics']['penalty'] <= b['metrics']['penalty'] for b,c in rows),
        'supported_rank_gain': ranking is not None and ranking[1] < 0,
        'no_supported_income_regression': income is not None and income[1] >= 0,
        'gain_survives_removing_own_bid_payments': adjusted is not None and adjusted[0] > 0,
        'gain_across_opponent_families': sum(ci is not None and ci[0] > 0 for ci in family_intervals.values()) >= 2
            and any('insertion' in name and ci is not None and ci[0] > 0 for name,ci in family_intervals.items())}
    return {'eligible': all(checks.values()), 'checks': checks,
            'income_interval': income, 'rank_interval': ranking,
            'income_without_own_bid_payments_interval': adjusted,
            'opponent_family_income_intervals': family_intervals,
            'note': 'Own-bid payment equality includes ties. This is a conservative sensitivity check, not a causal replay. Eligibility still requires review.'}


def assess(base, candidate):
    comparison = compare(base, candidate)
    if comparison.get('failures'):
        return {'eligible': False, 'comparison': comparison}
    rows = list(zip(read(Path(base)/'results.json'), read(Path(candidate)/'results.json')))
    result = gates(rows, read(Path(base)/'run.json')['manifest']['split'])
    result['comparison'] = comparison
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    args = parser.parse_args()
    print(json.dumps(assess(args.baseline,args.candidate),indent=2))
