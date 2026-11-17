"""Read-only review of the completed pricing screen and targeted queue replays.

Never treats repaired-simulator output as competition or promotion evidence.
Run from the repository root after evaluation/replay_research_penalties.py has completed.
"""
import json
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parents[1]
    screen = root / 'results/bidding-model-screen'
    out = root / 'results/bidding-model-investigation'
    data = {p.parent.name: read(p) for p in screen.glob('*/results.json')}
    assert set(data) == {'robust', 'markup_control', 'prices', 'learned_prices'}
    assert all(len(rows) == 36 and all(r['status'] == 'ok' for r in rows)
               for rows in data.values())
    result = {'scope': 'Development only: two seed blocks, not 36 independent seeds.',
              'submission_ready': False, 'promote_learned': False,
              'decision': 'Keep robust fallback; retain markup control and learned pricing for integration and stronger-opponent validation.',
              'paired_income_differences': {}, 'variants': {}, 'penalty_replays': []}
    for comparator in ('robust', 'prices', 'markup_control'):
        groups = {'all': {}}
        for left, right in zip(data['learned_prices'], data[comparator]):
            assert left['case'] == right['case']
            assert left['metrics']['scenario_sha256'] == right['metrics']['scenario_sha256']
            delta = left['metrics']['income'] - right['metrics']['income']
            for dimension in ('all', 'seed', 'trades_per_auction', 'rotation', 'opponent_policies'):
                key = 'all' if dimension == 'all' else str(left['case'][dimension])
                groups.setdefault(dimension, {}).setdefault(key, []).append(delta)
        result['paired_income_differences'][comparator] = {
            dim: {key: {'mean': statistics.mean(values), 'cases': len(values),
                        'positive': sum(v > 0 for v in values), 'negative': sum(v < 0 for v in values)}
                  for key, values in group.items()} for dim, group in groups.items()}
    report = read(screen / 'report.json')
    for variant, rows in data.items():
        info = report['variants'][variant]
        payments = info['payment_breakdown']
        revenue = sum(p['revenue'] for p in payments.values())
        result['variants'][variant] = {
            'mean_income': info['mean_income'], 'mean_rank': info['mean_rank'],
            'penalty_cases': info['penalty_cases'], 'total_penalty': info['total_penalty'],
            'sole_revenue_fraction': payments['sole_bidder']['revenue'] / revenue,
            'payment_breakdown': payments,
            'actual_bid_calibration': info['actual_bid_calibration']}
        for index, row in enumerate(rows):
            if not row['metrics']['penalty']:
                continue
            original_dir = screen / variant / f'case-{index:04d}'
            raw = read(next(original_dir.glob('metrics_competition_*.json')))
            key = next(k for k, name in raw['company_names'].items() if name == 'Candidate')
            failed = [c for auction in raw['global_metrics']['auction_outcomes']
                      for c in auction.get(key, []) if not c['fulfilled']]
            entry = {'variant': variant, 'case': row['case']['id'], 'unfulfilled': failed,
                     'original_penalty': row['metrics']['penalty'], 'replays': {}}
            for mode in ('audit', 'counterfactual'):
                folder = out / f'{variant}-{index}-{mode}'
                replay = read(folder / 'result.json')
                assert replay['scenario_sha256'] == row['metrics']['scenario_sha256']
                if mode == 'audit':
                    assert abs(replay['income'] - row['metrics']['income']) < 1e-6
                    assert replay['penalty'] == row['metrics']['penalty']
                replay_raw = read(next(folder.glob('metrics_competition_*.json')))
                replay_key = next(k for k, name in replay_raw['company_names'].items() if name == 'Candidate')
                def signature(contract):
                    trade = contract['trade']
                    return (trade['origin_port']['name'], trade['destination_port']['name'],
                            trade['amount'], trade['time'], tuple(trade['time_window']))
                failed_keys = {signature(c) for c in failed}
                matching = [c for auction in replay_raw['global_metrics']['auction_outcomes']
                            for c in auction.get(replay_key, []) if signature(c) in failed_keys]
                entry['replays'][mode] = {
                    'penalty': replay['penalty'], 'income': replay['income'],
                    'completion_rate': replay['completion_rate'],
                    'original_failed_contracts': matching,
                    'wrong_event_removals': read(folder / 'queue_removal_audit.json')}
            result['penalty_replays'].append(entry)
    result['penalty_interpretation'] = (
        'All audited original runs reproduce their income/penalty. Counterfactual repair is diagnostic only; '
        'official penalties remain counted. Event names are not unique company identifiers.')
    (out / 'review.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('variants', 'penalty_replays')}, indent=2))


if __name__ == '__main__':
    main()
