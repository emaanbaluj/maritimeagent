"""Development-only bidding/model ablations with frozen pre-outcome diagnostics."""
import argparse
from argparse import Namespace
import statistics
from pathlib import Path
import time

from harness import make_tournament_manifest, read, write, run, compare

VARIANTS = {'robust':'Company1','prior':'CompanyPrior','learned':'CompanyLearned',
            'slow':'CompanySlow','margin':'CompanyMargin','prices':'CompanyPriceSearch',
            'selective':'CompanySelective','learned_prices':'CompanyLearnedPrices',
            'markup_control':'CompanyMarkupControl'}
DEFAULT_VARIANTS = ['robust','prior','learned','slow','margin','prices','selective']


def manifest(stage):
    data = make_tournament_manifest('dev',2)
    for case in data['cases']:
        old = case['seed']
        case['seed'] += 100
        case['block'] += 100
        case['id'] = case['id'].replace(str(old),str(case['seed']))
        case['prediction_audit'] = True
        # Rotate candidate through each company position within fleet rotations.
        rotation = case['rotation']
        case['company_order'] = [(i+rotation)%3 for i in range(3)]
    if stage == 'probe':
        data['cases'] = [data['cases'][i] for i in (0,7,14)]
    data['suite'] = 'bidding-model-research-v1'
    data['stage'] = stage
    return data


def report(out,variants):
    summary = {'scope':'development only; no promotion or held-out superiority claim',
               'variants':{},'paired_comparisons':{}}
    for variant in variants:
        rows = read(out/variant/'results.json')
        if any(r['status'] != 'ok' for r in rows):
            summary['variants'][variant] = {'failed':True}
            continue
        metrics = [r['metrics'] for r in rows]
        item = {'cases':len(rows),'mean_income':statistics.mean(m['income'] for m in metrics),
                'mean_rank':statistics.mean(m['rank'] for m in metrics),
                'total_penalty':sum(m['penalty'] for m in metrics),
                'penalty_cases':sum(m['penalty']>0 for m in metrics),
                'max_candidate_callback':max(t['seconds'] for m in metrics for t in m['callback_timings'] if t['company']=='Candidate'),
                'payment_breakdown':{},'calibration':{}}
        for m in metrics:
            for category,totals in m['payment_breakdown'].items():
                aggregate = item['payment_breakdown'].setdefault(category,{'contracts':0,'revenue':0})
                for key,value in totals.items():
                    aggregate[key] += value
        for source_key,destination in (('prediction_summary','calibration'),
                                       ('prediction_actual_bid_summary','actual_bid_calibration')):
            item[destination] = {}
            for phase in ('all','early','late'):
                parts = [m[source_key][phase] for m in metrics if m.get(source_key)
                         and m[source_key][phase]['probes']]
                if not parts:
                    continue
                item[destination][phase] = {'probes':sum(p['probes'] for p in parts)}
                for model in ('current','prior'):
                    values = {}
                    for score in ('win_brier','sole_brier','participation_brier','payment_relative_mae'):
                        weight = 'payment_scored' if score == 'payment_relative_mae' else 'probes'
                        entries = [(p[model][score],p[model][weight] if weight=='payment_scored' else p[weight])
                                   for p in parts if p[model][score] is not None]
                        total = sum(n for value,n in entries)
                        values[score] = sum(value*n for value,n in entries)/total if total else None
                    item[destination][phase][model] = values
        summary['variants'][variant] = item
        if variant != variants[0]:
            summary['paired_comparisons'][variant] = compare(out/variants[0],out/variant)
    write(out/'report.json',summary)
    lines = ['Development research results (not a submission decision)','',
             'variant | cases | mean income | mean rank | penalty cases | max callback seconds']
    for name,item in summary['variants'].items():
        if item.get('failed'):
            lines.append(name+' | FAILED')
        else:
            lines.append(f"{name} | {item['cases']} | {item['mean_income']:.2f} | {item['mean_rank']:.3f} | {item['penalty_cases']} | {item['max_candidate_callback']:.3f}")
            for phase,calibration in item['calibration'].items():
                a,b = calibration['current']['win_brier'],calibration['prior']['win_brier']
                lines.append(f"  {phase}: win Brier current={a:.5f}, same-history fixed prior={b:.5f}; lower is better")
    (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('probe','screen'),required=True)
    parser.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=DEFAULT_VARIANTS)
    parser.add_argument('--agent',help='Standalone research source, default strategy_agent.py')
    parser.add_argument('--out',required=True)
    parser.add_argument('--hours',type=float,default=2)
    args = parser.parse_args()
    if not 0 < args.hours <= 8:
        parser.error('hours must be positive and no more than eight')
    root = Path(__file__).resolve().parents[1]
    source = Path(args.agent).resolve() if args.agent else root/'strategy_agent.py'
    out = Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    expected = manifest(args.stage)
    if (out/'manifest.json').exists() and read(out/'manifest.json') != expected:
        raise ValueError('immutable manifest changed; choose a new output directory')
    write(out/'manifest.json',expected)
    deadline = time.monotonic()+args.hours*3600
    for variant in args.variants:
        remaining = deadline-time.monotonic()
        if remaining < 300:
            print('Budget checkpoint; resume the same command.',flush=True)
            return 1
        print('Variant '+variant,flush=True)
        if not run(Namespace(manifest=out/'manifest.json',agent=source,
             runner=root/'evaluation/mable_adapter.py',out=out/variant,agent_class=VARIANTS[variant],
             timeout=300,resume=True,budget_seconds=remaining)):
            print('Stopped on failure or budget checkpoint; inspect results.',flush=True)
            return 1
    report(out,args.variants)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
