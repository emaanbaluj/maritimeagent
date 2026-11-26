"""Bounded development -> validation -> optional final test, without retuning.

Never overwrites the original submission. Stops on failed/incomplete campaigns.
"""
import argparse
from pathlib import Path
import statistics
import subprocess
import sys
import time

try:
    from .harness import read, write, compare, digest
    from .selection import assess
    from .package_agent import package
except ImportError:
    from harness import read, write, compare, digest
    from selection import assess
    from package_agent import package


def choose_model(comparisons):
    # A development screen shortlists; it cannot establish statistical superiority.
    eligible = []
    for name in ('prior','learned'):
        report = comparisons[name]
        rank = report.get('rank',{}).get('difference_candidate_minus_baseline',0)
        if (not report.get('failures') and rank < 0 and
                report.get('mean_income_difference',-1) >= 0 and
                report.get('mean_penalty_difference',1) <= 0):
            eligible.append((rank,-report['mean_income_difference'],name))
    return min(eligible)[2] if eligible else None


def reuse_screen(source, agent):
    """Reuse frozen development selection after a validation-only benchmark fix."""
    source = Path(source).resolve()
    for variant in ('robust','half','standalone','prior','learned'):
        metadata = read(source/variant/'run.json')
        if (metadata['status'] != 'complete' or metadata['manifest']['split'] != 'dev'
                or metadata['agent_sha256'] != digest(agent)):
            raise ValueError('development evidence must be complete, dev-only, and use unchanged agent source')
    reports = {name:compare(source/'robust',source/name)
               for name in ('half','standalone','prior','learned')}
    if any(report.get('failures') for report in reports.values()):
        raise ValueError('development evidence contains failures')
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--hours',type=float,default=8)
    parser.add_argument('--screen-from',help='Reuse completed development screen with unchanged candidate source')
    args = parser.parse_args()
    if not 0 < args.hours <= 8:
        parser.error('hours must be positive and at most eight')
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    deadline = time.monotonic()+args.hours*3600
    def campaign(stage,variants):
        remaining = deadline-time.monotonic()
        if remaining < 300:
            return False
        command = [sys.executable,str(root/'evaluation/campaign.py'),'--stage',stage,
                   '--variants',*variants,'--hours',str(min(8,remaining/3600)),
                   '--out',str(out/stage)]
        print('Starting '+stage+': '+', '.join(variants),flush=True)
        return subprocess.run(command,cwd=root).returncode == 0

    if args.screen_from:
        comparisons = reuse_screen(args.screen_from,root/'bidding_agent.py')
        write(out/'development-evidence.json',{'source':str(Path(args.screen_from).resolve()),
              'agent_sha256':digest(root/'bidding_agent.py'),'comparisons':comparisons})
    else:
        if not campaign('screen',['robust','half','standalone','prior','learned']):
            return 1
        comparisons = read(out/'screen/comparisons.json')
    # Models currently share the .75 blend. Do not attribute a blend change to learning.
    for blend in ('half','standalone'):
        report = comparisons[blend]
        if (report['rank']['difference_candidate_minus_baseline'] < 0 and
                report['mean_income_difference'] > 0):
            write(out/'decision.json',{'status':'review_blend_before_validation','blend':blend})
            return 0
    model = choose_model(comparisons)
    finalists = ['robust']+([model] if model else [])
    decision = {'status':'validation_pending','finalists':finalists,'candidate':'robust',
                'reason':'Modelling finalist chosen only from development rank/income; no tuning on holdout.'}
    write(out/'decision.json',decision)
    if not campaign('validation',finalists):
        return 1
    if model:
        report = assess(out/'validation/robust',out/'validation'/model)
        write(out/'validation/gates.json',report)
        if report['eligible']:
            decision['candidate'] = model
    decision['status'] = 'validation_complete'
    write(out/'decision.json',decision)

    # Fresh test only when the measured runtime fits, preserving complete blocks.
    rows = [row for name in finalists for row in read(out/'validation'/name/'results.json')]
    expected_seconds = 1.5*sum(row['seconds'] for row in rows)
    if deadline-time.monotonic() > expected_seconds+300:
        if not campaign('test',finalists):
            return 1
        if model:
            report = assess(out/'test/robust',out/'test'/model)
            write(out/'test/gates.json',report)
            if not report['eligible']:
                decision['candidate'] = 'robust'
        decision['status'] = 'test_complete'
    else:
        decision['test'] = 'deferred: conservative runtime estimate exceeds remaining budget'
    decision['provisional_adapters'] = True
    decision['submission_ready'] = False
    decision['validation_mean_case_seconds'] = statistics.mean(row['seconds'] for row in rows)
    write(out/'decision.json',decision)
    staged = out/'candidate.py'
    content = package(decision['candidate'],(root/'bidding_agent.py').read_text())
    if staged.exists() and staged.read_text() != content:
        raise ValueError('staged candidate changed; use a new campaign directory')
    staged.write_text(content,encoding='utf-8')
    print('Finished. Provisional candidate: '+decision['candidate']+'; see '+str(out/'decision.json'),flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
