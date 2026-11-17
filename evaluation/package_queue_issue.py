"""Assemble verified, shareable queue-bug evidence without shipping agent code."""
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    output = root/'output/mable-queue-issue'
    runs = {}
    for mode in ('observe','exact_only','exact_and_heap'):
        directory = root/'results'/('queue-verification-'+mode)
        metadata = json.loads((directory/'run.json').read_text())
        rows = json.loads((directory/'results.json').read_text())
        assert metadata['status'] == 'complete' and len(rows) == 1
        row = rows[0]
        assert row['status'] == 'ok'
        metrics = row['metrics']
        assert not metrics['callback_failures']
        runs[mode] = {'case':row['case'], 'agent_class':metadata['agent_class'],
                     'agent_sha256':metadata['agent_sha256'],
                     'diagnostic_runner_sha256':metadata['runner_sha256'],
                     'python':metadata['python'],
                     'metrics':{key:metrics[key] for key in ('income','penalty','contracts',
                         'completion_rate','scenario_sha256','simulator_sha256',
                         'resources_sha256','callback_failures')},
                     'audit':json.loads((directory/'case-0000/verified_queue_removals.json').read_text())}
    assert len({r['agent_sha256'] for r in runs.values()}) == 1
    for key in ('scenario_sha256','simulator_sha256','resources_sha256'):
        assert len({r['metrics'][key] for r in runs.values()}) == 1
    assert runs['observe']['metrics']['penalty'] > 0
    assert len(runs['observe']['audit']['mismatches']) == 1
    for mode in ('exact_only','exact_and_heap'):
        assert runs[mode]['metrics']['penalty'] == 0
        assert runs[mode]['metrics']['completion_rate'] == 1
        assert not runs[mode]['audit']['mismatches']
    for filename,from_wheel in [('minimal-results.json',False),('direct-wheel-results.json',True)]:
        check = json.loads((output/filename).read_text(encoding='utf-8-sig'))
        assert check['bug_reproduced'] and check['loaded_from_wheel_archive'] == from_wheel
        assert [row['correct'] for row in check['checks']] == [False,False,False,True,False]
        if not from_wheel:
            assert check['wheel_verification']['mismatches'] == []
            assert check['wheel_verification']['python_source_files_compared'] == 33
    evidence = {'verified_date':'2026-11-17','runs':runs,
                'note':'Diagnostic repairs affect only in-memory behaviour. The identical simulator SHA hashes installed files, not runtime overrides. No official tournament-server build was inspected.'}
    (output/'simulation-evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    names = ['REPORT.txt','MESSAGE.txt','reproduce_queue_issue.py','minimal-results.json',
             'direct-wheel-results.json','simulation-evidence.json']
    sums = '\n'.join(hashlib.sha256((output/name).read_bytes()).hexdigest()+'  '+name for name in names)+'\n'
    (output/'SHA256SUMS.txt').write_text(sums,encoding='utf-8')
    bundle = root/'output/mable-queue-issue.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names+['SHA256SUMS.txt']:
            archive.write(output/name,arcname='mable-queue-issue/'+name)
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        for name in names:
            assert archive.read('mable-queue-issue/'+name) == (output/name).read_bytes()
    print('Verified evidence and archive:',bundle)
    print('Archive bytes:',bundle.stat().st_size)


if __name__ == '__main__':
    main()
