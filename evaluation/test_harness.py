import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from evaluation.harness import (compare, make_manifest, make_tournament_manifest, income_ranks,
                                validate_metrics, validate_manifest, write, read, run)


class HarnessTests(unittest.TestCase):
    def test_budget_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            agent = root/'agent.py'; agent.write_text('# immutable fixture')
            runner = root/'runner.py'
            runner.write_text("import sys,pathlib\npathlib.Path(sys.argv[-1]).write_text('{\"income\": 1, \"penalty\": 0}')")
            m = make_manifest('dev',1); m['cases'] = m['cases'][:1]
            write(root/'manifest.json',m)
            args = Namespace(manifest=root/'manifest.json',agent=agent,runner=runner,
                             out=root/'run',timeout=10,budget_seconds=0,resume=False)
            self.assertFalse(run(args))
            self.assertEqual(read(root/'run/run.json')['status'],'running')
            args.resume = True; args.budget_seconds = 60
            self.assertTrue(run(args))
            self.assertTrue(run(args))
            self.assertEqual(len(read(root/'run/results.json')),1)
            agent.write_text('# changed')
            with self.assertRaisesRegex(ValueError,'cannot resume'):
                run(args)
    def test_ranks_and_ties(self):
        self.assertEqual(income_ranks({'a': 20, 'b': 10, 'c': 10}), {'a': 1, 'b': 2.5, 'c': 2.5})
        self.assertEqual(income_ranks({'a': -5, 'b': -10}), {'a': 1, 'b': 2})
        with self.assertRaises(ValueError):
            income_ranks({'a': float('nan')})

    def test_tournament_rotation_and_holdouts(self):
        seeds = []
        for split in ('dev', 'validation', 'test'):
            m = validate_manifest(make_tournament_manifest(split, 1))
            seeds.append({c['seed'] for c in m['cases']})
            self.assertEqual(len(m['cases']), 18)
            rotations = m['cases'][:3]
            for slot in range(3):
                self.assertEqual({sum(c['fleet_assignments'][slot].values()) for c in rotations}, {1, 3, 6})
            self.assertEqual(len({c['block'] for c in rotations}), 1)
        self.assertFalse(seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])

    def test_manifest_rejects_empty_duplicate_and_invalid_cases(self):
        with self.assertRaises(ValueError):
            validate_manifest({'protocol_version': 1, 'cases': []})
        m = make_manifest('dev', 1)
        m['cases'].append(m['cases'][0])
        with self.assertRaises(ValueError):
            validate_manifest(m)
        m = make_manifest('dev', 1)
        m['cases'][0]['months'] = -1
        with self.assertRaises(ValueError):
            validate_manifest(m)

    def test_external_runner_failure_handling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            agent = root / 'agent.py'; agent.write_text('# fixture')
            manifest = make_manifest('dev', 1)
            manifest['cases'] = manifest['cases'][:1]
            write(root / 'manifest.json', manifest)
            prefix = "import sys,json,time,pathlib\np=pathlib.Path(sys.argv[sys.argv.index('--result')+1])\n"
            programs = {
                'valid': "p.write_text(json.dumps({'income': 5, 'penalty': 0}))",
                'crash': "raise RuntimeError('intentional fixture failure')",
                'invalid': "p.write_text('[]')",
                'missing': 'pass',
                'timeout': 'time.sleep(10)',
            }
            for name, code in programs.items():
                with self.subTest(name=name):
                    runner = root / 'runner.py'; runner.write_text(prefix + code)
                    args = Namespace(manifest=root / 'manifest.json', agent=agent,
                                     runner=runner, out=root / name,
                                     timeout=.2 if name == 'timeout' else 10)
                    self.assertEqual(run(args), name == 'valid')
                    result = read(root / name / 'results.json')[0]
                    self.assertEqual(result['status'], 'ok' if name == 'valid' else 'failed')
                    with self.assertRaises(FileExistsError):
                        run(args)

    def test_splits_have_disjoint_seeds(self):
        sets = [{c['seed'] for c in make_manifest(s)['cases']}
                for s in ('dev', 'validation', 'test')]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_invalid_metrics_rejected(self):
        for income in (float('nan'), float('inf'), True, '10'):
            with self.assertRaises(ValueError):
                validate_metrics({'income': income, 'penalty': 0})
        for value in ([], None, {'income': 0, 'penalty': -1}):
            with self.assertRaises(ValueError):
                validate_metrics(value)

    def test_comparisons_and_failure_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            a.mkdir(); b.mkdir()
            manifest = make_manifest('dev', 10)
            meta = {'status': 'complete', 'manifest': manifest, 'runner_sha256': 'fixed'}
            for folder, income in ((a, 10), (b, 20)):
                write(folder / 'run.json', meta)
                write(folder / 'results.json', [
                    {'case': c, 'status': 'ok', 'seconds': 1,
                     'metrics': {'income': income, 'penalty': 0, 'rank': 2 if income == 10 else 1}}
                    for c in manifest['cases']])
            result = compare(a, b, 200)
            self.assertEqual(result['mean_income_difference'], 10)
            self.assertEqual(result['decision'], 'promising improvement')
            self.assertEqual(result['rank']['difference_candidate_minus_baseline'], -1)
            self.assertEqual(compare(b, a, 200)['decision'], 'worse income')
            self.assertIn('inconclusive', compare(a, a, 200)['decision'])
            original = read(b / 'results.json')
            for field in ('scenario_sha256', 'resources_sha256', 'environment'):
                changed = read(b / 'results.json')
                changed[0]['metrics'][field] = 'changed'
                write(b / 'results.json', changed)
                with self.assertRaisesRegex(ValueError, field):
                    compare(a, b, 200)
                write(b / 'results.json', original)
            write(b / 'results.json', original[:-1])
            with self.assertRaisesRegex(ValueError, 'missing'):
                compare(a, b, 200)
            write(b / 'results.json', original)
            changed_meta = dict(meta, status='running')
            write(b / 'run.json', changed_meta)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                compare(a, b, 200)
            write(b / 'run.json', meta)
            changed = read(b / 'results.json')
            changed[0]['metrics']['simulator_sha256'] = 'different-course-build'
            write(b / 'results.json', changed)
            with self.assertRaisesRegex(ValueError, 'simulator_sha256'):
                compare(a, b, 200)
            rows = [{'case': c, 'status': 'failed'} for c in manifest['cases']]
            write(b / 'results.json', rows)
            self.assertIn('repair failures', compare(a, b)['decision'])


if __name__ == '__main__':
    unittest.main()
