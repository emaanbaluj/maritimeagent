import unittest
from unittest.mock import patch
from evaluation.mable_adapter import InsertionBenchmark


class InsertionTests(unittest.TestCase):
    def test_existing_voyage_is_never_replanned(self):
        class Busy:
            def has_next_event(self):
                return True
            @property
            def schedule(self):
                raise AssertionError('must not access a busy vessel schedule')
        company = InsertionBenchmark([Busy()], 'insertion')
        self.assertEqual(company.plan([object()]),({},[]))

    def test_expired_budget_returns_verified_prefix(self):
        company = InsertionBenchmark([object()], 'insertion')
        with patch('evaluation.mable_adapter.time.monotonic',side_effect=[0,36]):
            self.assertEqual(company.plan([object()]),({},[]))

    def test_insertion_still_combines_new_jobs(self):
        class Schedule:
            def __init__(self, jobs=()):
                self.jobs = list(jobs)
            def copy(self):
                return Schedule(self.jobs)
            def get_insertion_points(self):
                return [1,2,3]
            def add_transportation(self,trade,pickup,drop):
                self.jobs.append(trade)
            def verify_schedule(self):
                return True
            def completion_time(self):
                return len(self.jobs)
        class Idle:
            schedule = Schedule()
            def has_next_event(self):
                return False
        vessel = Idle()
        company = InsertionBenchmark([vessel], 'insertion')
        trades = [object(),object()]
        schedules,selected = company.plan(trades)
        self.assertEqual(schedules[vessel].jobs,trades)
        self.assertEqual([t for t,v in selected],trades)
