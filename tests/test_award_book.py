"""Award book: deduplication, delivered detection, retries and expiry."""
import copy
import unittest

from mable.event_management import CargoTransferEvent

import group1
from tests.support import FakeSchedule, FakeVessel, contract, trade


class AwardBookTest(unittest.TestCase):
    def setUp(self):
        self.book = group1.AwardBook()
        self.award = contract(trade("A", "B", window=(0, 10, 0, 50)))

    def test_deep_copies_count_once(self):
        self.book.record([self.award])
        self.book.record([copy.deepcopy(self.award)])
        outstanding, expired = self.book.outstanding([FakeVessel()], now=0)
        self.assertEqual(len(outstanding), 1)
        self.assertEqual(expired, [])

    def test_unplaced_award_is_retried(self):
        self.book.record([self.award])
        self.assertEqual(len(self.book.outstanding([FakeVessel()], now=0)[0]), 1)
        self.assertEqual(len(self.book.outstanding([FakeVessel()], now=5)[0]), 1)

    def test_scheduled_award_is_not_outstanding(self):
        self.book.record([self.award])
        one = self.award.trade
        vessel = FakeVessel(schedule=FakeSchedule([("PICK_UP", one), ("DROP_OFF", one)]))
        self.assertEqual(self.book.outstanding([vessel], now=0)[0], [])
        # Still tracked: if it disappears from the schedule without a delivery it is retried.
        self.assertEqual(len(self.book.outstanding([FakeVessel()], now=1)[0]), 1)

    def test_delivered_award_is_forgotten(self):
        self.book.record([self.award])
        vessel = FakeVessel()
        vessel.journey_log.append(CargoTransferEvent(20.0, vessel, copy.deepcopy(self.award.trade), is_pickup=False))
        self.assertEqual(self.book.outstanding([vessel], now=30), ([], []))
        self.assertEqual(self.book.outstanding([FakeVessel()], now=31), ([], []))

    def test_pickup_alone_is_not_a_delivery(self):
        self.book.record([self.award])
        vessel = FakeVessel()
        vessel.journey_log.append(CargoTransferEvent(5.0, vessel, self.award.trade, is_pickup=True))
        self.assertEqual(len(self.book.outstanding([vessel], now=6)[0]), 1)

    def test_expired_award_reported_once(self):
        self.book.record([self.award])
        outstanding, expired = self.book.outstanding([FakeVessel()], now=51)
        self.assertEqual((outstanding, expired), ([], [self.award]))
        self.assertEqual(self.book.outstanding([FakeVessel()], now=52), ([], []))


if __name__ == "__main__":
    unittest.main()
