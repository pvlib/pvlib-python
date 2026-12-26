import unittest

from eu_upgrade.tariff_shaper import (
    estimate_bill,
    self_consumed,
    slot_price,
    split_slots,
)


class TestTariffShaper(unittest.TestCase):
    def test_split_slots_15_min(self):
        slots = split_slots(15)
        self.assertEqual(len(slots), 96)
        self.assertEqual(slots[0], (0, 15))
        self.assertEqual(slots[-1], (1425, 1440))

    def test_split_slots_partial_last(self):
        self.assertEqual(split_slots(500), [(0, 500), (500, 1000), (1000, 1440)])

    def test_peak_boundaries(self):
        self.assertEqual(slot_price(480), 0.28)
        self.assertEqual(slot_price(1199), 0.28)
        self.assertEqual(slot_price(1200), 0.11)
        self.assertEqual(slot_price(0), 0.11)

    def test_estimate_bill(self):
        profile = [(480, 10.0), (1200, 5.0)]
        self.assertAlmostEqual(estimate_bill(profile), 3.35)

    def test_self_consumed(self):
        self.assertEqual(self_consumed([4.0, 2.0], [1.0, 5.0]), 3.0)

    def test_split_slots_rejects_bad_interval(self):
        with self.assertRaises(ValueError):
            split_slots(0)


if __name__ == "__main__":
    unittest.main()
