# angepasst mithilfe OpenAI
# Funktionstests mit synthetischen Verkehrsdaten

import math
import unittest
from study_reward import StudyReward


class TestStudyReward(unittest.TestCase):

    def setUp(self):

        self.counts = {
            "bus": 10,
            "kfz": 1000,
            "pedestrian": 200,
            "bicycle": 100
        }

        self.losses = {
            "bus": 10.0,
            "kfz": 1000.0,
            "pedestrian": 200.0,
            "bicycle": 100.0
        }

    def test_weights(self):
        for i in range(8):
            model = StudyReward(f"C{i}", self.counts)
            self.assertAlmostEqual(
                sum(model.weights.values()), 1.0
            )

    def test_equal_weights(self):
        model = StudyReward("C0", self.counts)
        for weight in model.weights.values():
            self.assertAlmostEqual(weight, 0.25)

    def test_bus_priority(self):
        model = StudyReward("C3", self.counts)
        self.assertAlmostEqual(model.weights["bus"], 0.6)
        self.assertAlmostEqual(
            model.weights["kfz"], 0.4 / 3
        )

    def test_normalization(self):
        for i in range(8):
            model = StudyReward(f"C{i}", self.counts)
            result = model.calculate(self.losses)
            self.assertAlmostEqual(result["reward"], -1.0)

    def test_zero_loss(self):
        model = StudyReward("C3", self.counts)
        losses = dict.fromkeys(model.MODES, 0.0)
        self.assertEqual(
            model.calculate(losses)["reward"], 0.0
        )

    def test_bus_only(self):
        model = StudyReward("C7", self.counts)
        losses = self.losses.copy()
        losses["bus"] = 20.0
        self.assertAlmostEqual(
            model.calculate(losses)["reward"], -2.0
        )

    def test_no_bus(self):
        counts = self.counts.copy()
        counts["bus"] = 0
        losses = self.losses.copy()
        losses["bus"] = 0.0
        model = StudyReward("C7", counts)
        self.assertEqual(
            model.calculate(losses)["reward"], 0.0
        )

    def test_negative_loss(self):
        model = StudyReward("C3", self.counts)
        losses = self.losses.copy()
        losses["bus"] = -1
        with self.assertRaises(ValueError):
            model.calculate(losses)

    def test_invalid_scenario(self):
        with self.assertRaises(ValueError):
            StudyReward("C99", self.counts)

    def test_invalid_number(self):
        model = StudyReward("C3", self.counts)
        losses = self.losses.copy()
        losses["bus"] = math.nan
        with self.assertRaises(ValueError):
            model.calculate(losses)

    def test_inconsistent_demand(self):
        counts = self.counts.copy()
        counts["bus"] = 0
        model = StudyReward("C3", counts)
        with self.assertRaises(ValueError):
            model.calculate(self.losses)

    def test_additivity(self):
        model = StudyReward("C3", self.counts)
        half = {k: v / 2 for k, v in self.losses.items()}
        single = model.calculate(half)["reward"]
        total = model.calculate(self.losses)["reward"]
        self.assertAlmostEqual(2 * single, total)


if __name__ == "__main__":
    unittest.main(verbosity=2)
