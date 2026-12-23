# angepasst mithilfe OpenAI
# Gewichtete Reward-Funktion der Hamburger Fallstudie

import json
import math
from pathlib import Path


class StudyReward:

    MODES = ("bus", "kfz", "pedestrian", "bicycle")

    def __init__(self, scenario, demand_counts):

        path = (
            Path(__file__).resolve().parent
            / "config/study/reward_scenarios.json"
        )

        scenarios = json.loads(
            path.read_text(encoding="utf-8")
        )

        if scenario not in scenarios:
            raise ValueError("Unbekanntes Szenario")

        bus_weight = scenarios[scenario]

        if (
            type(bus_weight) not in (int, float)
            or not math.isfinite(bus_weight)
            or not 0 <= bus_weight <= 1
        ):
            raise ValueError("Ungueltige Busgewichtung")

        remaining = (1.0 - bus_weight) / 3.0

        self.scenario = scenario

        self.weights = {
            "bus": bus_weight,
            "kfz": remaining,
            "pedestrian": remaining,
            "bicycle": remaining
        }

        if set(demand_counts) != set(self.MODES):
            raise ValueError("Unvollstaendige Verkehrsnachfrage")

        self.demand_counts = dict(demand_counts)

        for count in self.demand_counts.values():
            if type(count) is not int or count < 0:
                raise ValueError("Ungueltige Verkehrsnachfrage")

    def calculate(self, losses):

        # Ausschliesslich neu entstandene Verlustzeiten
        # des aktuellen Entscheidungsintervalls.

        if set(losses) != set(self.MODES):
            raise ValueError("Unvollstaendige Verlustzeiten")

        normalized = {}
        weighted = {}

        for mode in self.MODES:

            loss = losses[mode]
            count = self.demand_counts[mode]

            if (
                type(loss) not in (int, float)
                or not math.isfinite(loss)
                or loss < 0
            ):
                raise ValueError("Ungueltige Verlustzeit")

            if count == 0:

                if loss != 0:
                    raise ValueError(
                        "Verlustzeit ohne Verkehrsnachfrage"
                    )

                normalized[mode] = 0.0

            else:
                normalized[mode] = loss / count

            weighted[mode] = (
                self.weights[mode] * normalized[mode]
            )

        reward = -math.fsum(weighted.values())

        return {
            "reward": reward,
            "normalized_losses": normalized,
            "weighted_losses": weighted,
            "weights": self.weights.copy()
        }
