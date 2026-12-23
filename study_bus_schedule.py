# angepasst mithilfe OpenAI
# Stochastischer Busfahrplangenerator

import random
import math


class BusSchedule:

    def __init__(
        self,
        seed=42,
        interval=600,
        variation=120
    ):

        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("Ungueltiger Takt")

        if not math.isfinite(variation) or variation < 0:
            raise ValueError("Ungueltige Abweichung")

        if 2 * variation >= interval:
            raise ValueError("Moegliche Fahrplanueberschneidung")

        self.seed = seed
        self.interval = interval
        self.variation = variation

    def generate_direction(
        self, direction, duration, offset
    ):

        if duration <= 0 or not math.isfinite(duration):
            raise ValueError("Ungueltige Dauer")

        if not 0 <= offset < self.interval:
            raise ValueError("Ungueltiger Startversatz")

        rng = random.Random(
            f"bus:{self.seed}:{direction}"
        )

        buses = []
        index = 0

        while True:

            planned = offset + index * self.interval

            if planned >= duration:
                break

            deviation = round(
                rng.triangular(
                    -self.variation,
                    self.variation,
                    0
                ), 1
            )

            departure = round(planned + deviation, 1)

            buses.append({
                "id": f"bus_{direction}_{index:05d}",
                "direction": direction,
                "planned": planned,
                "deviation": deviation,
                "departure": departure,
                "in_window": 0 <= departure < duration
            })

            index += 1

        return buses

    def generate(
        self,
        duration=7200,
        offset_1=180,
        offset_2=420
    ):

        buses = (
            self.generate_direction(
                "D1", duration, offset_1
            )
            + self.generate_direction(
                "D2", duration, offset_2
            )
        )

        return sorted(
            buses,
            key=lambda b: b["departure"]
        )
