# angepasst mithilfe OpenAI

from study_bus_schedule import BusSchedule
import statistics

a = BusSchedule(seed=42).generate()
b = BusSchedule(seed=42).generate()
c = BusSchedule(seed=43).generate()

print("--- Funktionstests ---")

def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(name, ": bestanden")

check("Reproduzierbarkeit", a == b)
check("Unterschiedliche Seeds", a != c)
check("Busanzahl", len(a) == 24)

check(
    "Eindeutige IDs",
    len({x["id"] for x in a}) == len(a)
)

check(
    "Zeitliche Sortierung",
    all(
        x["departure"] <= y["departure"]
        for x, y in zip(a, a[1:])
    )
)

check(
    "Abweichungsgrenzen",
    all(abs(x["deviation"]) <= 120 for x in a)
)

check(
    "Simulationszeitraum",
    all(x["in_window"] for x in a)
)

for direction in ["D1", "D2"]:

    data = [
        x for x in a
        if x["direction"] == direction
    ]

    check(
        "Anzahl " + direction,
        len(data) == 12
    )

    check(
        "Solltakt " + direction,
        all(
            y["planned"] - x["planned"] == 600
            for x, y in zip(data, data[1:])
        )
    )

check(
    "Keine Variation",
    all(
        x["deviation"] == 0
        for x in BusSchedule(variation=0).generate()
    )
)

deviations = []

for seed in range(1000):

    buses = BusSchedule(seed=seed).generate()

    deviations.extend(
        x["deviation"] for x in buses
    )

mean = statistics.mean(deviations)
std = statistics.pstdev(deviations)

print("\n--- Statistische Validierung ---")
print("Anzahl Seeds:", 1000)
print("Generierte Busfahrten:", len(deviations))
print("Mittlere Abweichung:", round(mean, 3), "s")
print("Standardabweichung:", round(std, 3), "s")
print("Minimum:", min(deviations), "s")
print("Maximum:", max(deviations), "s")

check("Mittelwert nahe null", abs(mean) < 2)
check("Standardabweichung plausibel", 47 < std < 51)

check(
    "Alle Abweichungen innerhalb der Grenzen",
    all(-120 <= d <= 120 for d in deviations)
)

print("\nAlle Funktionstests bestanden.")
print("Ausgefuehrte SUMO-Simulationen: 0")
print("PPO-Trainingsschritte: 0")
