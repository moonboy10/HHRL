# Dieses Skript wurde mithilfe von ChatGPT (OpenAI) erstellt.

"""
Erzeugung einer reproduzierbaren Verkehrsnachfrage
auf Grundlage der importierten Verkehrszählungen.

Untersuchungszeitraum: 06:00 bis 19:00 Uhr.
Busse werden separat über den GTFS-Fahrplan integriert.
"""

import csv
import random

from pathlib import Path
from collections import Counter


# Zeitliche Grenzen des Untersuchungszeitraums.
# Alle Zeitangaben werden intern in Sekunden verarbeitet.
START = 6 * 3600
END = 19 * 3600


def read_csv(path):
    """Importierte CSV-Dateien mit Semikolon einlesen."""

    with Path(path).open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file, delimiter=";"))


def generate_demand(folder, seed=42):
    """
    Erzeugt individuelle Abfahrtszeitpunkte.

    Die Gesamtzahl je Verkehrsart, Fahrtrichtung und
    Erhebungsintervall bleibt exakt erhalten.
    """

    folder = Path(folder)

    motor = read_csv(folder / "Kfz_Stunden.csv")
    active = read_csv(folder / "Rad_Fuss_15min.csv")

    # Vollständigkeit der importierten Zeitachsen prüfen.
    if [int(r["Stunde"]) for r in motor] != list(range(24)):
        raise ValueError("Stundenfolge unvollständig.")

    expected_times = [
        f"{6+i//4:02d}:{15*(i%4):02d}"
        for i in range(52)
    ]

    if [r["Beginn"] for r in active] != expected_times:
        raise ValueError("Viertelstundenfolge fehlerhaft.")

    events = []
    expected = Counter()

    def generate_interval(mode, direction, start, duration, count):
        """
        Verteilt die vorgegebene Anzahl gleichverteilt
        innerhalb eines Zeitintervalls.

        Jede Kombination erhält einen eigenen Zufallsstrom.
        Dadurch bleiben andere Verkehrsarten unverändert,
        wenn einzelne Verkehrsmengen angepasst werden.
        """

        if count < 0:
            raise ValueError("Negative Verkehrsstärke.")

        rng = random.Random(
            f"{seed}_{mode}_{direction}_{start}"
        )

        expected[(mode, direction, start)] += count

        for i in range(count):

            # Zufälliger Abfahrtszeitpunkt im 0,1-s-Raster.
            # Die obere Intervallgrenze ist ausgeschlossen.
            offset = rng.randrange(duration * 10)

            departure = (
                (start - START) * 10 + offset
            ) / 10

            events.append({
                "id": f"{mode}_{direction}_{start}_{i:06d}",
                "type": mode,
                "direction": direction,
                "depart": departure,
                "interval_start": start
            })

    # Pkw und Lkw werden getrennt nach Fahrtrichtung
    # aus den stündlichen Verkehrszählungen übernommen.
    # Busse sind bereits aus den Lkw-Zahlen herausgerechnet.
    for row in motor:

        hour = int(row["Stunde"])

        if not 6 <= hour < 19:
            continue

        for direction in ("WO", "OW"):

            for mode, column in [
                ("pkw", "Pkw"),
                ("lkw", "Lkw_ohne_Bus")
            ]:

                generate_interval(
                    mode,
                    direction,
                    hour * 3600,
                    3600,
                    int(row[f"{column}_{direction}"])
                )

    # Rad- und Fußverkehr behalten ihre ursprüngliche
    # zeitliche Auflösung von jeweils 15 Minuten.
    for row in active:

        hour, minute = map(
            int, row["Beginn"].split(":")
        )

        start = hour * 3600 + minute * 60

        for mode, direction, column in [
            ("rad", "OW", "Rad_OW"),
            ("rad", "WO", "Rad_WO"),
            ("fg", "NS", "FG_NS"),
            ("fg", "SN", "FG_SN")
        ]:

            generate_interval(
                mode,
                direction,
                start,
                900,
                int(row[column])
            )

    # Chronologische Sortierung für die spätere
    # Übergabe an SUMO.
    events.sort(key=lambda e: (e["depart"], e["id"]))

    # Unabhängige Kontrolle anhand der tatsächlich
    # generierten Abfahrtszeitpunkte.
    actual = Counter()

    for event in events:

        duration = (
            3600 if event["type"] in ("pkw", "lkw")
            else 900
        )

        interval = START + (
            int(event["depart"]) // duration
        ) * duration

        actual[(
            event["type"],
            event["direction"],
            interval
        )] += 1

    if actual != expected:
        raise ValueError("Intervallmengen stimmen nicht überein.")

    if len({e["id"] for e in events}) != len(events):
        raise ValueError("Doppelte Verkehrsteilnehmer-IDs.")

    if not all(
        0 <= e["depart"] < END - START
        for e in events
    ):
        raise ValueError("Ungültige Abfahrtszeiten.")

    return events
