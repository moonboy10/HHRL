# angepasst mithilfe OpenAI

import argparse
import math
import xml.etree.ElementTree as ET

from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "envs/sumo_files_hamburg_28768/results"


def klassifizieren(eintraege, art, ende):

    abgeschlossen = []
    laufend = []
    nicht_gestartet = []

    for e in eintraege:

        depart = float(e.get("depart", "-1"))

        if art == "Kfz":
            arrival = float(e.get("arrival", "-1"))
        else:
            walk = e.findall("walk")
            arrival = (
                float(walk[-1].get("arrival", "-1"))
                if walk else -1
            )

        if depart < 0 or depart >= ende:
            nicht_gestartet.append(e)

        elif 0 <= arrival <= ende:
            abgeschlossen.append(e)

        else:
            laufend.append(e)

    return abgeschlossen, laufend, nicht_gestartet


def kennwerte(eintraege):

    if not eintraege:
        print("Keine Datensaetze vorhanden")
        return

    for attribut, bezeichnung in [
        ("waitingTime", "Wartezeit"),
        ("timeLoss", "Zeitverlust"),
        ("duration", "Wegedauer")
    ]:

        werte = []

        for e in eintraege:

            wert = float(e.get(attribut, "-1"))

            if math.isfinite(wert) and wert >= 0:
                werte.append(wert)

        if werte:
            print(
                f"{bezeichnung}: "
                f"Mittelwert {mean(werte):.2f} s | "
                f"Maximum {max(werte):.2f} s | "
                f"n={len(werte)}"
            )


def auswerten(ordner, ende):

    for art, datei, tag in [
        ("Kfz", "tripinfo.xml", "tripinfo"),
        ("Fussgaenger", "personinfo.xml", "personinfo")
    ]:

        root = ET.parse(ordner / datei).getroot()
        eintraege = root.findall(tag)

        fertig, laufend, nicht_gestartet = klassifizieren(
            eintraege, art, ende
        )

        print(f"\n--- {art} ---")

        print("Gestartet:", len(fertig) + len(laufend))
        print("Abgeschlossen:", len(fertig))
        print("Nicht abgeschlossen:", len(laufend))
        print("Nicht gestartet:", len(nicht_gestartet))

        print("\nAbgeschlossene Wege:")
        kennwerte(fertig)

        print("\nAlle gestarteten Wege:")
        kennwerte(fertig + laufend)

        if art == "Fussgaenger" and laufend:
            e = laufend[0]
            print("\nBeispiel nicht abgeschlossener Weg:")
            print(ET.tostring(e, encoding="unicode"))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["morgen", "tag", "abend"],
        default="morgen"
    )

    parser.add_argument(
        "--duration",
        type=int,
        required=True
    )

    args = parser.parse_args()

    ordner = max(
        RESULTS.glob(f"va_{args.scenario}_*"),
        key=lambda p: p.stat().st_mtime
    )

    print("Ergebnisordner:", ordner.name)

    auswerten(ordner, args.duration)
