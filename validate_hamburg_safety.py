# angepasst mithilfe OpenAI

import argparse
import csv
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter
from itertools import groupby

ROOT = Path(__file__).resolve().parent

LISA_DATEI = (
    ROOT / "virtual_controller/Hamburg_Test_SUMO/z1_fg28768.xml"
)

SIGNALGRUPPEN = ["K1", "K2", "F3"]

GRUEN = {"G", "g"}


def read_requirements(datei):

    root = ET.parse(datei).getroot()

    for e in root.iter():
        e.tag = e.tag.split("}")[-1]

    anforderungen = {}

    for sg in root.iter("Signalgruppe"):

        name = sg.findtext("Bezeichnung")

        if name not in SIGNALGRUPPEN:
            continue

        anforderungen[name] = {
            "min_gruen": float(sg.findtext("MinFrei")),
            "min_rot": float(sg.findtext("MinGesperrt")),
            "gelb": sg.findtext(
                "AbwurfUebergang//Zeitdauer"
            ),
            "rotgelb": sg.findtext(
                "AnwurfUebergang//Zeitdauer"
            )
        }

    if set(anforderungen) != set(SIGNALGRUPPEN):
        raise ValueError("Signalgruppendefinition unvollstaendig")

    matrix = root.find(
        ".//SicherheitsZwischenzeitenmatrix"
    )

    if matrix is None:
        raise ValueError("Sicherheitsmatrix fehlt")

    zwischenzeiten = {}

    for e in matrix.findall("ZwiZt"):

        a = e.findtext("Raeumer")
        b = e.findtext("Einfahrer")

        if a in SIGNALGRUPPEN and b in SIGNALGRUPPEN:

            zwischenzeiten[(a, b)] = float(
                e.findtext("T")
            )

    if not zwischenzeiten:
        raise ValueError("Keine relevanten Zwischenzeiten")

    return anforderungen, zwischenzeiten


def validate(results_dir, expected_duration):

    anforderungen, zwischenzeiten = read_requirements(
        LISA_DATEI
    )

    with (results_dir / "signals.csv").open(
        encoding="utf-8"
    ) as f:

        daten = list(csv.DictReader(f))

    if not daten:
        raise ValueError("Signalprotokoll ist leer")

    fehler = Counter()
    pruefungen = Counter()
    beispiele = []

    def pruefen(kategorie, bedingung, beschreibung):

        pruefungen[kategorie] += 1

        if not bedingung:

            fehler[kategorie] += 1

            if len(beispiele) < 20:
                beispiele.append(beschreibung)

    # Vollstaendigkeit und zulaessige Signalbilder

    pruefen(
        "Vollstaendigkeit",
        len(daten) == expected_duration,
        "Datensatzanzahl stimmt nicht"
    )

    for i, r in enumerate(daten):

        pruefen(
            "Zeitreihe",
            int(r["time_s"]) == i,
            f"Zeitfehler bei Zeile {i}"
        )

        for sg in SIGNALGRUPPEN:

            erlaubt = (
                {"G", "r", "y", "u"}
                if sg in ("K1", "K2")
                else {"G", "r"}
            )

            pruefen(
                "Signalbilder",
                r[f"SUMO_{sg}"] in erlaubt,
                f"Sekunde {i}: {sg} ungueltig"
            )

    # Gruenkonflikte und Zwischenzeiten

    vorher = {
        sg: daten[0][f"SUMO_{sg}"] in GRUEN
        for sg in SIGNALGRUPPEN
    }

    letztes_gruenende = {}

    messungen = {
        paar: [] for paar in zwischenzeiten
    }

    for r in daten:

        t = int(r["time_s"])

        aktuell = {
            sg: r[f"SUMO_{sg}"] in GRUEN
            for sg in SIGNALGRUPPEN
        }

        for sg in SIGNALGRUPPEN:

            if vorher[sg] and not aktuell[sg]:

                letztes_gruenende[sg] = t

        for (a, b), soll in zwischenzeiten.items():

            pruefen(
                "Gruenkonflikte",
                not (aktuell[a] and aktuell[b]),
                f"Sekunde {t}: Konflikt {a}/{b}"
            )

            if aktuell[b] and not vorher[b]:

                if a in letztes_gruenende:

                    ist = t - letztes_gruenende[a]

                    messungen[(a, b)].append(ist)

                    pruefen(
                        "Zwischenzeiten",
                        ist >= soll,
                        f"Sekunde {t}: {a}->{b}: "
                        f"{ist} statt mindestens {soll} s"
                    )

        vorher = aktuell

    # Signalabschnitte und Signaluebergaenge

    for sg in SIGNALGRUPPEN:

        soll = anforderungen[sg]

        abschnitte = [
            (zustand, len(list(gruppe)))
            for zustand, gruppe in groupby(
                daten,
                key=lambda r: r[f"SUMO_{sg}"]
            )
        ]

        if sg in ("K1", "K2"):

            erlaubt = {
                ("G", "y"),
                ("y", "r"),
                ("r", "u"),
                ("u", "G")
            }

        else:

            erlaubt = {
                ("G", "r"),
                ("r", "G")
            }

        zeit = 0

        for i, (zustand, dauer) in enumerate(abschnitte):

            # Einschaltvorgang gesondert behandeln

            if i > 0:

                uebergang = (
                    abschnitte[i-1][0], zustand
                )

                if not (
                    sg in ("K1", "K2")
                    and zeit == 6
                    and uebergang == ("r", "G")
                ):

                    pruefen(
                        "Signaluebergaenge",
                        uebergang in erlaubt,
                        f"Sekunde {zeit}: {sg} {uebergang}"
                    )

            zeit += dauer

            # Randabschnitte koennen abgeschnitten sein

            if i == 0 or i == len(abschnitte)-1:
                continue

            if zustand == "G":

                pruefen(
                    "Mindestgruen",
                    dauer >= soll["min_gruen"],
                    f"{sg}: Gruenzeit {dauer} s"
                )

            elif zustand == "r":

                pruefen(
                    "Mindestrot",
                    dauer >= soll["min_rot"],
                    f"{sg}: Rotzeit {dauer} s"
                )

            elif zustand == "y" and soll["gelb"] is not None:

                pruefen(
                    "Standardgelbzeit",
                    dauer == float(soll["gelb"]),
                    f"{sg}: Gelbzeit {dauer} s"
                )

            elif zustand == "u" and soll["rotgelb"] is not None:

                pruefen(
                    "Standardrotgelbzeit",
                    dauer == float(soll["rotgelb"]),
                    f"{sg}: Rotgelbzeit {dauer} s"
                )

    print("--- Zwischenzeiten ---")

    for (a, b), soll in zwischenzeiten.items():

        werte = messungen[(a, b)]

        print(
            f"{a} -> {b} | Soll: {soll:g} s | "
            f"Messungen: {len(werte)} | "
            f"Minimum: {min(werte) if werte else 'n/a'}"
        )

    print("\n--- Sicherheitspruefbericht ---")

    for name, anzahl in pruefungen.items():

        print(
            f"{name:25s} | "
            f"Pruefungen: {anzahl:7d} | "
            f"Fehler: {fehler[name]}"
        )

    print("\nGesamtpruefungen:", sum(pruefungen.values()))
    print("Gesamtfehler:", sum(fehler.values()))

    for beispiel in beispiele:
        print("Fehler:", beispiel)

    return sum(fehler.values()) == 0


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--expected-duration",
        type=int,
        required=True
    )

    args = parser.parse_args()

    if args.expected_duration <= 0:
        parser.error("Simulationsdauer muss positiv sein")

    bestanden = validate(
        args.results_dir,
        args.expected_duration
    )

    print("Pruefung bestanden:", bestanden)

    raise SystemExit(0 if bestanden else 1)
