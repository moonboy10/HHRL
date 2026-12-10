# angepasst mithilfe OpenAI

import argparse
import csv
import math
import copy
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timedelta


ROOT = Path(__file__).resolve().parent
SUMO_DIR = ROOT / "envs/sumo_files_hamburg_28768"

WOCHENTAGE = [
    "Montag", "Dienstag", "Mittwoch",
    "Donnerstag", "Freitag", "Samstag", "Sonntag"
]

VERKEHRSSTROEME = [
    "K1", "K2", "FG_3_4", "FG_4_3"
]


# Verkehrsdaten aus CSV einlesen
def read_demand(csv_path):

    nachfrage = {}

    with Path(csv_path).open(
        encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f, delimiter=";")

        for zeile in reader:

            tag = WOCHENTAGE.index(zeile["weekday"])
            stunde = int(zeile["hour"])

            if not 0 <= stunde <= 23:
                raise ValueError("Ungueltige Stunde")

            schluessel = (tag, stunde)

            if schluessel in nachfrage:
                raise ValueError(
                    f"Doppelter Eintrag: {schluessel}"
                )

            werte = {}

            for strom in VERKEHRSSTROEME:

                wert = zeile[strom].strip()

                if not wert:

                    werte[strom] = None
                    continue

                q = float(wert.replace(",", "."))

                if not math.isfinite(q) or q < 0:
                    raise ValueError(
                        f"Ungueltige Verkehrsstaerke: {q}"
                    )

                werte[strom] = q

            nachfrage[schluessel] = werte

    return nachfrage


# Simulationszeitraum in Stundenintervalle aufteilen
def get_intervals(startzeit, dauer):

    sekunde = 0

    while sekunde < dauer:

        zeitpunkt = startzeit + timedelta(
            seconds=sekunde
        )

        naechste_stunde = (
            zeitpunkt.replace(minute=0, second=0)
            + timedelta(hours=1)
        )

        rest = int(
            (naechste_stunde - zeitpunkt).total_seconds()
        )

        ende = min(sekunde + rest, dauer)

        yield sekunde, ende, zeitpunkt

        sekunde = ende


# SUMO-Routendateien erzeugen
def generate_demand(csv_path, startzeit, dauer, output_dir):

    if dauer <= 0:
        raise ValueError("Dauer muss positiv sein")

    nachfrage = read_demand(csv_path)

    kfz_vorlage = ET.parse(
        SUMO_DIR / "morgen_stoch.rou.xml"
    ).getroot()

    fg_vorlage = ET.parse(
        SUMO_DIR / "pedestrian_flows.rou.xml"
    ).getroot()

    kfz_root = ET.Element("routes")
    fg_root = ET.Element("routes")

    # Fahrzeugtypverteilung und Routen uebernehmen
    for element in kfz_vorlage:

        if element.tag in ["vTypeDistribution", "route"]:
            kfz_root.append(copy.deepcopy(element))

    # Bestehende Flow-Definitionen uebernehmen
    kfz_flows = {
        e.get("route"): e
        for e in kfz_vorlage.findall("flow")
    }

    fg_flows = {
        e.get("id"): e
        for e in fg_vorlage.findall("personFlow")
    }

    erwartete_kfz = 0.0
    erwartete_fg = 0.0

    for index, (beginn, ende, zeitpunkt) in enumerate(
        get_intervals(startzeit, dauer)
    ):

        schluessel = (
            zeitpunkt.weekday(),
            zeitpunkt.hour
        )

        werte = nachfrage.get(schluessel, {})

        for strom in VERKEHRSSTROEME:

            q = werte.get(strom)

            if q is None:
                raise ValueError(
                    f"Fehlende Verkehrsdaten: "
                    f"{zeitpunkt}, {strom}"
                )

            if q == 0:
                continue

            # Verkehrsstaerke pro Stunde in Rate
            # pro Sekunde umrechnen
            rate = q / 3600

            if strom in ["K1", "K2"]:

                flow = copy.deepcopy(kfz_flows[strom])
                ziel = kfz_root

                erwartete_kfz += (
                    rate * (ende - beginn)
                )

            else:

                flow = copy.deepcopy(fg_flows[strom])
                ziel = fg_root

                erwartete_fg += (
                    rate * (ende - beginn)
                )

            flow.set("id", f"{strom}_{index:06d}")
            flow.set("begin", str(beginn))
            flow.set("end", str(ende))
            flow.set("period", f"exp({rate:.12g})")

            ziel.append(flow)

    # Ausgabeverzeichnis erst nach erfolgreicher
    # Validierung aller benoetigten Daten erstellen
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    for root, name in [
        (kfz_root, "daily_vehicle_flows.rou.xml"),
        (fg_root, "daily_pedestrian_flows.rou.xml")
    ]:

        ET.indent(root, space="    ")

        ET.ElementTree(root).write(
            output_dir / name,
            encoding="utf-8",
            xml_declaration=True
        )

    print("Routendateien erfolgreich erstellt.")
    print("Ausgabeordner:", output_dir)
    print("Simulationsbeginn:", startzeit)
    print("Simulationsdauer:", dauer, "s")
    print("Kfz-Flows:", len(kfz_root.findall("flow")))
    print("FG-Flows:", len(fg_root.findall("personFlow")))
    print("Erwartete Kfz:", round(erwartete_kfz, 2))
    print("Erwartete FG:", round(erwartete_fg, 2))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        default=SUMO_DIR / "traffic_demand_week.csv"
    )

    parser.add_argument("--start-date", required=True)
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--duration", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    try:

        startzeit = datetime.fromisoformat(
            f"{args.start_date}T{args.start_time}"
        )

        if startzeit.tzinfo is not None or startzeit.microsecond:
            raise ValueError(
                "Lokale Startzeit in ganzen Sekunden erwartet"
            )

        generate_demand(
            args.csv,
            startzeit,
            args.duration,
            args.output_dir
        )

    except (ValueError, KeyError, OSError) as exc:

        parser.error(str(exc))
