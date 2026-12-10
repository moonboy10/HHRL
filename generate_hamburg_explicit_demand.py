# angepasst mithilfe OpenAI

import argparse
import copy
import random
import math
import json
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import Counter

from generate_hamburg_demand import (
    SUMO_DIR,
    VERKEHRSSTROEME,
    read_demand,
    get_intervals
)


def generate_explicit_demand(
    csv_path,
    startzeit,
    dauer,
    output_dir,
    seed
):

    if dauer <= 0:
        raise ValueError("Dauer muss positiv sein")

    if seed < 0:
        raise ValueError("Seed darf nicht negativ sein")

    if startzeit.tzinfo is not None or startzeit.microsecond:
        raise ValueError(
            "Lokale Startzeit in ganzen Sekunden erwartet"
        )

    nachfrage = read_demand(csv_path)

    kfz_vorlage = ET.parse(
        SUMO_DIR / "morgen_stoch.rou.xml"
    ).getroot()

    fg_vorlage = ET.parse(
        SUMO_DIR / "pedestrian_flows.rou.xml"
    ).getroot()

    kfz_root = ET.Element("routes")
    fg_root = ET.Element("routes")

    verteilung = kfz_vorlage.find(
        "vTypeDistribution[@id='Kfz']"
    )

    if verteilung is None:
        raise ValueError("Fahrzeugtypverteilung fehlt")

    typen = []
    gewichte = []

    # Einzelne Fahrzeugtypen uebernehmen

    for element in verteilung.findall("vType"):

        typ = copy.deepcopy(element)

        typen.append(typ.attrib["id"])

        gewicht = float(
            typ.attrib.pop("probability")
        )

        if not math.isfinite(gewicht) or gewicht < 0:
            raise ValueError("Ungueltige Typwahrscheinlichkeit")

        gewichte.append(gewicht)

        kfz_root.append(typ)

    if not typen or sum(gewichte) <= 0:
        raise ValueError("Ungueltige Fahrzeugtypverteilung")

    # Originale Routen uebernehmen

    for route in kfz_vorlage.findall("route"):

        kfz_root.append(copy.deepcopy(route))

    kfz_flows = {
        e.get("route"): e
        for e in kfz_vorlage.findall("flow")
    }

    fg_flows = {
        e.get("id"): e
        for e in fg_vorlage.findall("personFlow")
    }

    # Getrennte Zufallszahlengeneratoren

    rng_ankunft = {
        strom: random.Random(f"{seed}:arrival:{strom}")
        for strom in VERKEHRSSTROEME
    }

    rng_typ = {
        strom: random.Random(f"{seed}:type:{strom}")
        for strom in ["K1", "K2"]
    }

    zaehler = Counter()
    typzaehler = Counter()
    erwartet = Counter()

    fahrzeuge = []
    fussgaenger = []

    for beginn, ende, zeitpunkt in get_intervals(
        startzeit, dauer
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

            rate = q / 3600

            erwartet[strom] += rate * (ende - beginn)

            t = float(beginn)

            while True:

                t += rng_ankunft[strom].expovariate(rate)

                if t >= ende:
                    break

                # Zeitraster entsprechend SUMO-Schrittweite
                depart = math.floor(t * 10) / 10

                zaehler[strom] += 1

                ident = (
                    f"{strom}_{zaehler[strom]:08d}"
                )

                if strom in ["K1", "K2"]:

                    element = copy.deepcopy(
                        kfz_flows[strom]
                    )

                    element.tag = "vehicle"

                    typ = rng_typ[strom].choices(
                        typen,
                        weights=gewichte,
                        k=1
                    )[0]

                    element.set("type", typ)

                    typzaehler[typ] += 1

                    ziel = fahrzeuge

                else:

                    element = copy.deepcopy(
                        fg_flows[strom]
                    )

                    element.tag = "person"

                    ziel = fussgaenger

                for attribut in [
                    "begin", "end", "period"
                ]:

                    element.attrib.pop(attribut, None)

                element.set("id", ident)
                element.set("depart", f"{depart:.1f}")

                ziel.append(
                    (depart, ident, element)
                )

    # Chronologische Sortierung

    for daten, root in [
        (fahrzeuge, kfz_root),
        (fussgaenger, fg_root)
    ]:

        daten.sort(
            key=lambda e: (e[0], e[1])
        )

        for _, _, element in daten:

            root.append(element)

    # Ausgabeverzeichnis erstellen

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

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

    # Metadaten fuer wissenschaftliche Dokumentation

    metadata = {
        "mode": "explicit",
        "demand_seed": seed,
        "start_datetime": startzeit.isoformat(),
        "duration_s": dauer,
        "departure_resolution_s": 0.1,
        "expected_counts": {
            s: erwartet[s]
            for s in VERKEHRSSTROEME
        },
        "generated_counts": {
            s: zaehler[s]
            for s in VERKEHRSSTROEME
        },
        "vehicle_type_counts": dict(typzaehler)
    }

    with (output_dir / "demand_metadata.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(metadata, f, indent=4)

    print("Explizite Routendateien erstellt.")
    print("Ausgabeordner:", output_dir)
    print("Nachfrage-Seed:", seed)
    print("Simulationsbeginn:", startzeit)
    print("Simulationsdauer:", dauer, "s")

    print("\n--- Verkehrsnachfrage ---")

    for strom in VERKEHRSSTROEME:

        print(
            f"{strom:10s} | "
            f"Erwartet: {erwartet[strom]:9.2f} | "
            f"Generiert: {zaehler[strom]}"
        )

    print("\nKfz insgesamt:", len(fahrzeuge))
    print("FG insgesamt:", len(fussgaenger))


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

    parser.add_argument(
        "--demand-seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    try:

        startzeit = datetime.fromisoformat(
            f"{args.start_date}T{args.start_time}"
        )

        generate_explicit_demand(
            args.csv,
            startzeit,
            args.duration,
            args.output_dir,
            args.demand_seed
        )

    except (ValueError, KeyError, OSError) as exc:

        parser.error(str(exc))
