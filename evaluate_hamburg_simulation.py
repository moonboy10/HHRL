# angepasst mithilfe OpenAI

import argparse
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path


def kennwerte(werte):

    daten = np.asarray(werte, dtype=float)

    if len(daten) == 0:
        raise ValueError("Keine Daten vorhanden")

    if not np.all(np.isfinite(daten)):
        raise ValueError("Ungueltige numerische Werte")

    if np.any(daten < 0):
        raise ValueError("Negative Kennwerte")

    return {
        "count": len(daten),
        "mean": float(np.mean(daten)),
        "median": float(np.median(daten)),
        "p95": float(np.percentile(daten, 95)),
        "max": float(np.max(daten)),
        "sum": float(np.sum(daten))
    }


def read_vehicles(results_dir):

    root = ET.parse(
        Path(results_dir) / "tripinfo.xml"
    ).getroot()

    fahrzeuge = []

    for e in root.findall("tripinfo"):

        ident = e.attrib["id"]

        depart = float(e.attrib["depart"])
        arrival = float(e.attrib["arrival"])
        depart_delay = float(e.attrib["departDelay"])

        if depart < 0 or arrival < depart:
            raise ValueError(
                f"Unvollstaendige Fahrt: {ident}"
            )

        if e.get("vaporized", ""):
            raise ValueError(
                f"Entferntes Fahrzeug: {ident}"
            )

        duration = float(e.attrib["duration"])
        time_loss = float(e.attrib["timeLoss"])

        fahrzeuge.append({
            "id": ident,
            "stream": ident.split("_")[0],
            "vehicle_type": e.attrib["vType"],
            "depart": depart,
            "scheduled_depart": depart - depart_delay,
            "arrival": arrival,
            "duration": duration,
            "waiting_time": float(e.attrib["waitingTime"]),
            "waiting_count": int(e.attrib["waitingCount"]),
            "time_loss": time_loss,
            "depart_delay": depart_delay,
            "total_duration": duration + depart_delay,
            "total_time_loss": time_loss + depart_delay,
            "route_length": float(e.attrib["routeLength"])
        })

    ids = [e["id"] for e in fahrzeuge]

    if len(ids) != len(set(ids)):
        raise ValueError("Doppelte Fahrzeug-IDs")

    return fahrzeuge


def read_persons(results_dir):

    root = ET.parse(
        Path(results_dir) / "personinfo.xml"
    ).getroot()

    personen = []

    for e in root.findall("personinfo"):

        ident = e.attrib["id"]

        walks = e.findall("walk")

        if len(walks) != 1:
            raise ValueError(
                f"Unerwartete Anzahl Fusswege: {ident}"
            )

        walk = walks[0]

        depart = float(e.attrib["depart"])
        arrival = float(walk.attrib["arrival"])

        if depart < 0 or arrival < depart:
            raise ValueError(
                f"Unvollstaendiger Fussweg: {ident}"
            )

        personen.append({
            "id": ident,
            "stream": ident.rsplit("_", 1)[0],
            "depart": depart,
            "arrival": arrival,
            "duration": float(e.attrib["duration"]),
            "waiting_time": float(e.attrib["waitingTime"]),
            "time_loss": float(e.attrib["timeLoss"]),
            "route_length": float(walk.attrib["routeLength"])
        })

    ids = [e["id"] for e in personen]

    if len(ids) != len(set(ids)):
        raise ValueError("Doppelte Personen-IDs")

    return personen


def print_metrics(titel, daten, attribute):

    print("\n---", titel, "---")
    print("Anzahl:", len(daten))

    print(
        f"{'Kennwert':20s}"
        f"{'Mittelwert':>12s}"
        f"{'Median':>12s}"
        f"{'P95':>12s}"
        f"{'Maximum':>12s}"
        f"{'Summe':>15s}"
    )

    for attribut in attribute:

        k = kennwerte([
            e[attribut] for e in daten
        ])

        print(
            f"{attribut:20s}"
            f"{k['mean']:12.3f}"
            f"{k['median']:12.3f}"
            f"{k['p95']:12.3f}"
            f"{k['max']:12.3f}"
            f"{k['sum']:15.3f}"
        )


def evaluate(results_dir):

    fahrzeuge = read_vehicles(results_dir)
    personen = read_persons(results_dir)

    kfz_attribute = [
        "duration",
        "waiting_time",
        "waiting_count",
        "time_loss",
        "depart_delay",
        "total_duration",
        "total_time_loss"
    ]

    fg_attribute = [
        "duration",
        "waiting_time",
        "time_loss"
    ]

    print_metrics(
        "Kfz insgesamt",
        fahrzeuge,
        kfz_attribute
    )

    for strom in ["K1", "K2"]:

        daten = [
            e for e in fahrzeuge
            if e["stream"] == strom
        ]

        if daten:
            print_metrics(
                strom,
                daten,
                kfz_attribute
            )

    print_metrics(
        "Fussgaenger insgesamt",
        personen,
        fg_attribute
    )

    for strom in ["FG_3_4", "FG_4_3"]:

        daten = [
            e for e in personen
            if e["stream"] == strom
        ]

        if daten:
            print_metrics(
                strom,
                daten,
                fg_attribute
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    evaluate(args.results_dir)
