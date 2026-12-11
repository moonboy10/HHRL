# angepasst mithilfe OpenAI
"""Controller-independent CSV evaluation for completed explicit-demand runs."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from evaluate_hamburg_simulation import read_vehicles, read_persons, kennwerte

ROOT = Path(__file__).resolve().parent

GROUPS = {
    "Kfz": ("K1", "K2"),
    "K1": ("K1",),
    "K2": ("K2",),
    "FG": ("FG_3_4", "FG_4_3"),
    "FG_3_4": ("FG_3_4",),
    "FG_4_3": ("FG_4_3",),
}

VEH_METRICS = (
    "duration",
    "waiting_time",
    "waiting_count",
    "time_loss",
    "depart_delay",
    "total_duration",
    "total_time_loss"
)

FG_METRICS = (
    "duration",
    "waiting_time",
    "time_loss"
)

LANES = {"3_1": "K1", "1_1": "K2"}
SIGNALS = ("K1", "K2", "F3")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashed_input(meta, filename):

    matches = [
        (p, v)
        for p, v in meta["input_files"].items()
        if Path(p).name == filename
    ]

    require(
        len(matches) == 1,
        f"Input nicht eindeutig: {filename}"
    )

    name, expected = matches[0]
    path = ROOT / name

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    require(
        h.hexdigest() == expected["sha256"],
        f"Input veraendert: {path}"
    )

    return path


def periods(start, duration, kind):

    if kind == "total":
        return [(0, duration)]

    out = []
    a = 0

    while a < duration:

        now = start + timedelta(seconds=a)

        if kind == "hour":

            end = now.replace(
                minute=0,
                second=0,
                microsecond=0
            ) + timedelta(hours=1)

        else:

            end = now.replace(
                hour=0,
                minute=0,
                second=0,
                microsecond=0
            ) + timedelta(days=1)

        b = min(
            duration,
            int((end - start).total_seconds())
        )

        require(b > a, "Ungueltige Zeitgrenze")

        out.append((a, b))
        a = b

    return out


def period_fields(start, kind, a, b):

    return {
        "period": kind,
        "start_s": a,
        "end_s": b,
        "start_datetime": (
            start + timedelta(seconds=a)
        ).isoformat(),
        "end_datetime": (
            start + timedelta(seconds=b)
        ).isoformat()
    }


def demand_join(
    data, path, tag, duration, allowed_streams
):

    scheduled = {}

    for e in ET.parse(path).getroot().findall(tag):

        ident = e.attrib["id"]

        require(
            ident not in scheduled,
            f"Doppelte Nachfrage-ID: {ident}"
        )

        t = float(e.attrib["depart"])

        require(
            np.isfinite(t) and 0 <= t < duration,
            f"Abfahrt ausserhalb Nachfrage: {ident}"
        )

        scheduled[ident] = t

    ids = {e["id"] for e in data}

    require(
        len(ids) == len(data),
        f"Doppelte Ergebnis-ID: {tag}"
    )

    require(
        ids == scheduled.keys(),
        f"{tag}: "
        f"{len(scheduled.keys() - ids)} fehlende, "
        f"{len(ids - scheduled.keys())} zusaetzliche IDs"
    )

    for e in data:

        require(
            e["stream"] in allowed_streams,
            f"Unbekannter Strom: {e['id']}"
        )

        t = scheduled[e["id"]]

        if tag == "vehicle":

            require(
                abs(e["scheduled_depart"] - t) <= 0.021,
                f"Abfahrtszeit inkonsistent: {e['id']}"
            )

        e["scheduled_depart"] = t

    return data


def trip_rows(
    data, start, duration, total, kind, groups
):

    rows = []

    for name in groups:

        streams = GROUPS[name]

        selected = [
            e for e in data
            if e["stream"] in streams
        ]

        dep = np.array([
            e["scheduled_depart"]
            for e in selected
        ], dtype=float)

        arr = np.array([
            e["arrival"]
            for e in selected
        ], dtype=float)

        metrics = (
            VEH_METRICS
            if streams[0].startswith("K")
            else FG_METRICS
        )

        require(
            np.all(np.isfinite(arr))
            and np.all(arr <= total),
            "Ankunft ausserhalb Simulation"
        )

        arrays = {
            metric: np.array(
                [e[metric] for e in selected],
                dtype=float
            )
            for metric in metrics
        }

        for a, b in periods(start, duration, kind):

            cohort = (dep >= a) & (dep < b)

            n = int(cohort.sum())

            arriving = (
                (arr >= a)
                & (
                    (arr < b)
                    | ((b == total) & (arr == b))
                )
            )

            late = (
                arr >= duration
                if total > duration
                else np.zeros(len(arr), dtype=bool)
            )

            common = {
                **period_fields(start, kind, a, b),
                "group": name,
                "demand_count": n,
                "arrivals_in_period": int(
                    arriving.sum()
                ),
                "cohort_arrivals_in_cooldown": int(
                    (cohort & late).sum()
                )
            }

            for metric in metrics:

                values = arrays[metric][cohort]

                stats = (
                    kennwerte(values)
                    if n
                    else dict(
                        count=0,
                        mean=None,
                        median=None,
                        p95=None,
                        max=None,
                        sum=0
                    )
                )

                rows.append({
                    **common,
                    "metric": metric,
                    "unit": (
                        "count"
                        if metric == "waiting_count"
                        else "s"
                    ),
                    **stats,
                    "count_over_80_s": (
                        int((values > 80).sum())
                        if name.startswith("FG")
                        and metric == "waiting_time"
                        else None
                    )
                })

    return rows


def read_queues(path, total, period):

    n = int(np.ceil(total / period - 1e-8))

    values = {
        lane: np.zeros((2, n), dtype=float)
        for lane in LANES
    }

    context = ET.iterparse(
        path, events=("start", "end")
    )

    _, root = next(context)

    i = 0

    for event, elem in context:

        if event != "end" or elem.tag != "data":
            continue

        t = float(elem.attrib["timestep"])

        require(
            i < n and abs(t - i * period) < 1e-6,
            f"Queue-Zeitreihe fehlerhaft: {t}"
        )

        seen = set()

        for lane in elem.findall("lanes/lane"):

            ident = lane.attrib["id"]

            if ident not in LANES:
                continue

            require(
                ident not in seen,
                f"Doppelte Queue-Lane: {ident}"
            )

            seen.add(ident)

            values[ident][:, i] = [
                float(lane.attrib[k])
                for k in (
                    "queueing_length",
                    "queueing_length_experimental"
                )
            ]

        i += 1
        root.clear()

    require(
        i == n,
        f"Queue-Zeitpunkte: {i} statt {n}"
    )

    for x in values.values():

        require(
            np.all(np.isfinite(x))
            and np.all(x >= 0),
            "Ungueltige Rueckstaulaenge"
        )

    return values, np.arange(n) * period


def read_signals(path, total):

    states = np.empty(
        (len(SIGNALS), total),
        dtype="U1"
    )

    i = 0

    with path.open(
        newline="", encoding="utf-8"
    ) as f:

        for row in csv.DictReader(f):

            require(
                i < total
                and float(row["time_s"]) == i,
                "Signal-Zeitreihe fehlerhaft"
            )

            s = [
                row["SUMO_" + g]
                for g in SIGNALS
            ]

            require(
                all(
                    c in "Gryu" and len(c) == 1
                    for c in s[:2]
                )
                and s[2] in ("G", "r"),
                "Ungueltiges Signalbild"
            )

            require(
                "".join(s) == row["SUMO_state"],
                "Signalspalten inkonsistent"
            )

            states[:, i] = s
            i += 1

    require(
        i == total,
        "Signal-Zeitreihe unvollstaendig"
    )

    return states


def spatial_rows(
    queues, times, lengths, signals,
    start, duration, total, sample_period
):

    queue_rows = []
    signal_rows = []

    onsets = np.zeros_like(
        signals, dtype=bool
    )

    onsets[:, 1:] = (
        (signals[:, 1:] == "G")
        & (signals[:, :-1] != "G")
    )

    intervals = [
        (kind, a, b)
        for kind in ("total", "hour", "day")
        for a, b in periods(start, duration, kind)
    ]

    if total > duration:

        intervals.append(
            ("cooldown", duration, total)
        )

    for kind, a, b in intervals:

        common = period_fields(
            start, kind, a, b
        )

        lo, hi = np.searchsorted(
            times,
            [a - 1e-8, b - 1e-8]
        )

        for lane, group in LANES.items():

            for j, metric in enumerate((
                "queueing_length",
                "queueing_length_experimental"
            )):

                x = queues[lane][j, lo:hi]

                n = len(x)

                stats = (
                    kennwerte(x)
                    if n
                    else dict(
                        count=0,
                        mean=None,
                        median=None,
                        p95=None,
                        max=None,
                        sum=0
                    )
                )

                stats.pop("sum")

                row = {
                    **common,
                    "group": group,
                    "lane": lane,
                    "metric": metric,
                    "unit": "m",
                    "sample_period_s": sample_period,
                    "lane_length_m": lengths[lane],
                    **stats,
                    "max_lane_share_pct": (
                        float(
                            x.max() / lengths[lane] * 100
                        )
                        if n else None
                    ),
                    "positive_sample_pct": (
                        float((x > 0).mean() * 100)
                        if n else None
                    )
                }

                for threshold in (80, 90, 95):

                    row[
                        f"samples_at_least_{threshold}_pct_lane"
                    ] = int((
                        x >= lengths[lane] * threshold / 100
                    ).sum())

                queue_rows.append(row)

        for j, group in enumerate(SIGNALS):

            x = signals[j, a:b]

            green = int((x == "G").sum())

            signal_rows.append({
                **common,
                "group": group,
                "green_s": green,
                "green_pct": green / (b - a) * 100,
                "green_starts": int(
                    onsets[j, a:b].sum()
                ),
                "red_s": int((x == "r").sum()),
                "yellow_s": int((x == "y").sum()),
                "redyellow_s": int((x == "u").sum())
            })

    return queue_rows, signal_rows


def write_csv(path, rows):

    require(
        bool(rows),
        f"Keine Daten: {path.name}"
    )

    temp = path.with_suffix(".csv.tmp")

    with temp.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            delimiter=";"
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                k: (
                    format(v, ".12g").replace(".", ",")
                    if isinstance(v, float)
                    else v
                )
                for k, v in row.items()
            })

    temp.replace(path)


def export_metrics(results_dir):

    folder = Path(results_dir)

    meta = json.loads(
        (folder / "simulation_metadata.json")
        .read_text(encoding="utf-8")
    )

    require(
        meta["status"] == "completed",
        "Simulation nicht erfolgreich abgeschlossen"
    )

    require(
        (meta.get("demand") or {}).get("mode")
        == "explicit",
        "Explizite Nachfrage erforderlich"
    )

    start = datetime.fromisoformat(
        meta["simulation_start"]
    )

    require(
        start.tzinfo is None
        and start.microsecond == 0,
        "Naive Startzeit in ganzen Sekunden erforderlich"
    )

    duration = meta["demand_duration_s"]
    total = meta["duration_s"]

    period = float(meta["queue_period_s"])

    require(
        isinstance(duration, int)
        and isinstance(total, int)
        and 0 < duration <= total
        and period in (0.1, 1, 5, 10),
        "Ungueltige Simulationsparameter"
    )

    result = meta["results"]

    require(
        result["remaining_vehicles"]
        == result["remaining_persons"] == 0,
        "Verkehrsteilnehmer am Ende verblieben"
    )

    require(
        result["sumo_time_s"] == total,
        "SUMO-Zeit stimmt nicht"
    )

    veh_path = hashed_input(
        meta, "daily_vehicle_flows.rou.xml"
    )

    fg_path = hashed_input(
        meta, "daily_pedestrian_flows.rou.xml"
    )

    net_path = hashed_input(
        meta, "sumo.net.xml"
    )

    veh = demand_join(
        read_vehicles(folder),
        veh_path,
        "vehicle",
        duration,
        GROUPS["Kfz"]
    )

    fg = demand_join(
        read_persons(folder),
        fg_path,
        "person",
        duration,
        GROUPS["FG"]
    )

    data = veh + fg

    lengths = {
        e.attrib["id"]: float(e.attrib["length"])
        for e in ET.parse(net_path).getroot().iter("lane")
        if e.get("id") in LANES
    }

    require(
        lengths.keys() == LANES.keys()
        and all(v > 0 for v in lengths.values()),
        "Zufahrtslaengen fehlen"
    )

    queues, times = read_queues(
        folder / "queue.xml",
        total,
        period
    )

    signals = read_signals(
        folder / "signals.csv",
        total
    )

    q, s = spatial_rows(
        queues, times, lengths, signals,
        start, duration, total, period
    )

    tables = {

        "summary.csv": trip_rows(
            data, start, duration, total,
            "total", ("Kfz", "FG")
        ),

        "stream_metrics.csv": trip_rows(
            data, start, duration, total,
            "total",
            ("K1", "K2", "FG_3_4", "FG_4_3")
        ),

        "hourly_metrics.csv": trip_rows(
            data, start, duration, total,
            "hour", GROUPS
        ),

        "daily_metrics.csv": trip_rows(
            data, start, duration, total,
            "day", GROUPS
        ),

        "queue_metrics.csv": q,

        "signal_metrics.csv": s
    }

    out = folder / "evaluation"

    out.mkdir(exist_ok=True)

    for name, rows in tables.items():

        write_csv(out / name, rows)

        print(f"{name}: {len(rows)} Zeilen")

    print(
        f"Nachfrage vollstaendig: "
        f"{len(veh)} Kfz, {len(fg)} FG"
    )

    print(f"CSV-Auswertung: {out}")

    return tables


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    export_metrics(args.results_dir)
