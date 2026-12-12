# angepasst mithilfe OpenAI

import argparse
import csv
import json
import math
import contextlib
import io

from pathlib import Path
from datetime import datetime

from generate_hamburg_explicit_demand import (
    generate_explicit_demand
)

from generate_hamburg_demand import (
    read_demand,
    WOCHENTAGE,
    VERKEHRSSTROEME,
    get_intervals
)

from hamburg_simulation_metadata import sha256


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--duration", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--load-factors", nargs="+", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    start = datetime.fromisoformat(
        f"{args.start_date}T{args.start_time}"
    )

    if args.duration <= 0:
        parser.error("Dauer muss positiv sein")

    if start.tzinfo is not None or start.microsecond:
        parser.error("Lokale Startzeit in ganzen Sekunden erforderlich")

    if any(s < 0 for s in args.seeds):
        parser.error("Ungueltige Seeds")

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Doppelte Seeds")

    if any(
        not math.isfinite(f) or f <= 0
        for f in args.load_factors
    ):
        parser.error("Ungueltige Belastungsfaktoren")

    if len(set(args.load_factors)) != len(args.load_factors):
        parser.error("Doppelte Belastungsfaktoren")

    demand = read_demand(args.csv)

    for _, _, timestamp in get_intervals(start, args.duration):

        key = (timestamp.weekday(), timestamp.hour)

        for stream in VERKEHRSSTROEME:

            if demand.get(key, {}).get(stream) is None:
                raise ValueError(
                    f"Fehlende Verkehrsdaten: {timestamp}, {stream}"
                )

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)

    manifest = []

    for factor in args.load_factors:

        folder = out / f"load_{factor}"
        folder.mkdir()

        scaled_csv = folder / "scaled_demand.csv"

        with scaled_csv.open(
            "x", newline="", encoding="utf-8"
        ) as f:

            writer = csv.writer(f, delimiter=";")
            writer.writerow([
                "weekday", "hour", *VERKEHRSSTROEME
            ])

            for (day, hour), values in sorted(demand.items()):

                writer.writerow([
                    WOCHENTAGE[day],
                    hour,
                    *[
                        values[s] * factor
                        if values[s] is not None else ""
                        for s in VERKEHRSSTROEME
                    ]
                ])

        for seed in args.seeds:

            target = folder / f"seed_{seed}"

            with contextlib.redirect_stdout(io.StringIO()):

                generate_explicit_demand(
                    scaled_csv,
                    start,
                    args.duration,
                    target,
                    seed
                )

            metadata_path = target / "demand_metadata.json"

            metadata = json.loads(
                metadata_path.read_text()
            )

            metadata.update({
                "load_factor": factor,
                "source_csv_sha256": sha256(args.csv),
                "scaled_csv_sha256": sha256(scaled_csv)
            })

            metadata_path.write_text(
                json.dumps(metadata, indent=4),
                encoding="utf-8"
            )

            manifest.append({
                "load_factor": factor,
                "demand_seed": seed,
                "routes_dir": str(target.relative_to(out)),
                "expected_counts": metadata["expected_counts"],
                "generated_counts": metadata["generated_counts"]
            })

            print(f"Erstellt: Belastung {factor}, Seed {seed}")

    (out / "demand_manifest.json").write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("Erzeugte Verkehrsnachfragen:", len(manifest))
    print("Ausgefuehrte Simulationen: 0")
    print("PPO-Trainingsschritte: 0")


if __name__ == "__main__":
    main()
