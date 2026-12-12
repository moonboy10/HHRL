# angepasst mithilfe OpenAI

import argparse
import json
import sys
import shlex
import subprocess

from pathlib import Path
from datetime import datetime

from hamburg_experiment_manager import ExperimentManager

ROOT = Path(__file__).resolve().parent


def build_command(experiment, demand_root, model_root, cooldown):

    factor = experiment["load_factor"]
    demand_seed = experiment["demand_seed"]
    sumo_seed = experiment["sumo_seed"]

    routes = (
        demand_root
        / f"load_{factor}"
        / f"seed_{demand_seed}"
    ).resolve()

    metadata = json.loads(
        (routes / "demand_metadata.json").read_text()
    )

    assert metadata["mode"] == "explicit"
    assert metadata["demand_seed"] == demand_seed
    assert metadata["load_factor"] == factor

    for name in [
        "daily_vehicle_flows.rou.xml",
        "daily_pedestrian_flows.rou.xml"
    ]:
        if not (routes / name).is_file():
            raise FileNotFoundError(routes / name)

    start = datetime.fromisoformat(
        metadata["start_datetime"]
    )

    common = [
        "--routes-dir", str(routes),
        "--seed", str(sumo_seed),
        "--cooldown", str(cooldown)
    ]

    if experiment["controller"] == "VA":

        return [
            sys.executable,
            str(ROOT / "run_hamburg_va.py"),
            "--scenario", "daily",
            "--duration", str(metadata["duration_s"]),
            "--start-date", start.date().isoformat(),
            "--start-time", start.time().isoformat(),
            *common
        ]

    if experiment["controller"] != "PPO":
        raise ValueError("Unbekannte Steuerung")

    mode = experiment["observation_mode"]
    ppo_seed = experiment["ppo_seed"]

    if mode not in ("detector", "full"):
        raise ValueError("Ungueltiger Beobachtungsmodus")

    checkpoint = (
        model_root
        / mode
        / f"seed_{ppo_seed}"
        / "final_model"
    ).resolve()

    return [
        sys.executable,
        str(ROOT / "evaluate_hamburg_rl.py"),
        "--observation-mode", mode,
        "--checkpoint", str(checkpoint),
        *common
    ]



def execute_experiment(manager, experiment, command, cooldown):

    ident = experiment["experiment_id"]
    attempt = experiment.get("attempts", 0) + 1

    log_dir = manager.path.parent / "logs"
    log_dir.mkdir(exist_ok=True)

    log_path = log_dir / f"{ident}_attempt_{attempt}.log"

    manager.update(
        ident, "running",
        command=command,
        log_path=str(log_path.resolve()),
        results_dir=None
    )

    print(f"Starte {ident}", flush=True)

    try:

        with log_path.open("x", encoding="utf-8") as log:

            subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True
            )

        folders = {
            line.split("Ergebnisordner:", 1)[1].strip()
            for line in log_path.read_text().splitlines()
            if line.startswith("Ergebnisordner:")
        }

        if len(folders) != 1:
            raise RuntimeError("Ergebnisordner nicht eindeutig")

        result = Path(folders.pop()).resolve()

        routes = Path(
            command[command.index("--routes-dir") + 1]
        )

        demand = json.loads(
            (routes / "demand_metadata.json").read_text()
        )

        total = demand["duration_s"] + cooldown

        if experiment["controller"] == "VA":

            with log_path.open("a", encoding="utf-8") as log:

                for script, extra in [
                    ("validate_hamburg_safety.py",
                     ["--expected-duration", str(total)]),
                    ("hamburg_metrics_export.py", [])
                ]:

                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / script),
                            "--results-dir", str(result),
                            *extra
                        ],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True
                    )

        for name in [
            "summary.csv",
            "stream_metrics.csv",
            "hourly_metrics.csv",
            "daily_metrics.csv",
            "queue_metrics.csv",
            "signal_metrics.csv"
        ]:

            if not (result / "evaluation" / name).is_file():
                raise FileNotFoundError(name)

        manager.update(
            ident, "completed",
            results_dir=str(result)
        )

        print(f"{ident}: erfolgreich abgeschlossen")

    except BaseException as exc:

        manager.update(
            ident, "failed",
            error=f"{type(exc).__name__}: {exc}"
        )

        raise


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--demand-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--cooldown", type=int, default=300)

    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--va-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-failed", action="store_true")

    args = parser.parse_args()

    if args.cooldown < 0:
        parser.error("Nachlauf darf nicht negativ sein")

    manager = ExperimentManager(args.plan)

    missing_models = set()
    commands = []

    if args.execute:
        manager.recover_interrupted()

    selected = manager.pending(args.retry_failed)

    if args.va_only:
        selected = [
            e for e in selected
            if e["controller"] == "VA"
        ]

    if args.limit is not None:
        if args.limit <= 0:
            parser.error("Limit muss positiv sein")
        selected = selected[:args.limit]

    for e in selected:

        command = build_command(
            e,
            args.demand_root,
            args.model_root,
            args.cooldown
        )

        commands.append(command)

        if "--checkpoint" in command:

            checkpoint = Path(
                command[command.index("--checkpoint") + 1]
            )

            if not (
                checkpoint / "policies/default_policy"
            ).is_dir():

                missing_models.add(str(checkpoint))

    for command in commands[:3]:
        print(shlex.join(command))

    print("\nErzeugte Simulationsbefehle:", len(commands))
    print("Fehlende PPO-Modelle:", len(missing_models))
    if args.execute:

        if missing_models:
            parser.error("Erforderliche PPO-Modelle fehlen")

        for e, command in zip(selected, commands):

            execute_experiment(
                manager, e, command, args.cooldown
            )

        print("Ausgefuehrte Simulationen:", len(commands))

    else:
        print("Ausgefuehrte Simulationen: 0")
    print("PPO-Trainingsschritte: 0")


if __name__ == "__main__":
    main()
