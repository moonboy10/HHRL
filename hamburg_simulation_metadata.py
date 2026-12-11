# angepasst mithilfe OpenAI

import hashlib
import json
import platform
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent


def sha256(datei):

    h = hashlib.sha256()

    with Path(datei).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def command_output(befehl):

    try:

        return subprocess.check_output(
            befehl,
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10
        ).strip()

    except (
        OSError,
        subprocess.SubprocessError
    ):

        return None


def utc_now():

    return datetime.now(timezone.utc).isoformat()


class SimulationMetadata:

    def __init__(
        self,
        results_dir,
        controller,
        scenario,
        duration,
        startzeit,
        seed,
        queue_period,
        startprogramm,
        sumo_dir,
        lisa_dir,
        routes_dir=None,
        cooldown=0
    ):

        self.datei = (
            Path(results_dir)
            / "simulation_metadata.json"
        )

        self.start = time.perf_counter()

        if cooldown < 0:
            raise ValueError("Ungueltige Nachlaufdauer")

        sumo_dir = Path(sumo_dir)
        lisa_dir = Path(lisa_dir)

        git_status = command_output([
            "git", "status", "--porcelain"
        ])

        sumo_version = command_output([
            "sumo", "--version"
        ])

        self.daten = {
            "metadata_version": 2,
            "status": "started",
            "controller": controller,
            "scenario": scenario,
            "simulation_start": (
                startzeit.isoformat()
                if startzeit is not None
                else None
            ),
            "duration_s": duration + cooldown,
            "demand_duration_s": duration,
            "cooldown_s": cooldown,
            "sumo_seed": seed,
            "queue_period_s": queue_period,
            "schedule_enabled": (
                startzeit is not None
            ),
            "initial_signal_program": startprogramm,
            "started_at_utc": utc_now(),
            "finished_at_utc": None,
            "runtime_s": None,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "sumo_version": (
                sumo_version.splitlines()[0]
                if sumo_version else None
            ),
            "git_commit": command_output([
                "git", "rev-parse", "HEAD"
            ]),
            "git_dirty": (
                bool(git_status)
                if git_status is not None
                else None
            ),
            "git_status": git_status,
            "input_files": {},
            "demand": None
        }

        dateien = [
            sumo_dir / f"{scenario}.sumocfg",
            sumo_dir / "sumo.net.xml",
            sumo_dir / "detectors.add.xml",
            sumo_dir / "pedestrian_detectors.add.xml",
            lisa_dir / "z1_fg28768.xml",
            ROOT / "run_hamburg_va.py",
            ROOT / "lisa_interface/hamburg_connection.py",
            ROOT / "lisa_interface/hamburg_schedule.py",
            Path(__file__).resolve()
        ]

        if controller == "RL":

            self.daten["schedule_enabled"] = False

            dateien = [
                p for p in dateien
                if p.name not in (
                    "run_hamburg_va.py",
                    "hamburg_connection.py",
                    "hamburg_schedule.py"
                )
            ]

            dateien.extend([
                ROOT / "envs/env_hamburg.py",
                ROOT / "hamburg_safety_controller.py",
                ROOT / "evaluate_hamburg_rl.py"
            ])

        if routes_dir is not None:

            routes_dir = Path(routes_dir)

            dateien.extend([
                routes_dir / "daily_vehicle_flows.rou.xml",
                routes_dir / "daily_pedestrian_flows.rou.xml"
            ])

            demand_metadata = (
                routes_dir / "demand_metadata.json"
            )

            if demand_metadata.is_file():

                with demand_metadata.open(
                    encoding="utf-8"
                ) as f:

                    self.daten["demand"] = json.load(f)

                dateien.append(demand_metadata)

                nachfrage = self.daten["demand"]

                if nachfrage["duration_s"] != duration:
                    raise ValueError(
                        "Nachfragedauer stimmt nicht ueberein"
                    )

                if (
                    nachfrage["start_datetime"]
                    != self.daten["simulation_start"]
                ):

                    raise ValueError(
                        "Nachfragezeitraum stimmt nicht ueberein"
                    )

        else:

            dateien.extend([
                sumo_dir / f"{scenario}_stoch.rou.xml",
                sumo_dir / "pedestrian_flows.rou.xml"
            ])

        if cooldown > 0:

            nachfrage = self.daten["demand"]

            if (
                nachfrage is None
                or nachfrage.get("mode") != "explicit"
            ):
                raise ValueError(
                    "Nachlauf erfordert explizite Verkehrsnachfrage"
                )

        for pfad in dateien:

            pfad = pfad.resolve()

            if not pfad.is_file():
                raise FileNotFoundError(pfad)

            try:

                name = str(pfad.relative_to(ROOT))

            except ValueError:

                name = str(pfad)

            self.daten["input_files"][name] = {
                "sha256": sha256(pfad),
                "size_bytes": pfad.stat().st_size
            }

        self.write()

    def write(self):

        tmp = self.datei.with_suffix(".json.tmp")

        with tmp.open("w", encoding="utf-8") as f:

            json.dump(
                self.daten,
                f,
                indent=4,
                ensure_ascii=False
            )

        tmp.replace(self.datei)

    def finish(
        self,
        success,
        results=None,
        error=None
    ):

        self.daten["status"] = (
            "completed" if success else "failed"
        )

        self.daten["finished_at_utc"] = utc_now()

        self.daten["runtime_s"] = round(
            time.perf_counter() - self.start,
            3
        )

        self.daten["results"] = results
        self.daten["error"] = error

        self.write()
