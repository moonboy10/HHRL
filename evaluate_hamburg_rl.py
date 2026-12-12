# angepasst mithilfe OpenAI

import argparse
import json
import tempfile
import subprocess
import sys
import hashlib

from datetime import datetime
from pathlib import Path

import numpy as np
import traci

from envs.env_hamburg import HamburgEnv
from hamburg_simulation_metadata import SimulationMetadata
from hamburg_metrics_export import export_metrics


ROOT = Path(__file__).resolve().parent
SUMO_DIR = ROOT / "envs/sumo_files_hamburg_28768"
LISA_DIR = ROOT / "virtual_controller/Hamburg_Test_SUMO"


def load_policy(checkpoint):

    from ray.rllib.policy.policy import Policy

    policy_path = (
        Path(checkpoint).resolve()
        / "policies"
        / "default_policy"
    )

    if not policy_path.is_dir():
        raise FileNotFoundError(policy_path)

    return Policy.from_checkpoint(str(policy_path))


def evaluate(routes_dir, seed, cooldown,
             checkpoint=None, observation_mode="full"):

    policy = (
        load_policy(checkpoint)
        if checkpoint is not None
        else None
    )

    routes_dir = Path(routes_dir).resolve()

    demand = json.loads(
        (routes_dir / "demand_metadata.json").read_text()
    )

    if demand.get("mode") != "explicit":
        raise ValueError("Explizite Nachfrage erforderlich")

    duration = int(demand["duration_s"])

    start = datetime.fromisoformat(
        demand["start_datetime"]
    )

    total = duration + cooldown

    results_root = SUMO_DIR / "results"
    results_root.mkdir(exist_ok=True)

    out = Path(tempfile.mkdtemp(
        prefix=(
            f"rl_random_{observation_mode}_"
            if policy is None
            else f"rl_ppo_{observation_mode}_"
        ),
        dir=results_root
    ))

    print("Ergebnisordner:", out, flush=True)

    metadata = SimulationMetadata(
        results_dir=out,
        controller="RL",
        scenario="daily",
        duration=duration,
        startzeit=start,
        seed=seed,
        queue_period=1.0,
        startprogramm=None,
        sumo_dir=SUMO_DIR,
        lisa_dir=LISA_DIR,
        routes_dir=routes_dir,
        cooldown=cooldown
    )

    config = {
        "scenario": "daily",
        "duration": total,
        "routes_dir": str(routes_dir),
        "results_dir": str(out),
        "sumo_seed": seed,
        "observation_mode": observation_mode,
        "fg_weight": 1.0
    }

    metadata.daten["policy"] = (
        "random" if policy is None else "PPO"
    )

    metadata.daten["checkpoint"] = (
        str(Path(checkpoint).resolve())
        if checkpoint is not None else None
    )

    metadata.daten["checkpoint_hashes"] = (
        {
            str(f.relative_to(Path(checkpoint).resolve())):
                hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(checkpoint).resolve().rglob("*")
            if f.is_file()
        }
        if checkpoint is not None else None
    )

    metadata.daten["observation_mode"] = observation_mode
    metadata.daten["exploration"] = policy is None
    metadata.daten["policy_seed"] = seed
    metadata.daten["evaluation_training_steps"] = 0
    metadata.daten["environment_config"] = config
    metadata.write()

    env = HamburgEnv(config)

    if policy is not None:

        if policy.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                "Checkpoint passt nicht zum Beobachtungsmodus"
            )

    results = None
    error = None

    try:

        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)

        total_reward = 0.0
        reward_components = {
            "kfz_wait": 0.0,
            "fg_wait": 0.0,
            "insertion_wait": 0.0
        }
        steps = 0

        while True:

            if policy is None:
                action = env.action_space.sample()
            else:
                action, _, _ = policy.compute_single_action(
                    obs,
                    explore=False
                )
                action = int(action)

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if not env.observation_space.contains(obs):
                raise RuntimeError("Ungueltige Observation")

            if not np.isfinite(reward):
                raise RuntimeError("Ungueltiger Reward")

            total_reward += reward

            for key in reward_components:
                reward_components[key] += info[key]
            steps += 1

            if info["time_s"] % 3600 == 0:
                print(
                    f"Fortschritt: {info['time_s'] / total:.1%}",
                    flush=True
                )

            if terminated or truncated:
                break

        results = {
            "sumo_time_s": traci.simulation.getTime(),
            "remaining_vehicles": traci.vehicle.getIDCount(),
            "remaining_persons": traci.person.getIDCount(),
            "agent_steps": steps,
            "total_reward": total_reward,
            **reward_components,
            "served_requests": info["served_requests"],
            "max_request_wait": info["max_request_wait"],
            "forced_switches": info["forced_switches"]
        }

        if results["sumo_time_s"] != total:
            raise RuntimeError("Simulationszeit inkonsistent")

        if results["max_request_wait"] > 80:
            raise RuntimeError("FG-Wartezeit ueberschritten")

        if env.controller.request_since is not None:
            raise RuntimeError("Offene FG-Anforderung am Ende")

        if (
            results["remaining_vehicles"] > 0
            or results["remaining_persons"] > 0
        ):
            raise RuntimeError("Nachfrage nicht vollstaendig abgewickelt")

    except BaseException as exc:

        error = f"{type(exc).__name__}: {exc}"
        raise

    finally:

        try:
            env.close()

        except BaseException as exc:
            error = f"Cleanup: {type(exc).__name__}: {exc}"
            raise

        finally:

            metadata.finish(
                success=error is None and results is not None,
                results=results,
                error=error
            )

    print("\n--- Simulationsergebnisse ---")

    for k, v in results.items():
        print(f"{k}: {v}")

    print("\n--- Sicherheitsvalidierung ---")

    subprocess.run([
        sys.executable,
        str(ROOT / "validate_hamburg_safety.py"),
        "--results-dir", str(out),
        "--expected-duration", str(total)
    ], check=True)

    print("\n--- CSV-Auswertung ---")

    export_metrics(out)

    print("\nAlle Evaluationsschritte abgeschlossen.")
    print("Ergebnisordner:", out)
    print("PPO-Trainingsschritte: 0")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--routes-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--cooldown",
        type=int,
        default=300
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--observation-mode",
        choices=["detector", "full"],
        required=True
    )

    args = parser.parse_args()

    if args.seed < 0 or args.cooldown < 0:
        parser.error("Seed und Nachlauf muessen >= 0 sein")

    evaluate(
        args.routes_dir,
        args.seed,
        args.cooldown,
        args.checkpoint,
        args.observation_mode
    )
