# angepasst mithilfe OpenAI

import argparse
import platform
import subprocess
from datetime import datetime
from importlib.metadata import version

from hamburg_training_logger import TrainingLogger
from hamburg_simulation_metadata import sha256
import json
from pathlib import Path

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from envs.env_hamburg import HamburgEnv


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--routes-dir",
        type=Path,
        nargs="+",
        required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/hamburg/ppo_baseline.json")
    )
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=10)

    parser.add_argument(
        "--observation-mode",
        choices=["detector", "full"],
        required=True
    )

    args = parser.parse_args()

    if args.train and (
        args.iterations is None or args.iterations <= 0
    ):
        parser.error("Positive Iterationszahl erforderlich")

    if args.checkpoint_every <= 0:
        parser.error("Checkpoint-Intervall muss positiv sein")

    hyperparameters = json.loads(
        args.config.read_text()
    )

    routes_pool = [
        p.resolve() for p in args.routes_dir
    ]

    demands = []

    for routes in routes_pool:

        demand = json.loads(
            (routes / "demand_metadata.json").read_text()
        )

        if demand.get("mode") != "explicit":
            raise ValueError("Explizite Nachfrage erforderlich")

        for name in [
            "daily_vehicle_flows.rou.xml",
            "daily_pedestrian_flows.rou.xml"
        ]:
            if not (routes / name).is_file():
                raise FileNotFoundError(routes / name)

        demands.append(demand)

    durations = {
        int(d["duration_s"]) for d in demands
    }

    if len(durations) != 1:
        raise ValueError("Episodendauern muessen identisch sein")

    duration = durations.pop()
    demand = demands[0]
    routes = routes_pool[0]

    print("Anzahl Verkehrsnachfragen:", len(routes_pool))

    config = (
        PPOConfig()
        .environment(
            env=HamburgEnv,
            env_config={
                "scenario": "daily",
                "duration": duration,
                "routes_dir": str(routes),
                "routes_pool": [str(p) for p in routes_pool],
                "observation_mode": args.observation_mode,
                "fg_weight": 1.0
            }
        )
        .framework("torch")
        .resources(num_gpus=0)
        .rollouts(
            num_rollout_workers=0,
            num_envs_per_worker=1,
            rollout_fragment_length=256
        )
        .training(**hyperparameters)
        .debugging(seed=args.seed)
    )

    config.validate()

    print("Konfigurationsdatei:", args.config)
    print(json.dumps(hyperparameters, indent=4))

    print("PPO-Konfiguration erfolgreich geprueft.")
    print("Ray-Version:", ray.__version__)
    print("Beobachtungsmodus:", args.observation_mode)
    print("Zustandsdimension:",
          14 if args.observation_mode == "detector" else 16)
    print("Episodendauer:", duration, "s")
    print("Agentenschritte je Episode:", duration // 5)
    if not args.train:
        print("PPO-Trainingsschritte: 0")
        return

    if demand.get("mode") != "explicit":
        raise ValueError("Explizite Nachfrage erforderlich")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    out = (
        Path("training_results")
        / f"PPO_{args.observation_mode}_{stamp}_seed{args.seed}"
    ).resolve()

    inputs = [
        Path("train_hamburg_ppo.py"),
        Path("hamburg_training_logger.py"),
        Path("hamburg_simulation_metadata.py"),
        Path("hamburg_safety_controller.py"),
        Path("envs/env_hamburg.py"),
        Path("envs/sumo_files_hamburg_28768/sumo.net.xml"),
        Path("envs/sumo_files_hamburg_28768/daily.sumocfg"),
        Path("envs/sumo_files_hamburg_28768/detectors.add.xml"),
        Path("envs/sumo_files_hamburg_28768/pedestrian_detectors.add.xml"),
        args.config,
        routes / "demand_metadata.json",
        routes / "daily_vehicle_flows.rou.xml",
        routes / "daily_pedestrian_flows.rou.xml"
    ]

    for routes in routes_pool[1:]:
        inputs.extend([
            routes / "demand_metadata.json",
            routes / "daily_vehicle_flows.rou.xml",
            routes / "daily_pedestrian_flows.rou.xml"
        ])

    metadata = {
        "algorithm": "PPO",
        "observation_mode": args.observation_mode,
        "seed": args.seed,
        "requested_iterations": args.iterations,
        "demand": demand,
        "training_demands": demands,
        "routes_pool": [str(p) for p in routes_pool],
        "episode_duration_s": duration,
        "decision_interval_s": 5,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ["ray", "torch", "gymnasium", "numpy"]
        },
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).strip(),
        "sumo_version": subprocess.check_output(
            ["sumo", "--version"], text=True
        ).splitlines()[0],
        "input_files": {
            str(p.resolve()): sha256(p) for p in inputs
        }
    }

    config.env_config["episode_log"] = str(
        out / "training_episodes.csv"
    )

    logger = TrainingLogger(
        out,
        metadata,
        config.to_dict()
    )

    logger.write_json(
        "hyperparameters.json",
        hyperparameters
    )

    checkpoints = out / "checkpoints"
    checkpoints.mkdir()

    agent = None
    success = False
    error = None

    try:

        ray.init(
            num_cpus=2,
            include_dashboard=False,
            log_to_driver=False
        )

        agent = config.build()

        for i in range(1, args.iterations + 1):

            result = agent.train()
            logger.log_iteration(result)

            print(
                f"Iteration {i}/{args.iterations}",
                "| Schritte:", result["timesteps_total"],
                "| Episoden:", result["episodes_total"],
                "| Reward:", result.get("episode_reward_mean"),
                flush=True
            )

            if i % args.checkpoint_every == 0:

                saved = agent.save(
                    str(checkpoints / f"iter_{i:05d}")
                )

                logger.metadata["last_checkpoint"] = str(
                    saved.checkpoint.path
                )

                logger.write_json(
                    "training_metadata.json",
                    logger.metadata
                )

        saved = agent.save(str(out / "final_model"))

        logger.metadata["final_checkpoint"] = str(
            saved.checkpoint.path
        )

        success = True

    except BaseException as exc:

        error = f"{type(exc).__name__}: {exc}"
        raise

    finally:

        try:
            if agent is not None:
                agent.stop()

        except BaseException as exc:
            success = False
            error = f"Cleanup: {exc}"
            raise

        finally:
            ray.shutdown()
            logger.finish(success, error)

    print("Trainingsordner:", out)


if __name__ == "__main__":
    main()
