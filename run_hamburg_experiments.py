# angepasst mithilfe OpenAI

import argparse
import json
import csv
from pathlib import Path


def create_plan(demand_seeds, ppo_seeds, load_factors):

    experiments = []

    for load in load_factors:

        for demand_seed in demand_seeds:

            common = {
                "load_factor": load,
                "demand_seed": demand_seed,
                "sumo_seed": 42
            }

            experiments.append({
                **common,
                "controller": "VA",
                "observation_mode": "",
                "ppo_seed": ""
            })

            for mode in ["detector", "full"]:

                for ppo_seed in ppo_seeds:

                    experiments.append({
                        **common,
                        "controller": "PPO",
                        "observation_mode": mode,
                        "ppo_seed": ppo_seed
                    })

    for i, experiment in enumerate(experiments, 1):

        experiment["experiment_id"] = f"EXP_{i:05d}"
        experiment["status"] = "planned"

    return experiments


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demand-seeds",
        nargs="+",
        type=int,
        required=True
    )

    parser.add_argument(
        "--ppo-seeds",
        nargs="+",
        type=int,
        required=True
    )

    parser.add_argument(
        "--load-factors",
        nargs="+",
        type=float,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    experiments = create_plan(
        args.demand_seeds,
        args.ppo_seeds,
        args.load_factors
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)

    with (out / "experiment_plan.json").open("x") as f:

        json.dump(experiments, f, indent=4)

    with (out / "experiment_plan.csv").open(
        "x", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(experiments[0])
        )

        writer.writeheader()
        writer.writerows(experiments)

    print("Geplante Experimente:", len(experiments))

    print("VA:", sum(
        e["controller"] == "VA" for e in experiments
    ))

    for mode in ["detector", "full"]:

        print(mode, ":", sum(
            e["observation_mode"] == mode
            for e in experiments
        ))

    print("Versuchsplan:", out)
    print("Ausgefuehrte Simulationen: 0")
    print("PPO-Trainingsschritte: 0")


if __name__ == "__main__":
    main()
