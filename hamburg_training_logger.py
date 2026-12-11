# angepasst mithilfe OpenAI

import csv
import json
import time

from pathlib import Path
from datetime import datetime, timezone


class TrainingLogger:

    FIELDS = [
        "iteration",
        "agent_steps_total",
        "episodes_total",
        "episode_reward_mean",
        "episode_reward_min",
        "episode_reward_max",
        "episode_length_mean",
        "simulated_hours_estimate",
        "runtime_s"
    ]

    def __init__(self, results_dir, metadata, config):

        self.out = Path(results_dir)
        self.out.mkdir(parents=True, exist_ok=False)

        self.metadata = dict(metadata)
        self.start = time.perf_counter()

        self.metadata.update({
            "status": "started",
            "started_at_utc": self.utc_now(),
            "completed_iterations": 0,
            "agent_steps": 0,
            "episodes": 0
        })

        self.write_json("training_config.json", config)
        self.write_json("training_metadata.json", self.metadata)

        with (self.out / "training_progress.csv").open(
            "x", newline="", encoding="utf-8"
        ) as f:

            csv.DictWriter(
                f, fieldnames=self.FIELDS
            ).writeheader()

    @staticmethod
    def utc_now():
        return datetime.now(timezone.utc).isoformat()

    def write_json(self, filename, data):

        path = self.out / filename
        tmp = path.with_suffix(".json.tmp")

        tmp.write_text(
            json.dumps(data, indent=4, default=str),
            encoding="utf-8"
        )

        tmp.replace(path)

    def log_iteration(self, result):

        steps = result["timesteps_total"]

        row = {
            "iteration": result["training_iteration"],
            "agent_steps_total": steps,
            "episodes_total": result["episodes_total"],
            "episode_reward_mean": result.get("episode_reward_mean"),
            "episode_reward_min": result.get("episode_reward_min"),
            "episode_reward_max": result.get("episode_reward_max"),
            "episode_length_mean": result.get("episode_len_mean"),
            "simulated_hours_estimate": steps * 5 / 3600,
            "runtime_s": round(time.perf_counter() - self.start, 3)
        }

        with (self.out / "training_progress.csv").open(
            "a", newline="", encoding="utf-8"
        ) as f:

            csv.DictWriter(
                f, fieldnames=self.FIELDS
            ).writerow(row)

        self.metadata.update({
            "completed_iterations": row["iteration"],
            "agent_steps": steps,
            "episodes": row["episodes_total"],
            "runtime_s": row["runtime_s"]
        })

        self.write_json("training_metadata.json", self.metadata)

    def finish(self, success, error=None):

        self.metadata.update({
            "status": "completed" if success else "failed",
            "finished_at_utc": self.utc_now(),
            "runtime_s": round(time.perf_counter() - self.start, 3),
            "error": error
        })

        self.write_json("training_metadata.json", self.metadata)
