# angepasst mithilfe OpenAI

import json
from pathlib import Path
from datetime import datetime, timezone


class ExperimentManager:

    def __init__(self, plan_path):

        self.path = Path(plan_path)

        self.experiments = json.loads(
            self.path.read_text()
        )

        self.index = {
            e["experiment_id"]: e
            for e in self.experiments
        }

        if len(self.index) != len(self.experiments):
            raise ValueError("Doppelte Experiment-ID")

    def save(self):

        tmp = self.path.with_suffix(".json.tmp")

        tmp.write_text(
            json.dumps(self.experiments, indent=4),
            encoding="utf-8"
        )

        tmp.replace(self.path)

    def pending(self, retry_failed=False):

        allowed = {"planned"}

        if retry_failed:
            allowed.add("failed")

        return [
            e for e in self.experiments
            if e["status"] in allowed
        ]

    def update(self, experiment_id, status, **data):

        e = self.index[experiment_id]

        allowed = {
            "planned": {"running"},
            "running": {"completed", "failed"},
            "failed": {"running"},
            "completed": set()
        }

        if status not in allowed[e["status"]]:
            raise ValueError(
                f"Ungueltiger Statuswechsel: "
                f"{e['status']} -> {status}"
            )

        if status == "running":
            e["attempts"] = e.get("attempts", 0) + 1
            e["error"] = None

        e.update(data)
        e["status"] = status

        e["updated_at_utc"] = datetime.now(
            timezone.utc
        ).isoformat()

        self.save()

    def recover_interrupted(self):

        count = 0

        for e in self.experiments:

            if e["status"] == "running":

                self.update(
                    e["experiment_id"],
                    "failed",
                    error="Unterbrochene Ausfuehrung"
                )

                count += 1

        return count
