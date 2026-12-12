# angepasst mithilfe OpenAI

from pathlib import Path
import csv
import json

import gymnasium as gym
from gymnasium.spaces import Box, Discrete
import numpy as np
import traci

from hamburg_safety_controller import HamburgSafetyController


ROOT = Path(__file__).resolve().parents[1]
SUMO_DIR = ROOT / "envs/sumo_files_hamburg_28768"


class HamburgEnv(gym.Env):

    TLS = "cluster0_1"

    DETECTORS = ("D1.1", "D2.2")

    LANES = ("3_1", "1_1")

    WALKING_AREAS = (
        ":cluster0_1_w0",
        ":cluster0_1_w1"
    )

    CROSSING = ":cluster0_1_c0"

    MODES = tuple(
        HamburgSafetyController.SIGNALS
    )

    def __init__(self, config=None):

        super().__init__()

        config = config or {}

        self.duration = int(
            config.get("duration", 3600)
        )

        self.scenario = config.get(
            "scenario", "tag"
        )

        self.routes_dir = config.get(
            "routes_dir"
        )

        self.routes_pool = config.get("routes_pool", [])

        self.active_routes_dir = self.routes_dir

        self.fg_weight = float(
            config.get("fg_weight", 1.0)
        )

        self.episode_log = config.get("episode_log")
        self.results_dir = config.get("results_dir")
        self.fixed_sumo_seed = config.get("sumo_seed")
        self.signal_file = None
        self.signal_writer = None

        self.observation_mode = config.get(
            "observation_mode", "full"
        )

        if self.observation_mode not in ("detector", "full"):
            raise ValueError("Ungueltiger Beobachtungsmodus")

        self.detector_history = []

        self.interval = 5
        self.step_length = 0.1

        if self.duration <= 0:
            raise ValueError("Ungueltige Dauer")

        if self.fg_weight < 0:
            raise ValueError("Ungueltige FG-Gewichtung")

        self.action_space = Discrete(2)

        self.observation_space = Box(
            low=0.0,
            high=1.0,
            shape=(
                14 if self.observation_mode == "detector"
                else 16,
            ),
            dtype=np.float32
        )

        self.controller = HamburgSafetyController()

        self.connected = False
        self.time = 0

    def _pedestrians(self):

        result = []

        for edge in self.WALKING_AREAS:

            ids = [
                p for p in traci.edge.getLastStepPersonIDs(edge)
                if traci.person.getNextEdge(p)
                == self.CROSSING
            ]

            result.append(ids)

        return result

    def _observation(self):

        if self.observation_mode == "detector":

            if self.detector_history:

                history = np.asarray(
                    self.detector_history,
                    dtype=np.float32
                )

                traffic = [
                    *np.mean(history > 0, axis=0),
                    *(np.max(history, axis=0) / 5)
                ]

            else:
                traffic = [0.0] * 4

        else:

            vehicles = [
                traci.lane.getLastStepVehicleNumber(lane)
                for lane in self.LANES
            ]

            queues = [
                traci.lane.getLastStepHaltingNumber(lane)
                for lane in self.LANES
            ]

            pedestrians = [
                len(ids)
                for ids in self._pedestrians()
            ]

            traffic = [
                *[n / 20 for n in vehicles],
                *[n / 20 for n in queues],
                *[n / 20 for n in pedestrians]
            ]

        mode = [
            float(m == self.controller.mode)
            for m in self.MODES
        ]

        obs = [
            *traffic,
            *mode,
            self.controller.elapsed / 80,
            float(
                self.controller.request_since is not None
            ),
            self.controller.request_wait / 80
        ]

        return np.clip(
            np.asarray(obs, dtype=np.float32),
            0, 1
        )

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.close()

        self.controller.reset()
        self.pending_pedestrian_demand = False
        self.detector_history = []
        self.time = 0

        sumo_seed = int(
            self.np_random.integers(0, 2**31 - 1)
        )

        cmd = [
            "sumo",
            "-c", str(
                SUMO_DIR / f"{self.scenario}.sumocfg"
            ),
            "--end", str(self.duration),
            "--step-length", str(self.step_length),
            "--seed", str(sumo_seed),
            "--no-step-log", "true",
            "--duration-log.statistics", "false",
            "-a", ",".join([
                str(SUMO_DIR / "detectors.add.xml"),
                str(SUMO_DIR / "pedestrian_detectors.add.xml")
            ])
        ]

        self.active_routes_dir = self.routes_dir

        if self.routes_pool:

            index = int(
                self.np_random.integers(len(self.routes_pool))
            )

            self.active_routes_dir = self.routes_pool[index]

        if self.active_routes_dir is not None:

            path = Path(self.active_routes_dir).resolve()

            cmd.extend([
                "--route-files",
                ",".join([
                    str(path / "daily_vehicle_flows.rou.xml"),
                    str(path / "daily_pedestrian_flows.rou.xml")
                ])
            ])

        if self.fixed_sumo_seed is not None:

            sumo_seed = int(self.fixed_sumo_seed)
            cmd[cmd.index("--seed") + 1] = str(sumo_seed)

        if self.results_dir is not None:

            out = Path(self.results_dir).resolve()
            out.mkdir(parents=True, exist_ok=True)

            if (out / "signals.csv").exists():
                raise FileExistsError(out / "signals.csv")

            cmd.extend([
                "--tripinfo-output", str(out / "tripinfo.xml"),
                "--tripinfo-output.write-unfinished", "true",
                "--personinfo-output", str(out / "personinfo.xml"),
                "--statistic-output", str(out / "statistics.xml"),
                "--queue-output", str(out / "queue.xml"),
                "--queue-output.period", "1.0"
            ])

        self.episode_sumo_seed = sumo_seed
        self.episode_demand_seed = None
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.episode_totals = {
            "kfz_wait": 0.0,
            "fg_wait": 0.0,
            "insertion_wait": 0.0
        }

        if self.episode_log and self.active_routes_dir:
            metadata = json.loads(
                (Path(self.active_routes_dir)
                 / "demand_metadata.json").read_text()
            )
            self.episode_demand_seed = metadata["demand_seed"]

        traci.start(cmd)
        self.connected = True

        if self.results_dir is not None:

            self.signal_file = (
                Path(self.results_dir) / "signals.csv"
            ).open("x", newline="", encoding="utf-8")

            self.signal_writer = csv.writer(self.signal_file)

            self.signal_writer.writerow([
                "time_s",
                "SUMO_state",
                "SUMO_K1",
                "SUMO_K2",
                "SUMO_F3",
                "action",
                "mode",
                "request_wait"
            ])

        traci.trafficlight.setRedYellowGreenState(
            self.TLS, self.controller.state
        )

        return self._observation(), {
            "sumo_seed": sumo_seed,
            "routes_dir": self.active_routes_dir
        }

    def step(self, action):

        if not self.connected:
            raise RuntimeError("reset() erforderlich")

        if not self.action_space.contains(action):
            raise ValueError("Ungueltige Aktion")

        kfz_wait = 0.0
        fg_wait = 0.0
        insertion_wait = 0.0
        self.detector_history = []

        for _ in range(self.interval):

            if self.time >= self.duration:
                break

            demand = (
                self.pending_pedestrian_demand
                or any(self._pedestrians())
            )

            self.pending_pedestrian_demand = False

            state = self.controller.step(
                int(action), demand
            )

            traci.trafficlight.setRedYellowGreenState(
                self.TLS, state
            )

            if self.signal_writer is not None:

                self.signal_writer.writerow([
                    self.time,
                    state,
                    *state,
                    int(action),
                    self.controller.mode,
                    self.controller.request_wait
                ])

            for _ in range(10):

                traci.simulationStep()

                if state[2] == "r" and any(self._pedestrians()):
                    self.pending_pedestrian_demand = True

                if self.observation_mode == "detector":

                    self.detector_history.append([
                        traci.lanearea.getLastStepVehicleNumber(d)
                        for d in self.DETECTORS
                    ])

                insertion_wait += self.step_length * len(
                    traci.simulation.getPendingVehicles()
                )

                kfz_wait += self.step_length * sum(
                    traci.lane.getLastStepHaltingNumber(lane)
                    for lane in self.LANES
                )

                fg_wait += self.step_length * sum(
                    traci.person.getSpeed(p) < 0.1
                    for ids in self._pedestrians()
                    for p in ids
                )

            self.time += 1

            if abs(
                traci.simulation.getTime() - self.time
            ) > 1e-6:

                raise RuntimeError(
                    "SUMO-Zeit inkonsistent"
                )

        reward = -(
            kfz_wait
            + self.fg_weight * fg_wait
            + insertion_wait
        ) / self.interval

        terminated = False
        truncated = self.time >= self.duration

        info = {
            "time_s": self.time,
            "signal_state": self.controller.state,
            "kfz_wait": kfz_wait,
            "fg_wait": fg_wait,
            "insertion_wait": insertion_wait,
            "served_requests": self.controller.served_requests,
            "max_request_wait": self.controller.max_request_wait,
            "forced_switches": self.controller.forced_switches
        }

        self.episode_reward += float(reward)
        self.episode_steps += 1

        for key in self.episode_totals:
            self.episode_totals[key] += info[key]

        if truncated and self.episode_log:
            self._log_episode(info)

        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            info
        )

    def _log_episode(self, info):

        path = Path(self.episode_log)

        episode = 1

        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                episode += sum(1 for _ in csv.DictReader(f))

        row = {
            "episode": episode,
            "demand_seed": self.episode_demand_seed,
            "sumo_seed": self.episode_sumo_seed,
            "routes_dir": self.active_routes_dir,
            "observation_mode": self.observation_mode,
            "duration_s": self.time,
            "agent_steps": self.episode_steps,
            "reward": self.episode_reward,
            **self.episode_totals,
            "served_requests": info["served_requests"],
            "max_request_wait": info["max_request_wait"],
            "forced_switches": info["forced_switches"]
        }

        new_file = not path.exists()

        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def close(self):

        if self.signal_file is not None:

            self.signal_file.close()
            self.signal_file = None
            self.signal_writer = None

        if self.connected:

            try:
                traci.close()

            finally:
                self.connected = False
