# PPO-Trainingsskript für HHRL
# Erstellt mithilfe von OpenAI auf Grundlage der
# erfolgreich getesteten SUMO-LISA+-RLlib-Kopplung.

import os
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from config.excelparser_parameters import parse_algo_parameters
from envs.owl322_wvc import TrafficSimulation


def main():

    # Anzahl der Trainingsiterationen
    training_iterations = 3

    # Einlesen der SUMO- und MDP-Parameter
    path = "config/mdp_sumo_parameters.xlsx"

    env_config = {
        "sumo_dict": parse_algo_parameters(path, "sumo", "last"),
        "mdp_dict": parse_algo_parameters(path, "mdp", "last"),
        "sumo_env_config_dir": "envs/sumo_files_owl322",
        "env": "owl322",
        "controlled_nodes": "OWL322",
        "sumo_connector": "traci",
        "gui": False,
        "skip_worker": True,
        "print_metrics": False,
        "analysis_logs": False,
        "algo": "PPO",
        "lisa_params": {
            "host": "localhost",
            "port": 59081,
            "server_path": "lisa_vissim_addon",
            "data_dir": os.path.abspath(
                "virtual_controller/Lemgo_OWL322_2021.07.08_VISSIM"
            ),
            "lisa_cfg_file": "lisa_interface/lisa_conf/lisa_config.yaml"
        }
    }

    # Verkürzte Episodendauer für technische Funktionstests.
    # Für wissenschaftliche Trainingsläufe später anpassen.
    env_config["mdp_dict"]["max_simulation_time_sec"] = 200

    # Initialisierung von Ray auf dem lokalen Rechner.
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        log_to_driver=False
    )

    agent = None

    try:

        # PPO-Konfiguration für CPU-basiertes Training
        # mit einer einzelnen Simulationsumgebung.
        config = (
            PPOConfig()
            .environment(
                env=TrafficSimulation,
                env_config=env_config
            )
            .framework("torch")
            .resources(num_gpus=0)
            .rollouts(
                num_rollout_workers=0,
                num_envs_per_worker=1,
                rollout_fragment_length=128
            )
            .training(
                train_batch_size=256,
                sgd_minibatch_size=64,
                num_sgd_iter=2
            )
            .debugging(log_level="ERROR")
        )

        # Erstellung des PPO-Agenten.
        agent = config.build()

        # Durchführung der Trainingsiterationen.
        for i in range(training_iterations):

            result = agent.train()

            print(
                "Iteration:", result["training_iteration"],
                "| Schritte:", result["timesteps_total"],
                "| Episoden gesamt:", result.get("episodes_total"),
                "| Mittlerer Episodenreward:",
                result.get("episode_reward_mean"),
                flush=True
            )

        print("Training erfolgreich abgeschlossen.")

    finally:

        # Kontrolliertes Beenden des Agenten und von Ray.
        if agent is not None:
            agent.stop()

        ray.shutdown()


if __name__ == "__main__":
    main()
    