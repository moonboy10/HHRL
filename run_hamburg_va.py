# angepasst mithilfe OpenAI

import csv
import argparse
import tempfile
from pathlib import Path

import traci

from lisa_interface.hamburg_connection import HamburgConnection


# Projektpfade
ROOT = Path(__file__).resolve().parent

SUMO_DIR = ROOT / "envs/sumo_files_hamburg_28768"
LISA_DIR = ROOT / "virtual_controller/Hamburg_Test_SUMO"

TLS_ID = "cluster0_1"

KFZ_DETEKTOREN = ["D1.1", "D2.2"]

FG_DETEKTOREN = {
    "T3.3": ":cluster0_1_w0",
    "T3.3_2": ":cluster0_1_w1"
}

CROSSING = ":cluster0_1_c0"


def run_simulation(szenario, dauer):

    lisa = HamburgConnection(
        data_dir=LISA_DIR,
        signal_program=1
    )

    # angepasst mithilfe OpenAI
    results_root = SUMO_DIR / "results"
    results_root.mkdir(exist_ok=True)

    results_dir = Path(tempfile.mkdtemp(
        prefix=f"va_{szenario}_",
        dir=results_root
    ))

    print("Ergebnisordner:", results_dir)

    traci.start([
        "sumo",
        "-c", str(SUMO_DIR / f"{szenario}.sumocfg"),
        "-a",
        str(SUMO_DIR / "detectors.add.xml") + "," +
        str(SUMO_DIR / "pedestrian_detectors.add.xml"),
        "--duration-log.statistics", "false",
        "--tripinfo-output", str(results_dir / "tripinfo.xml"),
        "--tripinfo-output.write-unfinished", "true",
        "--personinfo-output", str(results_dir / "personinfo.xml"),
        "--statistic-output", str(results_dir / "statistics.xml"),
        # angepasst mithilfe OpenAI
        "--queue-output", str(results_dir / "queue.xml")
    ])

    vorherige_belegung = [0, 0]

    anforderung_offen = False
    taster_aktiv = False

    anzahl_anforderungen = 0
    anzahl_freigaben = 0

    # angepasst mithilfe OpenAI
    signalverlauf = []
    letzter_zustand = None
    betriebsbereit = False

    try:

        # LISA bei Sekunde 0 initialisieren
        signals = lisa.initialize()

        print("Task-ID:", lisa.task_id)
        print("Initialisierung erfolgreich")

        for sekunde in range(dauer):

            # Einschaltvorgang behandeln
            if not betriebsbereit and signals[:3] == (0, 0, 3):

                zustand = "rrr"

            else:

                zustand = lisa.to_sumo(signals)
                betriebsbereit = True

            if not betriebsbereit and sekunde >= 30:
                raise RuntimeError(
                    "Einschaltvorgang nicht abgeschlossen"
                )

            # Synchronisation pruefen
            if abs(traci.simulation.getTime() - lisa.sim_time) > 0.001:
                raise RuntimeError(
                    "SUMO- und LISA-Zeit stimmen nicht ueberein"
                )

            # Signalzustand an SUMO uebertragen
            traci.trafficlight.setRedYellowGreenState(
                TLS_ID, zustand
            )

            # angepasst mithilfe OpenAI
            signalverlauf.append([
                sekunde,
                lisa.signal_program,
                lisa.actual_signal_program,
                lisa.cycle_second,
                *signals,
                zustand,
                *zustand
            ])

            if zustand != letzter_zustand:

                print(f"Sekunde {sekunde}: {zustand}")

                if zustand[2] == "G":
                    anzahl_freigaben += 1

                letzter_zustand = zustand

            if zustand[2] == "G":
                anforderung_offen = False

            belegung = [0, 0]
            fg_erkannt = False

            # Zehn SUMO-Schritte ausfuehren
            for _ in range(10):

                traci.simulationStep()

                # Kfz-Detektoren auswerten
                for i, d in enumerate(KFZ_DETEKTOREN):

                    anzahl = traci.lanearea.getLastStepVehicleNumber(d)

                    belegung[i] = max(belegung[i], anzahl)

                # Fussgaenger mit Querungsabsicht erkennen
                if zustand[2] == "r" and not anforderung_offen:

                    for d, bereich in FG_DETEKTOREN.items():

                        ids = set(
                            traci.lanearea.getLastStepVehicleIDs(d)
                        )

                        for pid in traci.edge.getLastStepPersonIDs(
                            bereich
                        ):

                            if (
                                pid in ids
                                and traci.person.getNextEdge(pid)
                                == CROSSING
                            ):
                                fg_erkannt = True

            # Kfz-Detektormeldungen aufbereiten
            meldungen = []

            for i in range(2):

                praefix = "" if i == 0 else f"({i})"

                if belegung[i] > 0:

                    meldungen.append(
                        praefix + str(belegung[i])
                    )

                elif vorherige_belegung[i] > 0:

                    meldungen.append(
                        praefix + str(-vorherige_belegung[i])
                    )

            vorherige_belegung = belegung.copy()

            # Fussgaengeranforderung uebertragen
            if taster_aktiv:

                meldungen.append("(2)-1")
                taster_aktiv = False

            elif fg_erkannt and not anforderung_offen:

                meldungen.append("(2)1")

                anforderung_offen = True
                taster_aktiv = True

                anzahl_anforderungen += 1

                print(
                    f"Sekunde {sekunde + 1}: FG-Anforderung"
                )

            # LISA um eine Sekunde fortschreiben
            det_string = "/".join(meldungen)

            signals = lisa.step(det_string)

        # angepasst mithilfe OpenAI
        with (results_dir / "signals.csv").open(
            "x", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                "time_s",
                "requested_program",
                "actual_program",
                "cycle_second",
                "LISA_K1", "LISA_K2", "LISA_F3",
                "LISA_B1T", "LISA_AV3",
                "SUMO_state",
                "SUMO_K1", "SUMO_K2", "SUMO_F3"
            ])
            writer.writerows(signalverlauf)

        print("Gespeicherte Signalzustaende:", len(signalverlauf))

        print("\n--- Simulationsergebnis ---")
        print("Szenario:", szenario)
        print("SUMO-Zeit:", traci.simulation.getTime())
        print("LISA-Zeit:", lisa.sim_time)
        print("FG-Anforderungen:", anzahl_anforderungen)
        print("FG-Freigaben:", anzahl_freigaben)
        print("Simulation abgeschlossen")

    finally:

        # angepasst mithilfe OpenAI
        try:
            traci.close()
        finally:
            lisa.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["morgen", "tag", "abend"],
        default="morgen"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=300
    )

    args = parser.parse_args()

    if not 1 <= args.duration <= 3600:
        parser.error("Simulationsdauer muss zwischen 1 und 3600 liegen")

    run_simulation(args.scenario, args.duration)
