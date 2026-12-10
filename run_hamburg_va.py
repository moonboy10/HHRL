# angepasst mithilfe OpenAI

import csv
import argparse
import tempfile
from pathlib import Path
from datetime import datetime, timedelta

import traci

from lisa_interface.hamburg_connection import HamburgConnection
from lisa_interface.hamburg_schedule import HamburgSchedule

# angepasst mithilfe OpenAI
from hamburg_simulation_metadata import SimulationMetadata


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


def run_simulation(
    szenario,
    dauer,
    startzeit=None,
    routes_dir=None,
    seed=42,
    queue_period=1.0,
    cooldown=0
):

    # angepasst mithilfe OpenAI
    if cooldown < 0:
        raise ValueError("Nachlaufdauer darf nicht negativ sein")

    if cooldown > 0 and szenario != "daily":
        raise ValueError("Nachlauf erfordert Szenario daily")

    gesamtdauer = dauer + cooldown

    schedule = None
    startprogramm = 1

    if startzeit is not None:

        schedule = HamburgSchedule(
            LISA_DIR / "z1_fg28768.xml"
        )

        startprogramm = schedule.get_program(startzeit)

        print("Simulierter Start:", startzeit)
        print("Startprogramm:", startprogramm)

    # angepasst mithilfe OpenAI
    route_optionen = []

    if szenario == "daily":

        if startzeit is None:
            raise ValueError("Startdatum und Startzeit erforderlich")

        if routes_dir is None:
            raise ValueError("Routenverzeichnis erforderlich")

        routes_dir = Path(routes_dir).resolve()

        routendateien = [
            routes_dir / "daily_vehicle_flows.rou.xml",
            routes_dir / "daily_pedestrian_flows.rou.xml"
        ]

        for routendatei in routendateien:

            if not routendatei.is_file():
                raise FileNotFoundError(routendatei)

        route_optionen = [
            "--route-files",
            ",".join(str(p) for p in routendateien)
        ]

    print("Nachfragedauer:", dauer, "s")
    print("Nachlaufdauer:", cooldown, "s")
    print("Gesamtsimulationsdauer:", gesamtdauer, "s")

    print("SUMO-Seed:", seed)
    print("Queue-Ausgabeintervall:", queue_period, "s")

    lisa = HamburgConnection(
        data_dir=LISA_DIR,
        signal_program=startprogramm
    )

    # angepasst mithilfe OpenAI
    results_root = SUMO_DIR / "results"
    results_root.mkdir(exist_ok=True)

    results_dir = Path(tempfile.mkdtemp(
        prefix=f"va_{szenario}_",
        dir=results_root
    ))

    print("Ergebnisordner:", results_dir)

    # angepasst mithilfe OpenAI
    metadata = SimulationMetadata(
        results_dir=results_dir,
        controller="VA",
        scenario=szenario,
        duration=dauer,
        startzeit=startzeit,
        seed=seed,
        queue_period=queue_period,
        startprogramm=startprogramm,
        sumo_dir=SUMO_DIR,
        lisa_dir=LISA_DIR,
        routes_dir=routes_dir,
        cooldown=cooldown
    )

    simulationsergebnisse = None
    fehler = None
    signaldatei = None
    sumo_gestartet = False

    try:

        traci.start([
            "sumo",
            "-c", str(SUMO_DIR / f"{szenario}.sumocfg"),
            "--end", str(gesamtdauer),
            "--seed", str(seed),
            *route_optionen,
            "-a",
            str(SUMO_DIR / "detectors.add.xml") + "," +
            str(SUMO_DIR / "pedestrian_detectors.add.xml"),
            "--duration-log.statistics", "false",
            "--tripinfo-output", str(results_dir / "tripinfo.xml"),
            "--tripinfo-output.write-unfinished", "true",
            "--personinfo-output", str(results_dir / "personinfo.xml"),
            "--statistic-output", str(results_dir / "statistics.xml"),
            # angepasst mithilfe OpenAI
            "--queue-output", str(results_dir / "queue.xml"),
            "--queue-output.period", str(queue_period)
        ])

        sumo_gestartet = True

        vorherige_belegung = [0, 0]

        anforderung_offen = False
        taster_aktiv = False

        anzahl_anforderungen = 0
        anzahl_freigaben = 0

        # angepasst mithilfe OpenAI
        signaldatei = None
        anzahl_signalzustaende = 0
        letzter_zustand = None
        betriebsbereit = False

        # angepasst mithilfe OpenAI
        signaldatei = (results_dir / "signals.csv").open(
            "x", newline="", encoding="utf-8"
        )

        writer = csv.writer(signaldatei)

        writer.writerow([
            "time_s",
            "datetime",
            "requested_program",
            "actual_program",
            "cycle_second",
            "LISA_K1", "LISA_K2", "LISA_F3",
            "LISA_B1T", "LISA_AV3",
            "SUMO_state",
            "SUMO_K1", "SUMO_K2", "SUMO_F3"
        ])

        # LISA bei Sekunde 0 initialisieren
        signals = lisa.initialize()

        print("Task-ID:", lisa.task_id)
        print("Initialisierung erfolgreich")

        for sekunde in range(gesamtdauer):

            if cooldown > 0 and sekunde == dauer:

                print("\n--- Nachlaufphase gestartet ---")
                print("Simulationszeit:", sekunde)
                print("Kfz im Netz:", traci.vehicle.getIDCount())
                print("FG im Netz:", traci.person.getIDCount())

            zeitpunkt = (
                startzeit + timedelta(seconds=sekunde)
                if startzeit is not None else None
            )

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
            writer.writerow([
                sekunde,
                zeitpunkt.isoformat() if zeitpunkt else "",
                lisa.signal_program,
                lisa.actual_signal_program,
                lisa.cycle_second,
                *signals,
                zustand,
                *zustand
            ])

            anzahl_signalzustaende += 1

            # Schreibpuffer regelmaessig leeren
            if anzahl_signalzustaende % 60 == 0:
                signaldatei.flush()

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

            # angepasst mithilfe OpenAI
            if schedule is not None:

                naechster_zeitpunkt = (
                    startzeit
                    + timedelta(seconds=sekunde + 1)
                )

                programm = schedule.get_program(
                    naechster_zeitpunkt
                )

                if programm != lisa.signal_program:

                    print(
                        f"{naechster_zeitpunkt}: "
                        f"Programmwunsch SP {programm}"
                    )

                    lisa.signal_program = programm

            signals = lisa.step(det_string)

        # angepasst mithilfe OpenAI
        signaldatei.flush()

        print("Gespeicherte Signalzustaende:", anzahl_signalzustaende)

        print("\n--- Simulationsergebnis ---")
        print("Szenario:", szenario)
        print("SUMO-Zeit:", traci.simulation.getTime())
        print("LISA-Zeit:", lisa.sim_time)
        print("FG-Anforderungen:", anzahl_anforderungen)
        print("FG-Freigaben:", anzahl_freigaben)
        print("Kfz im Netz:", traci.vehicle.getIDCount())
        print("FG im Netz:", traci.person.getIDCount())
        print("Simulation abgeschlossen")

        # angepasst mithilfe OpenAI
        simulationsergebnisse = {
            "sumo_time_s": traci.simulation.getTime(),
            "lisa_time_s": lisa.sim_time,
            "pedestrian_requests": anzahl_anforderungen,
            "pedestrian_green_phases": anzahl_freigaben,
            "signal_records": anzahl_signalzustaende,
            "remaining_vehicles": traci.vehicle.getIDCount(),
            "remaining_persons": traci.person.getIDCount()
        }

    except BaseException as exc:

        fehler = f"{type(exc).__name__}: {exc}"
        raise

    finally:

        # angepasst mithilfe OpenAI
        try:

            try:

                if signaldatei is not None:
                    signaldatei.close()

            finally:

                try:
                    if sumo_gestartet:
                        traci.close()
                finally:
                    lisa.close()

        except BaseException as exc:

            cleanup_fehler = f"{type(exc).__name__}: {exc}"

            fehler = (
                f"{fehler}; Cleanup: {cleanup_fehler}"
                if fehler else cleanup_fehler
            )

            raise

        finally:

            metadata.finish(
                success=(
                    fehler is None
                    and simulationsergebnisse is not None
                ),
                results=simulationsergebnisse,
                error=fehler
            )

            print("Metadaten gespeichert:", metadata.datei)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["morgen", "tag", "abend", "daily"],
        default="morgen"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=300
    )

    parser.add_argument(
        "--start-date",
        type=str,
        default=None
    )

    parser.add_argument(
        "--start-time",
        type=str,
        default=None
    )

    parser.add_argument(
        "--routes-dir",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--queue-period",
        type=float,
        choices=[0.1, 1.0, 5.0, 10.0],
        default=1.0
    )

    parser.add_argument(
        "--cooldown",
        type=int,
        default=0,
        help="Nachlaufdauer in Sekunden"
    )

    args = parser.parse_args()

    if args.cooldown < 0:
        parser.error("Nachlaufdauer darf nicht negativ sein")

    if args.cooldown > 0 and args.scenario != "daily":
        parser.error("Nachlauf erfordert Szenario daily")

    startzeit = None

    if (args.start_date is None) != (args.start_time is None):
        parser.error(
            "--start-date und --start-time gemeinsam angeben"
        )

    if args.start_date is not None:

        try:
            startzeit = datetime.fromisoformat(
                f"{args.start_date}T{args.start_time}"
            )
        except ValueError:
            parser.error("Ungueltiges Datum oder Uhrzeit")

        if startzeit.tzinfo is not None or startzeit.microsecond:
            parser.error(
                "Lokale Startzeit in ganzen Sekunden angeben"
            )

    maximale_dauer = (
        604800 if args.scenario == "daily" else 3600
    )

    if not 1 <= args.duration <= maximale_dauer:
        parser.error(
            f"Simulationsdauer muss zwischen 1 "
            f"und {maximale_dauer} liegen"
        )

    if args.seed < 0:
        parser.error("Seed darf nicht negativ sein")

    if args.scenario == "daily":

        if startzeit is None:
            parser.error("daily erfordert Datum und Startzeit")

        if args.routes_dir is None:
            parser.error("daily erfordert --routes-dir")

        for name in [
            "daily_vehicle_flows.rou.xml",
            "daily_pedestrian_flows.rou.xml"
        ]:

            if not (args.routes_dir / name).is_file():
                parser.error(f"Routendatei fehlt: {name}")

    elif args.routes_dir is not None:

        parser.error("--routes-dir erfordert Szenario daily")

    run_simulation(
        args.scenario,
        args.duration,
        startzeit,
        routes_dir=args.routes_dir,
        seed=args.seed,
        queue_period=args.queue_period,
        cooldown=args.cooldown
    )
