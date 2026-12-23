# angepasst mithilfe OpenAI
"""Hilfsfunktionen für spätere HHRL-Pilotläufe, Python 3.10+.
Direkter Start führt ausschließlich synthetische Tests aus.
Keine Verbindung zu SUMO, LISA oder Ray. Kein Zugriff auf Anlagendaten.
"""
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path


# 1. Ausgabeprofile für die Umgebung
# Der bisherige HamburgEnv-Code fordert detaillierte SUMO-Ausgaben nur an,
# wenn results_dir gesetzt ist. Die neue Umgebung muss diesen Vertrag übernehmen.
# In der .sumocfg und in Zusatzdateien separat aktivierte Ausgaben bleiben davon
# unberührt. Für jeden Lauf einen eigenen Ordner verwenden.
def output_config(run_dir, mode):
    if mode not in ("pilot", "train", "validate", "evaluate"):
        raise ValueError("Unbekannter Modus")
    folder = Path(run_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return {
        "results_dir": str(folder) if mode == "evaluate" else None,
        "episode_log": str(folder / "episodes.csv")
    }


# 2. Vorläufige Pilotparameter, keine Literaturvorgaben.
# Alle Zeitpunkte zählen Agentenschritte, keine PPO-Iterationen. Bei 1 s pro
# Entscheidung sind 50.000 Schritte rund 13,9 simulierte Stunden.
@dataclass(frozen=True)
class Settings:
    minimum: int = 300_000
    maximum: int = 2_000_000
    interval: int = 50_000
    patience: int = 5
    relative: float = 0.01

    def __post_init__(self):
        whole = (self.minimum, self.maximum, self.interval, self.patience)
        if any(type(x) is not int or x <= 0 for x in whole):
            raise ValueError("Positive ganze Zahlen erforderlich")
        if self.minimum > self.maximum or not 0 < self.relative < 1:
            raise ValueError("Pilotparameter prüfen")


class PilotStop:
    """Ein Objekt je Modell und Trainings-Seed, nur für Pilotläufe.

    Nach jeder PPO-Iteration due(result["timesteps_total"]) abfragen.
    Falls True, auf denselben separaten Validierungsfällen auswerten.
    observe erhält {Fallkennung: gewichtete Verlustzeit} in Sekunden.
    Der Fallwert ist die positive Summe der mit den jeweiligen Reward-Gewichten
    gewichteten mittleren Verlustzeiten. Kleinere Werte sind besser.
    Ausschließlich vergleichbare, abgeschlossene Validierungen übergeben.
    Kein Test-Seed zur Modellauswahl. Bei reinem Bus-Reward muss jeder
    Validierungsfall Busverkehr enthalten. Keine Trainings-Rewards einsetzen.
    """
    def __init__(self, cases, settings=Settings()):
        self.cases = tuple(cases)
        if not self.cases or len(set(self.cases)) != len(self.cases):
            raise ValueError("Validierungsfälle müssen eindeutig sein")
        self.cfg = settings
        self.next_step = min(settings.interval, settings.maximum)
        self.last = 0
        self.best = self.anchor = None
        self.bad = 0
        self.stopped = False

    def due(self, steps):
        # Ein Trainingsbatch kann eine Marke überschreiten. Deshalb >= statt
        # Gleichheit. Die tatsächlich erreichte Schrittzahl wird dokumentiert.
        if type(steps) is not int or steps < self.last:
            raise ValueError("Ungültiger Schrittzähler")
        return not self.stopped and steps >= self.next_step

    def observe(self, steps, losses):
        if not self.due(steps):
            raise ValueError("Keine Validierung fällig")
        if set(losses) != set(self.cases):
            raise ValueError("Validierungsfälle unvollständig oder verändert")
        if any(not math.isfinite(x) or x < 0 for x in losses.values()):
            raise ValueError("Ungültige Verlustzeit")
        score = math.fsum(losses[k] for k in self.cases) / len(self.cases)
        self.last = steps
        # Jede echte Bestleistung kann einen Checkpoint auslösen. Die Geduld
        # wird dagegen erst bei insgesamt mindestens 1 % Verbesserung erneuert.
        save_best = self.best is None or score < self.best
        if save_best:
            self.best = score
        if steps < self.cfg.minimum:
            self.bad = 0
        elif self.anchor is None:
            # Bei 300.000 Schritten beginnt die Beobachtung des Plateaus.
            self.anchor = self.best
        elif score < self.anchor and score <= self.anchor * (1-self.cfg.relative):
            self.anchor = score
            self.bad = 0
        else:
            self.bad += 1
        reason = "continue"
        if steps >= self.cfg.maximum:
            reason = "budget"
        elif self.bad >= self.cfg.patience:
            reason = "plateau"
        self.stopped = reason != "continue"
        # Keine mehrfachen Bewertungen desselben Modells nach großen Batches.
        self.next_step = min((steps // self.cfg.interval + 1)*self.cfg.interval,
                             self.cfg.maximum)
        return dict(steps=steps, loss_s=score, best_s=self.best,
                    save_best=save_best, stale=self.bad, reason=reason,
                    stop=self.stopped)


# 3. Vergleich eines und zweier unabhängiger Arbeitsprozesse.
# worker(seed, folder) muss als importierbare Funktion definiert sein und
# die tatsächliche Zahl bearbeiteter Agentenschritte zurückgeben. Später muss
# jeder Worker seine eigene Umgebung starten und nach dem Lauf schließen.
# Für einen fairen Vergleich feste Schrittzahl und identische Seeds nutzen.
# Dieser Helfer parallelisiert ganze Modelle, keine einzelnen SUMO-Schritte.
def _run(worker, seed, folder):
    folder.mkdir(exist_ok=False)
    count = worker(seed, folder)
    if type(count) is not int or count <= 0:
        raise ValueError("Ungültige Schrittzahl")
    return count, os.getpid()


def compare_workers(worker, seeds, root):
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Mindestens zwei verschiedene Seeds erforderlich")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    report = []
    for n in (1, 2):
        start = time.perf_counter()
        # spawn startet frische Python-Prozesse und übernimmt keine bestehende
        # TraCI-Verbindung. Der Elternprozess wartet auf den Abschluss aller Jobs.
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as pool:
            jobs = [pool.submit(_run, worker, seed, root / f"workers_{n}_job_{i}")
                    for i, seed in enumerate(seeds)]
            results = [job.result() for job in jobs]
        seconds = time.perf_counter()-start
        counts = [result[0] for result in results]
        if report and counts != report[0]["steps"]:
            raise ValueError("Unterschiedliche Arbeitsmengen im Vergleich")
        report.append(dict(workers=n, processes_used=len({r[1] for r in results}),
                           steps=counts, wall_s=seconds, steps_per_s=sum(counts)/seconds))
    (root / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# 4. Rein synthetische Tests. Die Pausen erzeugen keine realistische Last.
# Die Testdaten werden in einem temporären Ordner automatisch entfernt.
def _dummy(seed, folder):
    (folder / "test.txt").write_text(str(seed), encoding="utf-8")
    time.sleep(0.08)
    return 100


class Tests(unittest.TestCase):
    def test_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            for mode in ("pilot","train","validate"):
                self.assertIsNone(output_config(d,mode)["results_dir"])
            self.assertTrue(output_config(d,"evaluate")["results_dir"])

    def test_plateau(self):
        pilot = PilotStop(["A","B"])
        for t in range(50000,550001,50000):
            row = pilot.observe(t, {"A":9,"B":11})
            self.assertEqual(row["stop"], t == 550000)
        self.assertEqual(row["reason"],"plateau")

    def test_improvement(self):
        p = PilotStop([1])
        p.observe(300000,{1:100})
        self.assertEqual(p.observe(350000,{1:99.5})["stale"],1)
        self.assertEqual(p.observe(400000,{1:99})["stale"],0)

    def test_zero(self):
        p = PilotStop([1])
        p.observe(300000,{1:0})
        self.assertEqual(p.observe(350000,{1:0})["stale"],1)

    def test_batch(self):
        p = PilotStop([1])
        self.assertFalse(p.due(49999))
        p.observe(51200,{1:10})
        self.assertFalse(p.due(51200))
        self.assertTrue(p.due(100352))

    def test_budget(self):
        p = PilotStop([1])
        self.assertEqual(p.observe(2000896,{1:1})["reason"],"budget")

    def test_validation(self):
        p = PilotStop([1])
        for invalid in ({2:1},{1:math.nan},{1:-1}):
            with self.assertRaises(ValueError):
                p.observe(50000,invalid)

    def test_processes(self):
        with tempfile.TemporaryDirectory() as d:
            rows = compare_workers(_dummy,[42,43],Path(d)/"test")
            self.assertEqual([r["workers"] for r in rows],[1,2])
            self.assertEqual(rows[1]["steps"],[100,100])
            self.assertEqual(len(list(Path(d).rglob("test.txt"))),4)


if __name__ == "__main__":
    print("Nur Funktionstests. Kein SUMO, LISA oder PPO-Training.",flush=True)
    unittest.main(verbosity=2)
