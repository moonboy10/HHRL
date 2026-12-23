# angepasst mithilfe OpenAI
"""Gepaarter Vergleich von VA und C0 bis C7, Python 3.10+ und NumPy.

python study_evaluation.py --test
python study_evaluation.py --demo --out evaluation_demo
python study_evaluation.py --input runs.csv --out evaluation_real

Eingabe: UTF-8-CSV mit Komma und Dezimalpunkt. Eine Zeile pro Lauf,
Verkehrsart und Kennwert. Die Demo erzeugt eine vollständige Vorlage.
scenario trennt z.B. Tageszeit UND Belastung. demand_seed identifiziert
eine Nachfrage mit genau einem sumo_seed je Szenario. Bei VA bleibt
train_seed leer. C0 bis C7 benutzen jeweils dieselben Trainings-Seed-IDs.
Für jeden Vergleich müssen dieselben Eingabedateien, Beobachtungsfenster
und Kennwertdefinitionen verwendet werden. Dies vorher separat prüfen.
Nur abgeschlossene, fachlich geprüfte Läufe auswerten. Fehlende Messwerte
(z.B. kein Bus im Zeitraum) niemals als null Sekunden eintragen.

Jeder Lauf hat gleiches Gewicht, unabhängig von seiner Fahrzeugzahl.
Die Streuung bezieht sich auf Nachfragen nach Mittelung der Trainings-Seeds.
95%-Intervalle: gekreuzter Perzentil-Bootstrap der absoluten Differenz.
Bei wenigen unabhängigen Seeds nur explorativ interpretieren. Die einzelnen
Intervalle sind nicht für Mehrfachvergleiche korrigiert.
"""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np

# 1. Festes Versuchsdesign. A wird im Datensatz als VA bezeichnet.
WEIGHTS = dict(zip([f"C{i}" for i in range(8)], [25,40,50,60,70,80,90,100]))
MODES = ("bus","kfz","pedestrian","bicycle")
HEADER = ("scenario","demand_seed","sumo_seed","variant","train_seed",
          "mode","metric","unit","goal","value")
# goal: min = kleiner besser, max = größer besser, info = nur beschreiben.
# mean_loss ist die primäre Verlustzeit in Sekunden. Kfz immer ohne Busse.

def write(path, rows):
    """Modus x verhindert das Überschreiben bereits vorhandener Ergebnisse."""
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def seed(text):
    if not text.isascii() or not text.isdecimal():
        raise ValueError("Ungültige Seed-ID")
    return int(text)

def read(path):
    # 2. Die Schlüssel enthalten nur Versuchsdaten, keine Orts- oder Fahrzeug-IDs.
    # Pro Nachfrage wird dieselbe VA-Messung mit allen PPO-Modellen gepaart.
    data, designs, definitions = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if sorted(reader.fieldnames or []) != sorted(HEADER):
            raise ValueError("CSV-Spalten prüfen. Vorlage über --demo erstellen.")
        for line, row in enumerate(reader, 2):
            try:
                if None in row or None in row.values():
                    raise ValueError
                sc, demand, sim, v, training, mode, metric, unit, goal, val = (
                    row[k].strip() for k in HEADER)
                if not sc or not metric or not unit or goal not in ("min","max","info"):
                    raise ValueError
                if mode not in MODES + ("signal","all") or v not in ("VA", *WEIGHTS):
                    raise ValueError
                if metric == "mean_loss" and (goal != "min" or unit != "s" or mode not in MODES):
                    raise ValueError
                if (v == "VA") != (training == ""):
                    raise ValueError
                d, sm = seed(demand), seed(sim)
                t = None if v == "VA" else seed(training)
                x = float(val)
                if not np.isfinite(x) or x < 0:
                    raise ValueError
                if definitions.setdefault(metric, (unit,goal)) != (unit,goal):
                    raise ValueError
                simulations, models, measures = designs.setdefault(sc, ({},set(),set()))
                if simulations.setdefault(d, sm) != sm:
                    raise ValueError
                if t is not None:
                    models.add(t)
                measures.add((mode,metric))
                key = (sc,mode,metric,d,v,t)
                if key in data:
                    raise ValueError
                data[key] = x
            except ValueError:
                raise ValueError(f"CSV-Zeile {line}: ungültig, doppelt oder inkonsistent") from None
    if not data:
        raise ValueError("Leere Eingabe")
    # Ein vollständig fehlender Seed ist nur anhand eines externen Versuchsplans
    # erkennbar. Innerhalb der Datei muss das komplette Kreuzprodukt vorliegen.
    for simulations, models, measures in designs.values():
        if not models or not {(m,"mean_loss") for m in MODES} <= measures:
            raise ValueError("Trainings-Seeds oder primäre Kennwerte fehlen")
    expected = sum(len(ds)*len(ms)*(1+8*len(ts)) for ds,ts,ms in designs.values())
    if len(data) != expected:
        raise ValueError(f"Unvollständige Paarung: {expected-len(data)} Messwerte fehlen")
    return data, designs, definitions

def interval(delta, repeats, rng_seed):
    # 3. Zeilen = Nachfrage-Seeds, Spalten = Trainings-Seeds.
    # Bei jedem Durchgang ziehen wir ganze Zeilen und ganze Spalten mit
    # Zurücklegen. So bleibt dasselbe trainierte Modell über Nachfragen hinweg
    # erhalten. Die gemeinsame VA-Referenz wird nicht als neue Stichprobe gezählt.
    n, m = delta.shape
    if min(n,m) < 2:
        return None, None
    rng = np.random.default_rng(rng_seed)
    sampled = []
    for start in range(0,repeats,128):
        b = min(128,repeats-start)
        i = rng.integers(n,size=(b,n,1))
        j = rng.integers(m,size=(b,1,m))
        sampled.extend(delta[i,j].mean(axis=(1,2)))
    return tuple(np.percentile(sampled,[2.5,97.5]))

def sd(x):
    return float(np.std(x,ddof=1)) if len(x)>1 else None

def evaluate(path, repeats=5000, rng_seed=42):
    data, designs, definitions = read(path)
    summary, pairs, overview = [], [], {}
    for sc, (simulations, models, measures) in sorted(designs.items()):
        ds, ts = sorted(simulations), sorted(models)
        for mode, metric in sorted(measures):
            unit, goal = definitions[metric]
            base = np.array([data[sc,mode,metric,d,"VA",None] for d in ds])
            for v, weight in WEIGHTS.items():
                rl = np.array([[data[sc,mode,metric,d,v,t] for t in ts] for d in ds])
                # 4. Positive Verbesserung bedeutet bei Verlustzeiten eingesparte
                # Sekunden, bei einer Erfolgsquote dagegen einen Zuwachs.
                # Bei rein beschreibenden Größen bleibt die Verbesserung leer.
                direction = -1 if goal == "min" else 1
                delta = (rl - base[:,None]) * direction
                gain = delta.mean() if goal != "info" else None
                # Verhältnis der Mittelwerte statt Mittelwert einzelner Prozentwerte.
                pct = 100*gain/base.mean() if gain is not None and base.mean()>0 else None
                lo, hi = interval(delta,repeats,rng_seed) if goal != "info" else (None,None)
                meta = dict(scenario=sc,variant=v,bus_weight_pct=weight,mode=mode,
                            metric=metric,unit=unit,goal=goal)
                summary.append(dict(**meta,n_demand=len(ds),n_train=len(ts),
                    va_mean=base.mean(),rl_mean=rl.mean(),va_sd=sd(base),
                    rl_sd=sd(rl.mean(axis=1)),rl_minus_va=rl.mean()-base.mean(),
                    gain=gain,gain_pct=pct,ci95_low=lo,ci95_high=hi,
                    bootstrap_repeats=repeats,bootstrap_seed=rng_seed))
                for i,d in enumerate(ds):
                    for j,t in enumerate(ts):
                        pairs.append(dict(**meta,demand_seed=d,sumo_seed=simulations[d],
                            train_seed=t,va=base[i],rl=rl[i,j],rl_minus_va=rl[i,j]-base[i]))
                # 5. Alle vier Verkehrsarten nebeneinander, ohne sie zu einer
                # Gesamtpunktzahl zusammenzurechnen. Vorzeichen sind deskriptiv.
                if metric == "mean_loss":
                    record = overview.setdefault((sc,v),dict(scenario=sc,variant=v,
                                                             bus_weight_pct=weight))
                    record[mode+"_saved_s"] = gain
    for row in overview.values():
        gains = [row[m+"_saved_s"] for m in MODES]
        row["mixed_signs"] = min(gains)<0<max(gains)
    return summary, pairs, list(overview.values())

def demo():
    # 6. Rein erfundene Werte für den Softwaretest. Kein SUMO-Lauf und kein
    # Hinweis darauf, welche Gewichtung in einem realen Versuch besser ist.
    rows = []
    for d in range(300,306):
        for i,mode in enumerate(MODES):
            base = 10 + i + (d-300)/2
            for v in ("VA", *WEIGHTS):
                for t in ([""] if v=="VA" else [42,43,44]):
                    value = base
                    if v!="VA":
                        value += (-1 if i==0 else 0.5)*WEIGHTS[v]/25
                        value += (t-43)*0.4 + (d-302.5)*0.1
                    rows.append(dict(zip(HEADER,("DEMO",d,42,v,t,mode,"mean_loss","s","min",value))))
    return rows

class Checks(unittest.TestCase):
    def run_rows(self, rows):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"input.csv"
            write(path,rows)
            return evaluate(path,200)
    def test_pairing(self):
        summary,pairs,overview = self.run_rows(demo())
        self.assertEqual((len(summary),len(pairs),len(overview)),(32,576,8))
        self.assertAlmostEqual(overview[0]["bus_saved_s"],1)
        self.assertAlmostEqual(overview[0]["kfz_saved_s"],-0.5)
        self.assertTrue(overview[0]["mixed_signs"])
    def test_duplicate(self):
        self.assertRaises(ValueError,self.run_rows,demo()+demo()[:1])
    def test_incomplete(self):
        self.assertRaises(ValueError,self.run_rows,demo()[1:])
    def test_seed(self):
        rows = demo()
        rows[1]["sumo_seed"]=41
        self.assertRaises(ValueError,self.run_rows,rows)
    def test_zero(self):
        rows = demo()
        for row in rows:
            if row["variant"]=="VA":
                row["value"]=0
        self.assertIsNone(self.run_rows(rows)[0][0]["gain_pct"])
    def test_bootstrap(self):
        self.assertEqual(interval(np.ones((4,3)),200,42),(1.,1.))
        self.assertEqual(interval(np.ones((1,3)),200,42),(None,None))
        x = np.arange(12).reshape(4,3)
        self.assertEqual(interval(x,200,42),interval(x,200,42))
    def test_larger_better(self):
        rows = demo()
        extra = [dict(r,metric="share",goal="max",unit="pct") for r in rows if r["mode"]=="bus"]
        s = self.run_rows(rows+extra)[0]
        self.assertAlmostEqual(next(r["gain"] for r in s if r["metric"]=="share"),-1.)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo",action="store_true")
    group.add_argument("--input",type=Path)
    group.add_argument("--test",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=["study_evaluation"],verbosity=2)
        return
    if not args.out or args.out.exists():
        parser.error("Bitte mit --out einen neuen, noch nicht vorhandenen Ordner wählen.")
    path = args.input
    if args.demo:
        args.out.mkdir(parents=True)
        path = args.out/"demo_input.csv"
        write(path,demo())
    results = evaluate(path)
    if not args.demo:
        args.out.mkdir(parents=True)
    for name,rows in zip(("summary","pairs","tradeoffs"),results):
        write(args.out/(name+".csv"),rows)
        print(name,len(rows),"Datenzeilen")
    if args.demo:
        print("Nur synthetische Testdaten. Kein Training, keine Simulation.")

if __name__=="__main__":
    main()
