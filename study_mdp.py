# angepasst mithilfe OpenAI
"""Simulationsbaustein für HHRL. Erstellt mithilfe von OpenAI.
Python 3.10+, keine Zusatzpakete. Direkt aufrufen für synthetische Tests.
Keine Signalsteuerung: Der externe Phasenautomat prüft sämtliche Übergänge,
Anforderungsfristen und Freigabegrenzen und liefert die zulässigen Aktionen.
Jeder Aufruf gilt für eine volle Sekunde ab dem Entscheidungszeitpunkt.
"""
# 1. Hilfsmittel aus der Python-Standardbibliothek
# math prüft Messwerte, unittest führt die Tests aus. dataclass bündelt die
# Entscheidung in einem Objekt. index liest eine ganzzahlige Aktion ein, ohne etwa 0,9
# auf 0 abzurunden.
import math
import unittest
from dataclasses import dataclass
from operator import index

# 2. Welche Informationen bekommt der Agent?
# Die erste Gruppe in jeder Zeile benennt die Messbereiche, der Text dahinter die
# Messgrößen. Für beide Richtungen gelten dieselben Feldnamen. Die aufrufende Umgebung
# muss die Messwerte liefern und die Zuordnung der Richtungen beibehalten.
GROUPS = (
    # Kfz ohne Busse und Fahrräder (2 × 5). Anzahl im Zulauf, davon stehend, mittlere
    # Geschwindigkeit in m/s, Rückstaulänge in m und längste Wartezeit in s.
    (("car1", "car2"), "count halted speed queue_m max_wait"),
    # Busse (2 × 5). Die Funktion bus_features liefert diese fünf Rohwerte je Richtung.
    (("bus1", "bus2"), "count distance speed eta max_wait"),
    # Fußverkehr (4 × 3). Zwei äußere Wartebereiche und zwei Gehrichtungen auf der
    # Mittelinsel. Je Bereich zählen wir Wartende und erfassen maximale und mittlere
    # Wartezeit.
    (("outer1", "outer2", "island1", "island2"), "count max_wait mean_wait"),
    # Radverkehr (2 × 4). Anzahl, davon stehend, mittlere Geschwindigkeit und längste
    # Wartezeit.
    (("bike1", "bike2"), "count halted speed max_wait"),
    # Signalzustand (8). Zuerst drei Schalter für Kfz-Grün, Fußgängergrün oder
    # Übergang. Dann vergangene Zeit, verbleibende Mindestfreigabe, offene Anforderung
    # (0/1), Alter der ältesten offenen Anforderung und Erlaubnis zum Wechsel (0/1).
    (("signal",), "motor walk transition elapsed min_left request oldest switch_allowed"),
)
# Aus den Kombinationen entstehen 10 + 10 + 12 + 8 + 8 = 48 Namen, z. B. bus1.distance.
# Ihre Reihenfolge legt fest, an welcher Position der Agent jeden Wert liest. Sie muss
# bei Training und Auswertung identisch sein.
FIELDS = tuple(f"{g}.{k}" for groups, keys in GROUPS
               for g in groups for k in keys.split())

# Vorläufige Skalen, keine Anlagenwerte. Für alle Versuche gemeinsam festlegen.
# 3. Bezugsgrößen in derselben Reihenfolge wie oben. Für Busse stehen die Werte für 2
# Busse, 80 m, 20 m/s, 60 s geschätzte Ankunftszeit und 120 s Wartezeit. Eine längere
# Wartezeit ist möglich. Der Agent kann sie oberhalb der Skala nur nicht mehr
# unterscheiden.
SCALES = dict(car=(20,20,20,80,120), bus=(2,80,20,60,120),
              outer=(20,120,120), island=(20,120,120),
              bike=(20,20,15,120), signal=(1,1,1,300,120,1,120,1))
# Die Endziffer wird entfernt, damit z. B. bus1 und bus2 dieselbe Skala erhalten. zip
# verbindet Feld und Bezugsgröße paarweise. strict=True meldet abweichende
# Listenlängen.
LIMITS = {f"{g}.{key}": cap for groups, keys in GROUPS for g in groups
          for key, cap in zip(keys.split(), SCALES[g.rstrip("12")], strict=True)}

# 4. Eingaben prüfen. Fehlende Zahlen (NaN), unendliche und negative Werte würden die
# Beobachtung verfälschen. Die Funktion bricht in diesen Fällen mit einer Fehlermeldung
# ab.
def nonnegative(x):
    if not math.isfinite(x) or x < 0:
        raise ValueError("Messwert muss endlich und nichtnegativ sein")
    return float(x)

# 5. Einen Zulauf auswerten. Diese Funktion einmal je Fahrtrichtung aufrufen.
def bus_features(buses, reach=80, stopped_eta=60):
    """Pro Zulauf: Tupel (Distanz zur Haltlinie in m, m/s, Wartezeit in s).
    Nur anfahrende Busse übergeben. ETA bei Stillstand ist ein Ersatzwert.
    Bei geänderter Reichweite oder ETA auch LIMITS entsprechend anpassen.
    """
    if not nonnegative(reach) or not nonnegative(stopped_eta):
        raise ValueError("Positive Grenzen nötig")
    # d ist die Entfernung, v die Geschwindigkeit und w die Wartezeit. Negative
    # Distanzen kennzeichnen bereits vorbeigefahrene Busse. Die Haltlinie und die
    # äußere Grenze zählen noch zum Erfassungsbereich.
    active = []
    for d, v, w in buses:
        if not math.isfinite(d):
            raise ValueError("Ungültige Entfernung")
        if 0 <= d <= reach:
            active.append((d, nonnegative(v), nonnegative(w)))
    # Ist der Zulauf leer, werden alle fünf Werte null. Über count lässt sich das von
    # einem Bus direkt an der Haltlinie unterscheiden.
    if not active:
        return dict.fromkeys(("count","distance","speed","eta","max_wait"), 0)
    # min vergleicht die Tupel zuerst nach Entfernung. Bei gleicher Entfernung gewinnt
    # die kleinere Geschwindigkeit. Der Unterstrich verwirft die Wartezeit dieses
    # einzelnen Busses.
    d, v, _ = min(active)
    # ETA schätzt die Zeit bis zur Haltlinie bei konstantem Tempo. 40 m bei 5 m/s
    # ergeben 8 s. Direkt an der Linie gilt 0 s. Bei höchstens 0,1 m/s vor der Linie
    # verwenden wir einen Ersatzwert, denn eine Ankunftsprognose ist dann kaum
    # aussagekräftig.
    eta = 0 if d == 0 else d/v if v > 0.1 else stopped_eta
    # Distanz, Geschwindigkeit und ETA gehören zum nächsten Bus. max_wait ist dagegen
    # das Maximum über alle erfassten Busse dieses Zulaufs.
    return dict(count=len(active), distance=d, speed=v, eta=eta,
                max_wait=max(b[2] for b in active))

# 6. Aus Rohdaten einen Beobachtungsvektor für den Agenten bilden.
def encode(raw, limits=LIMITS):
    """Flaches Mapping mit Schlüsseln aus FIELDS -> (Vektor, gekappte Felder).
    Kfz ohne Busse und Fahrräder. Keine wartende Person doppelt erfassen.
    Leere Gruppen mit Nullwerten übergeben. Zeiten in s, Geschwindigkeiten in m/s.
    """
    # Alle 48 Schlüssel müssen vorhanden sein. Ein fehlender Messwert darf nicht
    # unbemerkt als leerer Zulauf interpretiert werden.
    if set(raw) != set(FIELDS) or set(limits) != set(FIELDS):
        raise ValueError("Fehlende oder zusätzliche Felder")
    # values enthält die 48 skalierten Werte. clipped protokolliert separat, welche
    # Messgrößen ihre Skala überschreiten. Diese Liste dient der späteren Prüfung der
    # Normierung.
    values, clipped = [], []
    for key in FIELDS:
        x, cap = nonnegative(raw[key]), nonnegative(limits[key])
        if not cap:
            raise ValueError("Ungültige Skalierung")
        # Für Ja/Nein-Angaben sind ausschließlich 0 und 1 erlaubt.
        if key.split(".")[1] in ("motor","walk","transition","request","switch_allowed"):
            if x not in (0,1) or cap != 1:
                raise ValueError("Ungültiges Binärfeld")
        # Beispiel: 40 m / 80 m = 0,5. Bei 21 Kfz und einer Grenze von 20 ergibt sich
        # 1,05. Wir merken uns den Feldnamen und begrenzen den Eingabewert auf 1.
        if x > cap:
            clipped.append(key)
        values.append(min(1., x/cap))
    # Im vereinfachten Zweiphasenmodell muss genau einer der drei Zustände aktiv sein.
    # Die Prüfung deckt keine einzelnen Signalgruppen oder Zwischenzeiten ab.
    if sum(raw["signal."+k] for k in ("motor","walk","transition")) != 1:
        raise ValueError("Genau ein Phasenzustand erforderlich")
    return tuple(values), tuple(clipped)

# 7. Ergebnis einer Entscheidung. frozen=True verhindert nachträgliches Überschreiben
# der Felder. allowed enthält zulässige Aktionen, effective die weiterzugebende Aktion
# und reason den Grund. (0,) bedeutet, dass nur Halten erlaubt ist.
@dataclass(frozen=True)
class Decision:
    allowed: tuple
    effective: int  # 0 halten/Übergang fortsetzen, 1 Wechsel anfordern
    reason: str

# 8. Aktionswunsch des Agenten prüfen. 0 bedeutet halten, 1 fordert einen Wechsel an.
# Die Funktion hat keine eigene Uhr und schaltet keine Ampel. Die Umgebung aktualisiert
# die Zeit, führt Übergänge aus und prüft die Anlagengrenzen.
def decide(action, *, phase, elapsed, regular_walk, can_switch,
           must_switch=False, extension=5):
    """elapsed: volle Sekunden seit Beginn der tatsächlichen Freigabe.
    can_switch und must_switch kommen vom externen Regelwerk.
    Bei motor umfasst can_switch auch die Prüfung der FG-Anforderung.
    Wechselwünsche während einer Sperre werden nicht gespeichert.
    """
    # Nach dem Stern im Funktionskopf müssen Parameter mit Namen übergeben werden.
    # regular_walk ist die reguläre Fußgängerfreigabe, extension das zusätzliche
    # Zeitbudget je Freigabe.
    action = index(action)
    if action not in (0,1) or phase not in ("motor","walk","transition"):
        raise ValueError("Ungültige Aktion oder Phase")
    if any(type(x) is not int or x < 0 for x in (elapsed, regular_walk, extension)) or not regular_walk:
        raise ValueError("Zeitangaben in vollen Sekunden prüfen")
    # Ein begonnener Übergang läuft weiter. Auch ein erneuter Wechselwunsch darf ihn
    # weder abbrechen noch neu starten.
    if phase == "transition":
        if must_switch:
            raise ValueError("Widerspruch während Übergang")
        return Decision((0,), 0, "transition")
    # Beispiel für 10 s reguläre Freigabe und 5 s Zusatzzeit: Bei t=0 bis 9 halten, bei
    # t=10 bis 14 jede Sekunde neu entscheiden, bei t=15 Wechsel anfordern. Die fünf
    # Sekunden gelten insgesamt und beginnen nicht bei jedem Aufruf von vorn.
    locked = phase == "walk" and elapsed < regular_walk
    limit = phase == "walk" and elapsed >= regular_walk + extension
    # Eine externe Wechselpflicht oder die Zeitgrenze hat Vorrang vor der
    # Agentenaktion. Bei einer gleichzeitigen Sperre wird der Konflikt gemeldet, damit
    # das Regelwerk geprüft werden kann.
    if must_switch or limit:
        if locked or not can_switch:
            raise ValueError("Zeitgrenze und Wechselsperre widersprechen sich")
        return Decision((1,), 1, "limit" if limit else "mandatory")
    # Bei einer Sperre wird der Wechselwunsch verworfen. Die nächste Sekunde erfordert
    # eine neue Entscheidung.
    if locked or not can_switch:
        return Decision((0,), 0, "locked")
    # Wenn beide Aktionen zulässig sind, übernehmen wir den Wunsch des Agenten
    # unverändert.
    return Decision((0,1), action, "agent")

# 9. Unabhängige Funktionstests mit erfundenen Daten. Jede Methode mit dem Präfix test_
# prüft einen bestimmten Teil des Moduls.
class Tests(unittest.TestCase):
    def walk(self, t, a=0, **kwargs):
        # 10 s sind ausschließlich ein synthetischer Testwert.
        return decide(a, phase="walk", elapsed=t, regular_walk=10,
                      can_switch=True, **kwargs)

    # Für drei Verlängerungsgrenzen beide Aktionen in jeder Sekunde bis zum
    # Grenzzeitpunkt prüfen.
    def test_window(self):
        for extra in (0, 5, 10):
            for t in range(10+extra+1):
                for a in (0,1):
                    actual = self.walk(t,a,extension=extra).effective
                    expected = 0 if t < 10 else 1 if t == 10+extra else a
                    self.assertEqual(actual,expected)

    # Während des Übergangs müssen beide Agentenaktionen zum Fortsetzen führen.
    def test_transition(self):
        for a in (0,1):
            self.assertEqual(decide(a, phase="transition",elapsed=3,
                regular_walk=10,can_switch=False).effective,0)

    # Kfz-Phase mit gesperrtem, vorgeschriebenem und freiwilligem Wechsel prüfen.
    def test_motor(self):
        for can, must, a, expected in [(False,False,1,0),(True,True,0,1),(True,False,0,0)]:
            self.assertEqual(decide(a,phase="motor",elapsed=20,regular_walk=10,
                can_switch=can,must_switch=must).effective,expected)

    # Erwarteter Fehler: Das Zeitbudget ist verbraucht, der Wechsel aber noch gesperrt.
    def test_conflict(self):
        with self.assertRaises(ValueError):
            decide(0,phase="walk",elapsed=15,regular_walk=10,can_switch=False)

    # Zwei der vier Busse liegen im Bereich. Der nächste liefert die ETA, der andere
    # die höchste Wartezeit. Zusätzlich Stillstand und einen leeren Zulauf prüfen.
    def test_bus(self):
        b = bus_features([(80,10,20),(40,5,0),(-1,5,0),(81,0,0)])
        self.assertEqual(b,dict(count=2,distance=40,speed=5,eta=8,max_wait=20))
        self.assertEqual(bus_features([(20,0,2)])["eta"],60)
        self.assertEqual(bus_features([])["count"],0)

    # Prüfen, ob alle 48 Positionen eindeutig sind, Distanzen richtig skaliert und
    # Überschreitungen aufgezeichnet werden.
    def test_observation(self):
        raw = dict.fromkeys(FIELDS,0)
        raw.update({"signal.motor":1,"car2.count":21,"bus1.distance":40,"bus1.count":1})
        values, clipped = encode(raw)
        self.assertEqual(len(set(FIELDS)),48)
        self.assertEqual(len(values),48)
        self.assertEqual(values[FIELDS.index("bus1.distance")],0.5)
        self.assertEqual(clipped,("car2.count",))
        self.assertTrue(all(0 <= v <= 1 for v in values))

    # Zuerst fehlt ein aktiver Phasenzustand. Danach wird bewusst eine ungültige
    # Geschwindigkeit eingespeist. Beide Fehler müssen erkannt werden.
    def test_invalid(self):
        raw = dict.fromkeys(FIELDS,0)
        with self.assertRaises(ValueError):
            encode(raw)
        raw["signal.walk"] = 1
        raw["car1.speed"] = math.nan
        with self.assertRaises(ValueError):
            encode(raw)

# 10. Nur beim direkten Start laufen die Tests. Beim Import in die spätere SUMO-
# Umgebung stehen lediglich die Definitionen bereit.
if __name__ == "__main__":
    unittest.main()
