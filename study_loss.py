# Dieses Modul wurde mithilfe von ChatGPT (OpenAI) erstellt.
"""Verlustzeiten für die progressive SUMO-Studie. Kein Training oder Serverstart."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

MODES = ('bus', 'kfz', 'pedestrian', 'bicycle')


def targets_from_file(path):
    """Die individuelle Vorgabe steht bei run_study.py direkt im walk-Element."""
    targets = {}
    for person in ET.parse(path).getroot().findall('person'):
        key = person.attrib['id']
        walks = person.findall('walk')
        if key in targets or len(walks) != 1 or 'speed' not in walks[0].attrib:
            raise ValueError(f'{key}: eine eindeutige Gehetappe mit speed erforderlich')
        speed = float(walks[0].attrib['speed'])
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError(f'{key}: ungültige Gehgeschwindigkeit')
        targets[key] = speed
    return targets


class StudyLoss:
    """Pro Episode neu erstellen und einmal nach jedem simulationStep aufrufen."""
    def __init__(self, c, targets):
        self.connection = c
        self.targets = targets
        self.time = c.simulation.getTime()
        self.dt = c.simulation.getDeltaT()
        # Bereits vor Messbeginn angesammelte Verluste bleiben außen vor.
        self.last = {v: c.vehicle.getTimeLoss(v) for v in c.vehicle.getIDList()}

    def __call__(self, c):
        now = c.simulation.getTime()
        if c is not self.connection or abs(now-self.time-self.dt) > 1e-7:
            raise ValueError('Verbindung oder Schrittfolge prüfen')
        losses = dict.fromkeys(MODES, 0.0)
        current = {}
        for v in c.vehicle.getIDList():
            cls = c.vehicle.getVehicleClass(v)
            if cls == 'bus' or c.vehicle.getTypeID(v) == 'study_bus111':
                mode = 'bus'
            elif cls == 'bicycle':
                mode = 'bicycle'
            elif cls in ('passenger', 'truck', 'trailer', 'delivery'):
                mode = 'kfz'
            else:
                raise ValueError(f'Unbekannte Fahrzeugklasse {cls}')
            # SUMO liefert einen Zähler seit Fahrtbeginn. Nur der Zuwachs zählt.
            total = c.vehicle.getTimeLoss(v)
            delta = total - self.last.get(v, 0.0)
            if not math.isfinite(delta) or delta < -1e-7:
                raise ValueError(f'{v}: ungültiger Verlustzeitzähler')
            losses[mode] += max(0.0, delta)
            current[v] = total

        for p in c.person.getIDList():
            target = self.targets[p]
            speed = c.person.getSpeed(p)
            if not math.isfinite(speed) or speed < 0 or not math.isfinite(target) or target <= 0:
                raise ValueError(f'{p}: Geschwindigkeit prüfen')
            # Näherung je Zeitschritt. Bei Stillstand zählt der volle Schritt.
            losses['pedestrian'] += self.dt * max(0.0, 1.0-speed/target)

        # Nach dem Verlassen fehlt der letzte Zählerstand eventuell in TraCI.
        # Keine hypothetischen Zusatzverluste für bereits entfernte IDs ansetzen.
        self.last = current
        self.time = now
        return losses


def make_study_env(make_connection, folder, *, scenario, demand_counts, program,
                   horizon, extension=0, request_limit=None):
    """Verbindet StudyEnv mit StudyReward. Nachfrage und Messfenster müssen passen.
    folder enthält die mit dem BASt-Profil erzeugte test_fg_v2.rou.xml.
    Die Verbindung muss pro reset neu gestartet werden.
    """
    from study_env import StudyEnv
    from study_reward import StudyReward
    targets = targets_from_file(Path(folder)/'test_fg_v2.rou.xml')
    reward = StudyReward(scenario, demand_counts)
    # StudyEnv sammelt zehn Einzelschritte, erst danach gewichtet StudyReward.
    return StudyEnv(make_connection, lambda c: StudyLoss(c, targets), reward,
                    program=program, horizon=horizon, extension=extension,
                    request_limit=request_limit)
