# Erstellt mithilfe von ChatGPT (OpenAI). Technische Tests ohne Training.
from unittest import TestCase
from unittest.mock import Mock
from tempfile import TemporaryDirectory
from pathlib import Path
from study_loss import StudyLoss, targets_from_file, MODES, make_study_env


class LossTest(TestCase):
    def setUp(self):
        self.c = c = Mock()
        self.t = 0
        c.simulation.getTime.side_effect = lambda: self.t
        c.simulation.getDeltaT.return_value = .1
        self.data = {'truck': 5.0}
        c.vehicle.getIDList.side_effect = lambda: list(self.data)
        c.vehicle.getTimeLoss.side_effect = self.data.__getitem__
        c.vehicle.getVehicleClass.side_effect = lambda v:v
        c.person.getIDList.return_value = ['a']
        c.person.getSpeed.return_value = .4
        self.meter = StudyLoss(c, {'a':.8})

    def test_modes(self):
        # Bestehender Lkw und drei neue Fahrzeuge, jeweils nur einmal zählen.
        self.data.update(truck=5.03, passenger=.01, bicycle=.02, bus=.07)
        self.t = .1
        result = self.meter(self.c)
        for k,v in dict(kfz=.04, bicycle=.02, bus=.07, pedestrian=.05).items():
            self.assertAlmostEqual(result[k],v)
        self.t = .2
        self.assertAlmostEqual(sum(self.meter(self.c).values()),.05)

    def test_departure(self):
        self.data.clear()
        self.c.person.getIDList.return_value = []
        self.t = .1
        self.assertEqual(self.meter(self.c),dict.fromkeys(MODES,0))

    def test_clock(self):
        with self.assertRaises(ValueError):
            self.meter(self.c)
        self.t = .2
        with self.assertRaises(ValueError):
            self.meter(self.c)

    def test_speed(self):
        for i,v in enumerate((0,.8,1.2),1):
            self.t = i*.1
            self.c.person.getSpeed.return_value = v
            self.assertAlmostEqual(self.meter(self.c)['pedestrian'],.1 if i==1 else 0)

    def test_missing_speed(self):
        with TemporaryDirectory() as d:
            f = Path(d)/'fg.xml'
            f.write_text('<routes><person id="p"><walk/></person></routes>')
            with self.assertRaises(ValueError):
                targets_from_file(f)

    def test_env_reward(self):
        # Nur die TraCI-Verbindung ist künstlich. Lokal wird StudyReward benutzt.
        from test_study_env import connection
        with TemporaryDirectory() as d:
            f = Path(d)/'test_fg_v2.rou.xml'
            f.write_text('<routes><person id="hin"><walk speed="1"/></person>'
                         '<person id="weg"><walk speed="1"/></person></routes>')
            c = connection(42)
            c.vehicle.getIDList.return_value = ['bus','lkw']
            c.vehicle.getVehicleClass.side_effect = lambda v:'bus' if v=='bus' else 'truck'
            c.person.getSpeed.return_value = .5
            c.vehicle.getTimeLoss.side_effect = lambda v: c.tick*.02
            env = make_study_env(lambda seed:c,d,scenario='C0',program=26,horizon=1,
                        demand_counts=dict(kfz=1,bus=1,bicycle=0,pedestrian=2))
            self.addCleanup(env.close)
            env.reset(seed=42)
            _,score,_,cut,info = env.step(0)
            self.assertTrue(cut)
            self.assertAlmostEqual(info['losses']['pedestrian'],1.)
            # C0 gewichtet alle vier Gruppen mit je 0,25.
            self.assertAlmostEqual(score,-.25*(.2+.2+.5))
