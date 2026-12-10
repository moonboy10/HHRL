# angepasst mithilfe OpenAI

import re
import urllib.request
import xml.etree.ElementTree as ET

from pathlib import Path
from xml.sax.saxutils import escape


class HamburgConnection:
    """Kommunikation mit dem virtuellen Hamburger LISA-Steuergeraet."""

    NAMESPACE = "http://www.schlothauer.de/omtc/services"

    SIGNAL_MAP = {
        3: "r",
        12: "y",
        15: "u",
        48: "G"
    }

    def __init__(
        self,
        data_dir,
        signal_program=1,
        host="localhost",
        port=59081,
        z_nr=1,
        f_nr=28768
    ):
        self.data_dir = Path(data_dir).resolve()
        self.signal_program = signal_program
        self.host = host
        self.base_url = f"http://{host}:{port}"

        self.z_nr = z_nr
        self.f_nr = f_nr

        self.task_id = None
        self.sim_time = None

        # angepasst mithilfe OpenAI
        self.actual_signal_program = None
        self.cycle_second = None

    # XML-Nachricht an den OmlFgServer senden
    def _request(self, endpoint, body):

        request = urllib.request.Request(
            self.base_url + endpoint,
            data=body.encode("utf-8"),
            headers={
                "Content-Type": "text/xml;charset=utf-8"
            }
        )

        with urllib.request.urlopen(
            request, timeout=20
        ) as response:
            return ET.fromstring(response.read())

    # Kennung des virtuellen Steuergeraets
    def _controller_id(self):

        return (
            "<StgKennung>"
            f"<ZNr>{self.z_nr}</ZNr>"
            f"<FNr>{self.f_nr}</FNr>"
            "</StgKennung>"
        )

    # Datenverzeichnis beim Server anmelden
    def set_data_dir(self):

        if not self.data_dir.is_dir():
            raise FileNotFoundError(self.data_dir)

        body = (
            f'<SetDataDirRequest xmlns="{self.NAMESPACE}">'
            f"<Value>{escape(str(self.data_dir))}</Value>"
            "</SetDataDirRequest>"
        )

        response = self._request(
            "/services/DDService/setDataDir", body
        )

        if response.tag.split("}")[-1].lower() != "setdatadirresponse":
            raise RuntimeError("Datenverzeichnis nicht bestaetigt")

    # Vorhandene Kommunikationstasks abfragen
    def get_task_ids(self):

        body = (
            f'<GetTaskListRequest xmlns="{self.NAMESPACE}">'
            "<Detail>true</Detail>"
            + self._controller_id()
            + "</GetTaskListRequest>"
        )

        response = self._request(
            "/services/PDService/getTaskList", body
        )

        if response.tag.split("}")[-1] != "GetTaskListResponse":
            raise RuntimeError("Taskliste nicht bestaetigt")

        return [
            int(e.text)
            for e in response.iter()
            if e.tag.split("}")[-1] == "ID"
        ]

    # Neuen Kommunikationstask erstellen
    def create_task(self):

        if self.get_task_ids():
            raise RuntimeError(
                "Es existiert bereits ein Kommunikationstask"
            )

        message_types = [
            "MeldungType",
            "WunschVektorType",
            "DetFlType",
            "OevTelegrammType",
            "APWertZustType",
            "IstvektorProjType"
        ]

        elements = "".join(
            "<TaskElement>"
            f"<MessageType>{m}</MessageType>"
            "</TaskElement>"
            for m in message_types
        )

        body = (
            f'<SetTaskRequest xmlns="{self.NAMESPACE}">'
            "<ID>0</ID>"
            + self._controller_id()
            + "<Callback>"
            f"<URL>{self.host}:9010</URL>"
            "</Callback>"
            "<Cycle>"
            "<IntervallSec>60</IntervallSec>"
            "</Cycle>"
            + elements
            + "</SetTaskRequest>"
        )

        response = self._request(
            "/services/PDService/setTask", body
        )

        if response.tag.split("}")[-1] != "SetTaskResponse":
            raise RuntimeError("Task nicht bestaetigt")

        for e in response.iter():
            if e.tag.split("}")[-1] == "ID":
                self.task_id = int(e.text)
                return self.task_id

        raise RuntimeError("Keine Task-ID erhalten")

    # Steuerungsnachricht senden und Signalwerte auslesen
    def _put_message(self, t, message_type, detectors=""):

        if self.task_id is None:
            raise RuntimeError("Kein Kommunikationstask vorhanden")

        options = (
            f"5;0;0;0;1;{self.signal_program};1;2;2;2;2"
        )

        msg = (
            f"{self.task_id} {t} 1 0:{t}"
            f'{{"{message_type}"}}'
            f"{{{options}}}"
            f"{{{detectors}}}"
            "{}"
            f"{{{t}}}"
            "{}"
        )

        body = (
            f'<Message xmlns="{self.NAMESPACE}">'
            f"<Msg>{escape(msg)}</Msg>"
            "</Message>"
        )

        response = self._request(
            "/services/PDCallback/putMessage", body
        )

        if response.tag.split("}")[-1] != "putMessageResponse":
            raise RuntimeError("Unerwarteter Antworttyp")

        text = (response.text or "").strip()

        fields = re.findall(r"\{([^{}]*)\}", text)

        if len(fields) != 6:
            raise RuntimeError("Unerwartete Antwortstruktur")

        response_time = int(text.split(":", 1)[0])

        if response_time != t:
            raise RuntimeError("Abweichende Steuerungszeit")

        signals = tuple(
            map(int, fields[2].split("/"))
        )

        if len(signals) != 5:
            raise RuntimeError("Unerwartete Signalgruppenanzahl")

        # angepasst mithilfe OpenAI
        # Rueckgemeldetes Signalprogramm und Umlaufsekunde
        self.actual_signal_program = int(
            fields[1].split(";")[3]
        )

        self.cycle_second = float(fields[0])

        self.sim_time = t

        return signals

    # Virtuelles Steuergeraet initialisieren
    def initialize(self):

        self.set_data_dir()
        self.create_task()

        return self._put_message(0, "Init")

    # Eine weitere Steuerungssekunde ausfuehren
    def step(self, detectors=""):

        if self.sim_time is None:
            raise RuntimeError("Steuergeraet nicht initialisiert")

        return self._put_message(
            self.sim_time + 1,
            "Run",
            detectors
        )

    # angepasst mithilfe OpenAI
    # Eigenen Kommunikationstask freigeben
    def close(self):

        if self.task_id is None:
            return

        body = (
            f'<RemoveTaskRequest xmlns="{self.NAMESPACE}">'
            f"<ID>{self.task_id}</ID>"
            "</RemoveTaskRequest>"
        )

        response = self._request(
            "/services/PDService/removeTask",
            body
        )

        if response.tag.split("}")[-1] != "RemoveTaskResponse":
            raise RuntimeError("Unerwarteter Antworttyp")

        value = response.find(f"{{{self.NAMESPACE}}}Value")

        if value is None or value.text != "true":
            raise RuntimeError("Task-Freigabe fehlgeschlagen")

        if self.task_id in self.get_task_ids():
            raise RuntimeError("Task weiterhin vorhanden")

        print("LISA-Task freigegeben:", self.task_id)

        self.task_id = None
        self.sim_time = None

        # angepasst mithilfe OpenAI
        self.actual_signal_program = None
        self.cycle_second = None

    # LISA-Signalzustand in SUMO-Signalvektor uebersetzen
    def to_sumo(self, signals):

        if len(signals) != 5:
            raise RuntimeError("Ungueltige Signalgruppenanzahl")

        # K1, K2 und F3 entsprechen den SUMO-Indizes 0, 1, 2
        try:
            state = "".join(
                self.SIGNAL_MAP[value]
                for value in signals[:3]
            )

        except KeyError:
            raise RuntimeError(
                "Signalzustand noch nicht fuer SUMO freigegeben"
            ) from None

        # Gleichzeitige konfliktierende Gruenfreigabe pruefen
        if state[2] == "G" and "G" in state[:2]:
            raise RuntimeError(
                "Konfliktierende Gruenfreigabe"
            )

        return state
