# angepasst mithilfe OpenAI

import xml.etree.ElementTree as ET

from datetime import date, datetime, time, timedelta
from pathlib import Path


class HamburgSchedule:
    """Zeitabhaengige Signalprogrammauswahl anhand der LISA-Schaltuhr."""

    def __init__(self, xml_path):

        self.xml_path = Path(xml_path)

        root = ET.parse(self.xml_path).getroot()

        # XML-Namensraeume entfernen
        for element in root.iter():
            element.tag = element.tag.split("}")[-1]

        schaltuhr = root.find(".//Schaltuhr")

        if schaltuhr is None:
            raise RuntimeError("Keine Schaltuhr gefunden")

        self.tagesplaene = {}
        self.wochenplan = {}
        self.sondertage = []

        self._read_daily_plans(schaltuhr)
        self._read_weekly_plan(schaltuhr)
        self._read_special_days(schaltuhr)

    # Tagesplaene und Schaltzeiten auslesen
    def _read_daily_plans(self, schaltuhr):

        liste = schaltuhr.find("TagesplanListe")

        if liste is None:
            raise RuntimeError("Keine TagesplanListe gefunden")

        for plan in liste:

            name = plan.findtext("Bezeichnung")
            schaltzeiten = []

            for befehl in plan.findall("Befehl"):

                uhrzeit = time.fromisoformat(
                    befehl.findtext("Uhrzeit")
                )

                programm = int(
                    befehl.findtext("Programmwunsch/Programm")
                )

                schaltzeiten.append((uhrzeit, programm))

            self.tagesplaene[name] = sorted(schaltzeiten)

    # Zuordnung der Tagesplaene zu Wochentagen
    def _read_weekly_plan(self, schaltuhr):

        plan = schaltuhr.find(
            "WochenplanListe/StandardWochenplan"
        )

        if plan is None:
            raise RuntimeError("Kein StandardWochenplan gefunden")

        tage = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]

        for index, tag in enumerate(tage):

            name = plan.findtext(f"Tagesplan_{tag}")

            if name not in self.tagesplaene:
                raise RuntimeError(
                    f"Unbekannter Tagesplan: {name}"
                )

            self.wochenplan[index] = name

    # Sondertage aus der LISA-Schaltuhr auslesen
    def _read_special_days(self, schaltuhr):

        liste = schaltuhr.find("SondertagListe")

        if liste is None:
            return

        for eintrag in liste.findall("Sondertag"):

            name = eintrag.findtext("Name")
            tagesplan = eintrag.findtext("Tagesplan")

            prioritaet = int(
                eintrag.findtext("Prioritaet")
            )

            festes_datum = eintrag.findtext(
                "DatumOhneJahr"
            )

            offset = eintrag.findtext(
                "OffsetZuOstersonntag"
            )

            if tagesplan not in self.tagesplaene:
                raise RuntimeError(
                    f"Unbekannter Tagesplan: {tagesplan}"
                )

            if (festes_datum is None) == (offset is None):
                raise RuntimeError(
                    f"Ungueltige Datumsdefinition: {name}"
                )

            self.sondertage.append({
                "name": name,
                "tagesplan": tagesplan,
                "prioritaet": prioritaet,
                "festes_datum": festes_datum,
                "oster_offset": (
                    int(offset) if offset is not None
                    else None
                )
            })

    # Gregorianischer Osteralgorithmus
    @staticmethod
    def easter_sunday(jahr):

        a = jahr % 19
        b = jahr // 100
        c = jahr % 100
        d = b // 4
        e = b % 4
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i = c // 4
        k = c % 4

        l = (32 + 2 * e + 2 * i - h - k) % 7

        m = (a + 11 * h + 22 * l) // 451

        monat = (h + l - 7 * m + 114) // 31
        tag = (h + l - 7 * m + 114) % 31 + 1

        return date(jahr, monat, tag)

    # Sondertage fuer ein Kalenderjahr berechnen
    def get_special_days(self, jahr):

        ostern = self.easter_sunday(jahr)
        ergebnis = {}

        for sondertag in self.sondertage:

            if sondertag["festes_datum"] is not None:

                monat, tag = map(
                    int,
                    sondertag["festes_datum"][2:].split("-")
                )

                datum = date(jahr, monat, tag)

            else:

                datum = ostern + timedelta(
                    days=sondertag["oster_offset"]
                )

            ergebnis.setdefault(
                datum, []
            ).append(sondertag)

        return ergebnis

    # Tagesplan fuer ein Datum bestimmen
    def get_daily_plan(self, datum):

        if isinstance(datum, datetime):
            datum = datum.date()

        sondertage = self.get_special_days(
            datum.year
        ).get(datum, [])

        if sondertage:

            plaene = {
                s["tagesplan"] for s in sondertage
            }

            if len(plaene) != 1:
                raise RuntimeError(
                    f"Konkurrierende Sondertage: {datum}"
                )

            name = plaene.pop()

        else:

            name = self.wochenplan[datum.weekday()]

        return self.tagesplaene[name]

    # Signalprogrammwunsch fuer einen Zeitpunkt bestimmen
    def get_program(self, zeitpunkt):

        if not isinstance(zeitpunkt, datetime):
            raise TypeError("datetime erwartet")

        for tage_zurueck in range(8):

            datum = zeitpunkt.date() - timedelta(
                days=tage_zurueck
            )

            plan = self.get_daily_plan(datum)

            for uhrzeit, programm in reversed(plan):

                schaltzeit = datetime.combine(
                    datum, uhrzeit
                )

                if schaltzeit <= zeitpunkt:
                    return programm

        raise RuntimeError("Kein Signalprogramm gefunden")
