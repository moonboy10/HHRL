# HHRL – Einrichtung unter macOS (Apple Silicon)

## 1. Projektgrundlage

HHRL basiert auf dem LemgoRL-Projekt des Fraunhofer IOSB-INA.
Das Projekt wird im Rahmen einer Masterarbeit zur
RL-basierten Lichtsignalsteuerung an einem ausgewählten
Hamburger Knotenpunkt angepasst.

## 2. Getestete Softwareumgebung

Stand: 01.12.2026

| Komponente | Version |
|---|---|
| Hardware | Apple M1 |
| Betriebssystem | macOS |
| Python | 3.10.22 |
| SUMO | 1.27.1 |
| Java | 8 |
| Ray / RLlib | 2.9.3 |
| PyTorch | 2.2.2 |
| Gymnasium | 0.28.1 |
| NumPy | 1.26.4 |
| Pandas | 2.3.3 |
| PyArrow | 14.0.2 |
| OpenPyXL | 3.1.5 |

## 3. Python-Umgebung

```bash
conda create -n lemgo_modern python=3.10
conda activate lemgo_modern
python -m pip install -r requirements_mac_arm64.txt
```

Die Requirements-Datei dokumentiert die installierten
Python-Pakete der getesteten Umgebung.

## 4. SUMO

Verwendet wird SUMO 1.27.1 für macOS.

Nach Aktivierung der Conda-Umgebung müssen folgende
Umgebungsvariablen gesetzt werden:

```bash
export SUMO_HOME="/Library/Frameworks/EclipseSUMO.framework/Versions/1.27.1/EclipseSUMO/share/sumo"
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
```

## 5. Virtueller LISA+-Controller

Der OmlFgServer ist eine externe Softwarekomponente.
Die JAR-Datei ist aus lizenzrechtlichen Vorsichtsgründen
nicht Bestandteil dieses GitHub-Repositories und muss
separat bereitgestellt werden.

Erforderlicher Speicherort:

lisa_vissim_addon/59081/OmlFgServer.jar

Der Server wurde mit Java 8 (x86_64) unter Rosetta
auf einem Apple-M1-Rechner erfolgreich betrieben.

Java 25 führte beim getesteten Server zu einem
Fehler aufgrund fehlender JAXB-Klassen.

Serverstart aus dem HHRL-Hauptverzeichnis:

```bash
cd lisa_vissim_addon/59081

/Library/Java/JavaVirtualMachines/temurin-8.jdk/Contents/Home/bin/java \
-Xmx1024m -Xms512m -jar OmlFgServer.jar
```

Verwendete Ports:

- PDService: 59081
- VDService: 60081

Der Server muss vor dem PPO-Training gestartet werden.
Ein bereits laufender Server darf nicht erneut gestartet
werden.

## 6. Anpassungen gegenüber LemgoRL

- Migration auf Python 3.10.
- Migration auf Gymnasium.
- Anpassung der PPO-Schnittstelle an Ray 2.9.3.
- Verwendung von PyTorch als ML-Framework.
- Anpassung des LISA-Kommunikationsprotokolls von acht
  auf elf Steuerparameter.
- Filterung tatsächlich vorhandener E2-Flächendetektoren.
- Vereinheitlichung des Beobachtungsdatentyps auf float32.
- Eigenständiges PPO-Trainingsskript für macOS.

Die Entwicklung erfolgte unteranderem unter Verwendung von
KI-Unterstützung durch OpenAI ChatGPT.

## 7. PPO-Training

Nach Aktivierung der Python-Umgebung, Einrichtung der
SUMO-Umgebungsvariablen und Start des OmlFgServers kann
der technische Trainingslauf aus dem Hauptverzeichnis
gestartet werden:

```bash
python train_ppo.py
```

Das Skript verwendet eine einzelne Simulationsumgebung
und CPU-basiertes Training.

Die aktuelle Trainingskonfiguration dient ausschließlich
dem technischen Funktionsnachweis am Lemgoer
Referenzknotenpunkt OWL322.

## 8. Bisherige Testergebnisse

Erfolgreich durchgeführt:

- SUMO-TraCI-Kommunikation.
- Kommunikation mit dem virtuellen LISA+-Controller.
- Exemplarische Überprüfung von Mindestfreigabezeiten.
- Exemplarische Überprüfung von Zwischenzeiten.
- Integrierte SUMO-LISA+-Simulation.
- Gymnasium-Kompatibilitätsprüfung.
- PPO-Training mit 256 Simulationsinteraktionen.
- Stabilitätstest mit 768 Simulationsinteraktionen,
  drei Trainingsiterationen und drei abgeschlossenen
  Episoden.

## 9. Bekannte Einschränkungen

- PROJ-Warnmeldung: Cannot find proj.db.
- TraCI-Warnmeldung bei der erstmaligen Initialisierung.
- Veraltete interne Logging-Schnittstellen von Ray.
- Unbegrenzte Wertebereiche des Beobachtungsraums.
- Ursprüngliche main.py noch nicht vollständig getestet.
- Keine vollständige signaltechnische Sicherheitsvalidierung.
- Checkpoint-Speicherung und Wiederherstellung noch
  nicht getestet.
- Neuinstallation anhand dieser Dokumentation noch
  nicht separat verifiziert.

Die bisherigen Warnmeldungen verhinderten die
erfolgreichen PPO-Trainingsläufe nicht.

## 10. Weiterentwicklung

Der Lemgoer Knotenpunkt dient als technisches
Referenzsystem.

Die weitere Entwicklung konzentriert sich auf die
Übertragung der Architektur auf einen Hamburger
Knotenpunkt, dessen verkehrstechnische Modellierung,
die Anpassung des RL-Systems sowie die anschließende
wissenschaftliche Vergleichsstudie.