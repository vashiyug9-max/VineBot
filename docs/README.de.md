# VineBot: Navigation mit einer handgezeichneten Karte

[English version](../README.md)

VineBot ist ein Kettenroboter, der sich in einem Raum nur mit dem **Foto einer handgezeichneten Skizze** zurechtfindet.
Eine genaue Karte muss vorher nicht aufgenommen werden.

[![Simulation: Der Roboter findet seine Position und fährt zum Ziel](images/demo.gif)](images/demo.mp4)

*Simulation, 5-fache Geschwindigkeit. Grün: wahre Position, Rot: geschätzte Position.*

## Das Wichtigste in Kürze

- **Lokalisierung:** Der Roboter vergleicht seine LiDAR-Daten mit der Skizze und findet so seine Startposition.
- **Hinderniserkennung:** Ein neuronales Netz verbindet vier Kameras, LiDAR und Tiefenbild.
- **Pfadplanung:** Ein A*-Planer berechnet den Weg und berücksichtigt dabei die Größe des Roboters.
- **Bediener:** Autonome Fahrten müssen standardmäßig von einer Person freigegeben werden.

**Technik:** ROS 2 Humble, Python, PyTorch, OpenCV, Habitat-Simulator, Livox Mid-360, RealSense D455, Roboteq

## Ergebnisse

| Test | Ergebnis |
|---|---|
| Navigation in der Simulation | 6 von 6 Zielen erreicht, keine Kollision |
| Mittlerer Positionsfehler während der Fahrt (Simulation) | 0,65 m |
| Startposition mit Kompass (Simulation, 60 zufällige Positionen) | 95 % richtig, 5 % unsicher, 0 falsch |
| Echter Roboter | Ziele im Labor in mehreren Fahrten erreicht, Genauigkeit noch nicht gemessen |

## Mein Beitrag

Ich bin Yug Vashi. Das Projekt ist eine Teamarbeit von fünf Studierenden und läuft seit April 2026.

- **Simulation:** Verbindung zwischen dem Habitat-Simulator und ROS 2
- **Pfadplanung:** erster A*-Planer und Umrechnung des Pfads in Fahrbefehle
- **Lokalisierung:** Bestimmung der Startposition ohne Vorgabe, Partikelfilter gemeinsam im Team
- **Integration und Test:** erste lauffähige Version des zentralen ROS-2-Knotens und ein Testprogramm, das jede Stufe
  einzeln prüft
- **Fehlersuche:** zum Beispiel unterschiedliche Koordinatensysteme, fehlende Transformationen und falsche Karten

Die genaue Aufteilung, auch der gemeinsamen Arbeiten, steht in der
[englischen Version](../README.md#my-contribution).
