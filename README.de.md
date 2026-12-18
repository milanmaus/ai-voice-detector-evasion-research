# VAI · Forschung zur Umgehung von KI-Stimmendetektoren

[English](README.md) · [Demo starten](#demo-starten) · [Versuchsaufbau](#versuchsaufbau) · [![Tests](https://github.com/milanmaus/ai-voice-detector-evasion-research/actions/workflows/test.yml/badge.svg)](https://github.com/milanmaus/ai-voice-detector-evasion-research/actions/workflows/test.yml)

**Wann erkennt ein Detektor eine KI-Stimme im Original, stuft aber eine bearbeitete Kopie derselben Aufnahme als menschlich ein?** Diesen Wechsel der Entscheidung bezeichnen wir hier als *Umgehung* (engl. *detector evasion*). Wir untersuchen, auf welche Hinweise sich das System verlässt und wie es mehr KI-Stimmen erkennen kann, ohne häufiger Fehlalarm zu schlagen.

VAI ist eine Python-Testsuite für kontrollierte Offline-Versuche. Sie erzeugt Vergleichspaare aus Original und bearbeiteter Kopie. Ein separater Detektor liefert die Bewertungen. **Forschungsstand** · Die bisherigen Messungen zeigen Veränderungen des Audiosignals. Eine erfolgreiche Umgehung eines konkreten Detektors haben wir bisher nicht nachgewiesen.

Die [Forschungslizenz](LICENSE) erlaubt lokale, nichtkommerzielle Tests. Nutze nur Aufnahmen und Systeme, für die du eine Erlaubnis hast. Gib dich nicht als andere Person aus und nutze VAI weder für Betrug noch zur Umgehung von Zugangskontrollen. [Sicherheitslücken vertraulich melden](SECURITY.md).

## Was passiert in 230 Millisekunden?

Die [Demo](demo.py) erzeugt neun Vokallaute. Zwischen dem dritten und vierten Laut beträgt jeder Abtastwert für 230 Millisekunden exakt null. Der hervorgehobene Bereich zeigt dieselbe Pause nach der Verarbeitung in den drei Modi.

![Signalpegel im Zeitverlauf. Im Original herrscht Stille. In A und B klingt der Vokal nach. In C ist Hintergrundrauschen mit kurzen Aussetzern zu sehen.](docs/pause.svg)

In A und B klingt der vorherige Vokal in die Pause hinein. In C sieht man einen Rauschpegel mit kurzen Aussetzern. Die Zahlen rechts geben den Effektivwert des Signals über die gesamte Pause in Dezibel relativ zur digitalen Vollaussteuerung an. Ob ein bestimmter Detektor diesen Teil der Aufnahme für seine Entscheidung nutzt, muss ein eigener Versuch zeigen.

<details>
<summary>Messmethode und Reproduktion</summary>

Führe nach der [Installation](#demo-starten) diese Befehle im Projektverzeichnis ohne lokale Impulsantworten aus. Falls du die mitgelieferte Demo bereits im Browser gespeichert hast, überspringe die erste Zeile.

```sh
python demo.py
for mode in A B C; do
  python augment_speech.py --input demo.wav --output "outputs/$mode.wav" --mode "$mode" --seed 42
done
```

Alle vier WAV-Dateien enthalten je 96.000 Mono-Abtastwerte bei 24 kHz. Die Kurven zeigen den Effektivwert (RMS) je 5 ms. Die Darstellung endet unten bei −90 dBFS. Der Wert rechts beruht auf allen Abtastwerten von 1,22 s bis ausschließlich 1,45 s, einschließlich der Nullen. Digitale Stille entspricht −∞ dBFS.

```python
import numpy as np
import soundfile as sf

for path in ["demo.wav", "outputs/A.wav", "outputs/B.wav", "outputs/C.wav"]:
    audio, rate = sf.read(path)
    pause = audio[round(1.22 * rate):round(1.45 * rate)]
    rms = np.sqrt(np.mean(pause ** 2))
    dbfs = 20 * np.log10(rms) if rms else -np.inf
    print(f"{path}  {dbfs:.1f} dBFS")
```

Für die Grafik haben wir die Standardeinstellungen verwendet, mit Seed 42, synthetischer Raumimpulsantwort, fast-mp3-augment 0.2.0 und SoundFile 0.14.0 mit libsndfile 1.2.2 (Ogg Vorbis). Die Vokale veranschaulichen die Signalverarbeitung. Um einen Detektor zu bewerten, brauchen wir menschliche und generierte Sprachaufnahmen mit bekannter Herkunft.

</details>

## Wie ein Detektor entscheidet

Ein Spracherkennungssystem ermittelt, was gesagt wurde. Ein Audio-Deepfake-Detektor schätzt, ob die Stimme von einem Menschen stammt oder von einem Modell erzeugt oder umgewandelt wurde.

1. **Schall in Merkmale übersetzen.** Klassische Verfahren zerlegen Sprache in kurze Zeitfenster. Koeffizienten wie LFCC oder CQCC beschreiben, wie sich die Energie auf die Frequenzen verteilt. Zu den [Referenzsystemen von ASVspoof 2021](https://www.isca-archive.org/asvspoof_2021/yamagishi21_asvspoof.pdf) gehören getrennte statistische Modelle für menschliche und synthetische Sprache. Ein Vergleich zeigt, zu welchem Modell die Aufnahme besser passt.
2. **Hinweise zusammenführen.** Neuronale Detektoren können Merkmale direkt aus der Wellenform lernen. [AASIST](https://arxiv.org/abs/2110.01200) verknüpft Muster aus verschiedenen Frequenzbändern und Zeitabschnitten. Andere Ansätze trainieren ein vortrainiertes Sprachmodell wie [wav2vec 2.0](https://www.isca-archive.org/odyssey_2022/tak22_odyssey.html) für die Erkennung synthetischer Sprache weiter.
3. **Den Wert mit einer Schwelle vergleichen.** Nehmen wir an, ein höherer Wert spricht für synthetische Sprache. Erkennt das System eine KI-Aufnahme zuerst korrekt und liegt ihr Wert nach der Verarbeitung unter derselben Schwelle, ist sie ein **neuer falsch negativer Fall**. Eine bereits vorher übersehene Aufnahme zählt hier nicht mit. Ein Wert von 0,8 bedeutet nur dann eine Wahrscheinlichkeit von 80 %, wenn das System entsprechend kalibriert ist.

## Wie KI-Stimmen unerkannt bleiben können

Stammen menschliche Beispiele im Training überwiegend aus Telefonaten und synthetische Beispiele direkt aus einem Sprachgenerator, kann ein Detektor die Kanalqualität als Hinweis auf die Herkunft lernen. Bei einer übertragenen KI-Stimme kann genau dieser Zusammenhang in die Irre führen.

[Müller und Kollegen](https://www.isca-archive.org/asvspoof_2021/muller21_asvspoof.html) zeigten an einem ASVspoof-Datensatz, dass schon die Dauer der Stille am Anfang einer Aufnahme erstaunlich viel über die zugewiesene Klasse verriet. Die Studie untersuchte die **Dauer der Stille am Anfang**. Unser Beispiel misst den **Pegel zwischen zwei Vokalen**.

Jeder [Modus der Suite](augment_speech.py) untersucht eine andere mögliche Fehlerquelle. [Vergleichende Forschung zur Robustheit](https://arxiv.org/abs/2503.17577) zeigt, dass verschiedene Detektoren unterschiedlich auf Störungen reagieren.

| Modus | Was VAI verändert | Welche Frage sich damit prüfen lässt |
| --- | --- | --- |
| **A · Room** | Raumimpulsantwort → MP3 → spektrales Gate | Hall verteilt Energie über die Zeit. Das Gate schwächt leise Frequenzanteile ab. Hängt die Entscheidung von feinen Details ab, die dabei verloren gehen? |
| **B · Codec** | Synthetischer Hall → verlustbehaftete Kodierung und Dekodierung | Der Codec verändert die spektralen Details. Folgt die Bewertung dem Übertragungskanal, obwohl die Stimme gleich bleibt? |
| **C · Channel** | Raumgeräusch → rosa Rauschen in aktiven Abschnitten → kurze Aussetzer | Rauschen verändert leise Passagen. Aussetzer unterbrechen zeitliche Muster. Wertet das Modell fehlende Hinweise auf Synthese fälschlich als Beleg für eine menschliche Stimme? |

Ein Wechsel der Entscheidung zeigt zunächst nur einen Effekt der **gesamten Verarbeitungskette**. Um ihn einem einzelnen Schritt zuzuordnen, braucht es einen Kontrollversuch. Setzt man beispielsweise in C die Paketverlustrate auf null, bleiben beide Rauschquellen aktiv.

## Versuchsaufbau

1. **Vergleichspaare bilden.** Nutze Aufnahmen mit bekannter Herkunft und entsprechender Nutzungserlaubnis. Unterscheide menschliche Sprache, Sprachsynthese aus Text und Stimmumwandlung. Vergib pro Original eine feste ID. Halte alle Varianten eines Originals im selben Datensatzteil. Reserviere bisher unbekannte Sprecher und Generatoren für den Abschlusstest.
2. **Bedingungen vorab festlegen.** Wähle die Schwelle anhand separater Entwicklungsdaten. Lege Modell, Vorverarbeitung, Testbedingungen und Seeds vor der Auswertung fest. Verwende eine unveränderte Mono-PCM-Referenz und behandle beide Klassen gleich. Behalte alle Durchläufe.
3. **Jedes Paar auswerten.** Protokolliere ID, Herkunft, Modellversion, Schwelle, Modus, Einstellungen, Seed, Codec und beide Bewertungen. Zähle unlesbare Dateien und Fälle ohne Entscheidung separat. Prüfe, ob die Wörter verständlich bleiben.
4. **Beide Fehlerrichtungen berichten.** Vergleiche je Bedingung den Anteil übersehener KI-Aufnahmen und den Anteil fälschlich markierter menschlicher Aufnahmen mit den Originalen. Gib Fallzahlen an und berücksichtige bei der Unsicherheit, dass mehrere Varianten derselben Aufnahme zusammengehören.

**Umgehungsrate.** Ausgangspunkt sind alle synthetischen Originale, die das System korrekt erkannt hat. Welchen Anteil ihrer bearbeiteten Kopien stuft der Detektor bei unveränderter Schwelle ausdrücklich als menschlich ein? Ein gesunkener Wert allein, ein Lesefehler oder eine ausbleibende Entscheidung zählen dabei nicht als Umgehung.

**Fiktives Rechenbeispiel.** Von 100 synthetischen Aufnahmen erkennt ein Detektor anfangs 90. Nach der Verarbeitung übersieht er neun davon. Gleichzeitig erkennt er vier der zuvor übersehenen Aufnahmen. Die Umgehungsrate in diesem Beispiel beträgt **9/90 = 10 %**. Die gesamte Fehlerquote bei synthetischen Aufnahmen steigt von **10 % auf 15 %**. Wer nur die Differenz betrachtet, übersieht die vier Wechsel in die Gegenrichtung.

## Wie sich Detektoren verbessern lassen

| Beobachtung | Änderung zum Testen | Erfolgskontrolle |
| --- | --- | --- |
| Der Kanal beeinflusst beide Klassen stark. | Codecs, Räume und Geräuschpegel im Training gleichmäßig über beide Klassen verteilen. | Ganze Codec-Familien und Räume für den Test zurückhalten. Beide Fehlerquoten auch auf sauberen Aufnahmen prüfen. |
| Pausen oder Aufnahmegrenzen dominieren das Ergebnis. | Stille am Anfang und Ende zwischen den Klassen angleichen. Ganze Aufnahmen, reine Sprachabschnitte und reine Pausen getrennt auswerten. | Prüfen, ob Pausen allein weniger über die Klasse verraten und die Erkennung bei unbekannten Sprechern stabil bleibt. |
| Die Entscheidung kippt bei gut verständlichen Kopien derselben Äußerung. | Das Modell mit Paaren aus Original und Kopie derselben Klasse trainieren. Große Unterschiede zwischen ihren Bewertungen zusätzlich im Training bestrafen. | Auf unbekannten Kanälen und Generatoren mit gewöhnlicher Datenaugmentation vergleichen. Prüfen, ob das Modell neue Syntheseverfahren weiterhin erkennt. |
| Wenige fehlende Zeitfenster entscheiden über das Ergebnis. | Mehrere Sprachabschnitte bewerten und bei zu wenig verwertbarer Sprache eine Prüfung vorsehen. | Neben den Fehlerquoten angeben, bei welchem Anteil das Modell überhaupt entscheidet. |
| Die Werte beider Klassen verschieben sich, bleiben aber gut trennbar. | Auf repräsentativen Entwicklungsdaten neu kalibrieren und danach die Schwelle festhalten. | Bei gleicher zulässiger Fehlalarmrate auf unangetasteten Testdaten die übersehenen Fälle vergleichen. |

## Demo starten

Python 3.11 oder 3.12 genügt. Die Standardinstallation läuft auf der CPU.

```sh
git clone https://github.com/milanmaus/ai-voice-detector-evasion-research.git
cd ai-voice-detector-evasion-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python serve_ui.py
```

Unter Windows erstellst du die Umgebung mit `py -3.11 -m venv .venv` und aktivierst sie in PowerShell mit `.venv\Scripts\Activate.ps1`.

Öffne [127.0.0.1:8000](http://127.0.0.1:8000), wähle einen Modus und klicke auf **Run augmentation**. Starte das Original und wechsle während der Wiedergabe zur bearbeiteten Spur. Sie setzt an derselben Stelle ein. Speichere die WAV-Datei oder kopiere den erzeugten Terminalbefehl. Für die lokale Nutzung bleibt der Server auf der voreingestellten Loopback-Adresse.

![Original und bearbeitete Wellenform mit Einstellungen und zugehörigem Terminalbefehl](docs/workspace.png)

- **Audio.** PCM-WAV eignet sich als Eingabe. Weitere Formate hängen von den installierten Decodern ab. VAI mittelt die Kanäle zu Mono und schreibt eine 16-Bit-PCM-WAV mit gleicher Abtastrate und Anzahl an Abtastwerten. Codecs können Laute innerhalb der Aufnahme zeitlich verschieben.
- **Wiederholbarkeit.** Der Seed steht im Terminalprotokoll und im Dateinamen des Downloads. Halte Quelle, Bibliotheksversionen, Einstellungen und Codec konstant. Modus A sucht in `impulse_responses/` oder unter `--ir-dir` und erzeugt bei Bedarf eine synthetische Impulsantwort. Die [Dokumentation zu Modus B](MODE_B.md) erklärt die Codec-Auswahl.
- **Entwicklung.** `python augment_speech.py --help` listet alle Optionen auf. `python -m unittest discover -s tests -v` startet die Audio- und HTTP-Tests. Die [Weboberfläche](web/) benötigt keinen Build-Schritt. Verwende für Fehlerberichte die synthetische Demo. Entferne persönliche Daten aus Befehlen und Protokollen und gib Seed und Codec-Backend an.
