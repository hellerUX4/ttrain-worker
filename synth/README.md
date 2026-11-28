# Synthtrain-Worker

Synthtrain verwendet einen eigenen RunPod-Serverless-Endpunkt. Der bestehende TTrain-Worker bewertet weiterhin die Ja/Nein-Vorschläge.

## Verbindung herstellen

Das Worker-Image auf einem Linux-Container-Builder erstellen und in eine Registry hochladen, auf die RunPod Zugriff hat. Die Befehle laufen aus dem TTrain-Hauptordner.

```sh
docker build -t REGISTRY/ACCOUNT/ttrain-synth:1 runpod/synth
docker push REGISTRY/ACCOUNT/ttrain-synth:1
```

Für einen ersten Test mit FLUX eine RTX 4090 und einen Worker auf Abruf verwenden. Das Training nutzt BF16, für FLUX zusätzlich FP8. Eine Container-Disk von 50 GB bietet Platz für das Modell, das entpackte Trainingspaket und temporäre Dateien. Die Basismodelle werden beim ersten Auftrag geladen. Ein persistenter Hugging-Face-Cache ist optional. Die Ausführungszeit des Endpunkts sollte für LoRA-Training mindestens zwei Stunden betragen. TTrain erlaubt einem Auftrag bis zu vier Stunden, wenn der Endpunkt das zulässt.

In **Synthtrain → RunPod-Verbindung** die ID des neuen Endpunkts eintragen. RunPod-Schlüssel und R2-Bucket kommen aus der vorhandenen TTrain-Konfiguration. Bei einem Zugriffsschutz auf Modellgewichte kann der Worker über seine RunPod-Umgebungsvariablen einen `HF_TOKEN` erhalten.

## Datenweg

TTrain kopiert bestätigte Ja-Bilder in ein lokales ZIP. Jedes Bild wird vollständig und proportional in ein Quadrat mit der gewählten Trainingsauflösung eingepasst. TTrain füllt die freien Flächen mit neutralem Grau auf und speichert eine JPEG-Kopie. Alle Modelle erhalten das vorbereitete Quadrat in Zielauflösung. Die Originaldateien bleiben unverändert.

Das Eingabepaket und die Ergebnisse liegen während des Auftrags in R2. RunPod erhält zeitlich begrenzte URLs für den Download und Upload einzelner Objekte. Nach dem lokalen Speichern räumt TTrain die temporären Übertragungsdateien auf. Trainierte Adapter und erzeugte PNGs werden unter `data/_synth/` abgelegt. Bei einem abgebrochenen Ergebnisdownload kann TTrain den Download erneut versuchen.

## Erweiterte LoRA-Einstellungen

Alle Basismodelle unterstützen einen LoRA-Rang von 4, 8, 16, 32 oder 64 und eine einstellbare Lernrate. FLUX.2 [klein] Base 4B hat fünf Doppelstrom- und 20 Einzelstrom-Blöcke, die für LoRA einzeln ausgewählt werden können. SDXL, Lustify XL und Stable Diffusion 1.5 können zusätzlich LoRA-Gewichte für ihre Textencoder trainieren. Die gewählten Parameter bleiben im lokalen Trainingsverlauf erhalten.

Lustify XL v7 kann im Tab „Bilder erstellen“ zusätzlich ohne LoRA ausgewählt werden. TTrain sendet dann den Prompt und die Bildparameter an RunPod. Für diesen Auftrag wird kein Adapter hochgeladen.

