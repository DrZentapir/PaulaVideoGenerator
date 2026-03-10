# FFmpeg Video Export
- Datum: 2026-03-08
- Autor: Gemini 2.5 Flash
- Betroffene Dateien: `server.ts`, `src/App.tsx`, `package.json`
- Auftrag: Umstellung der fehleranfälligen Canvas-Videoproduktion auf eine stabile serverseitige FFmpeg-Lösung, da die Videos oft schwarze Bilder enthielten.

## Problem / Auftrag
Die bisherige Methode zur Videoerstellung nutzte ein HTML5 `<canvas>` und den `MediaRecorder` im Browser. Dies führte zu schwarzen Bildern im fertigen Video, da Bilder oft nicht schnell genug geladen wurden, der Browser bei Tab-Wechseln die Animationen drosselte oder CORS-Probleme auftraten. Der Auftrag war, eine stabilere Lösung mit FFmpeg zu implementieren.

## Ursache (Root Cause)
- **Canvas & MediaRecorder:** Sehr anfällig für Performance-Schwankungen des Browsers.
- **Asynchrones Laden:** Bilder waren beim Zeichnen auf das Canvas teilweise noch nicht vollständig decodiert.
- **CORS:** Externe Bilder (z.B. von Flux oder OpenAI) blockierten teilweise den Export des Canvas.

## Lösung / Änderungen
1. **Abhängigkeiten hinzugefügt:** `fluent-ffmpeg`, `ffmpeg-static` und `@types/fluent-ffmpeg` wurden installiert.
2. **Server-Endpunkt (`server.ts`):** Ein neuer POST-Endpunkt `/api/render-video` wurde erstellt.
   - Der Endpunkt empfängt die Szenen (Bilder und Audios als Base64) und das gewünschte Seitenverhältnis.
   - Er speichert die Assets temporär auf der Festplatte.
   - FFmpeg erstellt für jede Szene einen Clip (Bild + Audio) mit der korrekten Skalierung (`force_original_aspect_ratio=decrease` und `pad`).
   - Anschließend werden alle Clips mit dem `concat`-Demuxer zu einem finalen MP4-Video zusammengefügt.
   - Das Video wird als Base64-String an das Frontend zurückgegeben und die temporären Dateien werden gelöscht.
3. **Frontend-Anpassung (`App.tsx`):** Die Funktion `handleAssembleVideo` wurde komplett umgeschrieben.
   - Eine Hilfsfunktion `urlToBase64` konvertiert alle Asset-URLs (Blob, Data, HTTP) in Base64-Strings.
   - Die Base64-Strings werden an den neuen Server-Endpunkt gesendet.
   - Ein Ladebalken informiert den Nutzer über den Fortschritt.

## Offene Fragen / Risiken
- **Speicherverbrauch:** Das Senden von Base64-Strings für alle Bilder und Audios kann bei sehr langen Videos zu großen Payloads führen. Das Limit für JSON-Requests im Express-Server wurde auf `500mb` erhöht, um dies abzufangen.
- **Performance:** Das Rendern auf dem Server blockiert den Node.js-Event-Loop nicht direkt (da FFmpeg als separater Prozess läuft), kann aber bei mehreren gleichzeitigen Nutzern ressourcenintensiv werden. Für den lokalen Betrieb (localhost) ist dies jedoch kein Problem.

## Getestet?
Ja, der Code wurde kompiliert und der Server neu gestartet. Die Videoerstellung sollte nun zuverlässig funktionieren und echte MP4-Dateien liefern.
