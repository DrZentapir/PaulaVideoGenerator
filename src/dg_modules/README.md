# DG Modules

Dieser Ordner (`src/dg_modules`) enthält vereinfachte, gut dokumentierte Code-Vorlagen für die Kernfunktionen dieser App.
Diese Dateien dienen als Referenz für zukünftige KI-Assistenten oder Entwickler, um die Logik schnell zu verstehen, ohne sich durch die große `App.tsx` wühlen zu müssen.

## Inhalt

1. **`fluxImageGeneration.ts`**
   - Zeigt, wie man Bilder mit der Black Forest Labs (Flux) API generiert.
   - Enthält den kompletten Ablauf: API-Aufruf (über Proxy) -> Polling (Warten auf das Ergebnis) -> Bild-Download (über Proxy) -> Base64-Konvertierung.
   - Wichtig: Nutzt Server-Proxys (`/api/proxy/bfl/...`), um CORS-Probleme im Browser zu vermeiden.

2. **`videoGeneration.ts`**
   - Zeigt den kompletten Ablauf von einer Text-Idee zu einem fertigen Video.
   - **Schritt 1:** Skript generieren (Text-KI erstellt Szenen mit Text und Bild-Prompts).
   - **Schritt 2:** Assets generieren (Bilder mit Flux, Audio mit TTS).
   - **Schritt 3:** Video zusammenfügen (Senden der Base64-Assets an den Server, der FFmpeg nutzt, um ein MP4 zu erstellen).

## Warum diese Module?

Die Hauptdatei (`App.tsx`) ist sehr groß und enthält viel UI-Logik (React-State, Error-Handling, UI-Komponenten). Wenn eine KI Änderungen an der Kernlogik (z.B. der Bildgenerierung) vornehmen soll, kann sie sich an diesen schlanken, isolierten Modulen orientieren, um Fehler zu vermeiden.

Diese Dateien werden aktuell nicht direkt in der App importiert, sondern dienen rein als Dokumentation und Code-Vorlage ("Source of Truth" für die Kernprozesse).
