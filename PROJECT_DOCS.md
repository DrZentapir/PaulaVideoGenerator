# AI Video Generator - Projekt Dokumentation

## Übersicht
Dieses Projekt ist ein KI-gestützter Video-Skript- und Asset-Generator. Es führt den Nutzer durch 5 Schritte:
1. Thema & Research
2. Skript-Erstellung
3. Review & Anpassung
4. Asset-Generierung (Bilder & Audio)
5. Fertiges Video (Zusammenfassung)

## Aktueller Stand & Versionen
- **v1.0**: Grundgerüst mit Google Gemini für Text und Bild.
- **v1.1**: Einführung von Fallback-KIs (OpenAI, Moonshot Kimi, Flux Black Forest Labs).
- **v1.2 (Aktuell)**: 
  - Robustere API-Key-Verwaltung (Laden aus `.env` Datei).
  - Timeout-Sicherungen für Bildgenerierung (verhindert endloses "Hängen").
  - Möglichkeit, einzelne Bilder neu zu generieren, falls sie fehlschlagen.

## Bekannte Probleme & Lösungen

### 1. API Keys werden nicht erkannt
**Problem:** API Keys aus der `.env` Datei wurden teilweise nicht in die Benutzeroberfläche übernommen.
**Lösung:** Die Keys werden nun beim Start direkt aus den Umgebungsvariablen in den React-State geladen. 
**Wichtig:** Wenn die `.env` Datei geändert wird, muss der Entwicklungsserver (`npm run dev` bzw. `start.bat`) neu gestartet werden, damit Vite die neuen Werte einliest!

### 2. Bildgenerierung hängt endlos ("Wartend...")
**Problem:** Wenn eine API (besonders Flux) nicht antwortet oder einen Fehler wirft, blieb die Schleife hängen und das Bild blieb ewig im Status "Wartend...".
**Lösung:** 
- Einbau eines Timeouts (max. 2 Minuten) für die Flux-Polling-Schleife.
- Einbau von "Neu versuchen"-Buttons an jedem einzelnen Bild. So muss nicht der gesamte Prozess neu gestartet werden, wenn ein einzelnes Bild fehlschlägt.

## Architektur
- **Frontend:** React 19, Vite, Tailwind CSS, Lucide Icons.
- **State Management:** React `useState` und `localStorage` für Persistenz (damit man nach einem Reload nicht bei null anfängt).
- **APIs:**
  - `apiFallbacks.ts`: Kapselt alle Aufrufe an Drittanbieter (OpenAI, Kimi, Flux).
  - `@google/genai`: Offizielles SDK für Gemini-Aufrufe.

## Nächste geplante Schritte
- Echte Video-Kompilierung (Zusammenfügen von Audio und Bild zu einer .mp4 Datei) via FFmpeg.wasm.
- Bessere Fortschrittsanzeige bei langen Generierungsprozessen.
