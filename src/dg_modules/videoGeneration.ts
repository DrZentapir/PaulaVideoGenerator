/**
 * Video Generation Module
 * 
 * Dieses Modul zeigt den kompletten Ablauf von Text zu einem fertigen Video.
 * Es ist eine vereinfachte, dokumentierte Version des Prozesses in App.tsx.
 * 
 * Ablauf:
 * 1. Skript generieren (Text -> JSON mit Szenen und Prompts)
 * 2. Assets generieren (Bilder und Audio für jede Szene)
 * 3. Video zusammenfügen (Bilder + Audio -> MP4)
 */

// Typdefinition für eine Szene
export interface Scene {
  id: string;
  text: string;         // Der gesprochene Text (Deutsch)
  imagePrompt: string;  // Der Prompt für die Bild-KI (Englisch)
  imageUrl?: string;    // Base64 oder URL des generierten Bildes
  audioUrl?: string;    // Base64 oder URL des generierten Audios
}

/**
 * Schritt 1: Text zu Skript (Szenen + Prompts)
 * 
 * Nutzt eine Text-KI (z.B. Gemini), um ein Thema in kurze Szenen zu unterteilen
 * und für jede Szene einen Bild-Prompt zu erstellen.
 */
export async function generateScript(topic: string, apiKey: string): Promise<Scene[]> {
  const promptContent = `
    Erstelle ein kurzes Video-Skript zum Thema: "${topic}".
    Teile das Skript in 3 kurze Szenen auf.
    Gib das Skript als JSON-Array von Objekten aus. 
    Jedes Objekt muss ein Feld 'text' (der gesprochene Text auf Deutsch) 
    und ein Feld 'imagePrompt' (ein detaillierter englischer Prompt für einen KI-Bildgenerator) haben.
  `;

  // Beispielhafter Aufruf an eine KI (hier abstrahiert als fetch)
  // In der echten App wird hier z.B. @google/genai genutzt
  const response = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`
    },
    body: JSON.stringify({
      model: 'gpt-4o-mini',
      messages: [{ role: 'user', content: promptContent }],
      response_format: { type: "json_object" }
    })
  });

  const data = await response.json();
  const jsonString = data.choices[0].message.content;
  
  // JSON parsen und IDs vergeben
  const parsedScenes = JSON.parse(jsonString).scenes || JSON.parse(jsonString);
  
  return parsedScenes.map((s: any, i: number) => ({
    id: `scene-${i}`,
    text: s.text,
    imagePrompt: s.imagePrompt
  }));
}

/**
 * Schritt 2: Assets generieren (Bilder + Audio)
 * 
 * Für jede Szene wird ein Bild (z.B. mit Flux) und eine Audio-Datei (z.B. mit OpenAI TTS) generiert.
 */
export async function generateAssets(scenes: Scene[], fluxKey: string, openAiKey: string): Promise<Scene[]> {
  const updatedScenes = [...scenes];

  for (let i = 0; i < updatedScenes.length; i++) {
    const scene = updatedScenes[i];
    
    // 1. Bild generieren (z.B. mit Flux)
    // Wir nutzen hier die Funktion aus dem fluxImageGeneration Modul
    // scene.imageUrl = await generateImageWithFlux(scene.imagePrompt, "16:9", fluxKey);
    
    // 2. Audio generieren (z.B. mit OpenAI TTS)
    const audioResponse = await fetch('https://api.openai.com/v1/audio/speech', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${openAiKey}`
      },
      body: JSON.stringify({
        model: 'tts-1',
        voice: 'alloy',
        input: scene.text
      })
    });
    
    const audioBlob = await audioResponse.blob();
    
    // Blob in Base64 umwandeln
    scene.audioUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(reader.result as string);
      reader.onerror = reject;
      reader.readAsDataURL(audioBlob);
    });
  }

  return updatedScenes;
}

/**
 * Schritt 3: Video zusammenfügen
 * 
 * Sendet die fertigen Szenen (mit Base64-Bildern und -Audio) an den Server.
 * Der Server nutzt FFmpeg, um daraus ein MP4-Video zu erstellen.
 */
export async function assembleVideo(scenes: Scene[]): Promise<string> {
  // Prüfen, ob alle Assets vorhanden sind
  const missingAssets = scenes.filter(s => !s.imageUrl || !s.audioUrl);
  if (missingAssets.length > 0) {
    throw new Error("Es fehlen Bilder oder Audio-Dateien für einige Szenen.");
  }

  // Anfrage an den Server senden
  const response = await fetch('/api/render-video', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      scenes: scenes.map(s => ({
        imageUrl: s.imageUrl,
        audioUrl: s.audioUrl
      })),
      aspectRatio: "16:9"
    })
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Fehler beim Rendern des Videos: ${errorText}`);
  }

  // Das fertige Video als Blob empfangen
  const videoBlob = await response.blob();
  
  // Eine lokale URL für das Video-Element erstellen
  return URL.createObjectURL(videoBlob);
}
