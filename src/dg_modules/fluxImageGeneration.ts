/**
 * Flux Image Generation Module
 * 
 * Dieses Modul zeigt, wie man Bilder mit der Black Forest Labs (Flux) API generiert.
 * Es nutzt einen Proxy-Endpunkt auf dem Server, um CORS-Probleme zu vermeiden.
 * 
 * Voraussetzungen:
 * - Ein gültiger BFL API Key
 * - Der Server muss die Routen `/api/proxy/bfl/generate/:model` und `/api/proxy/bfl/get_result` bereitstellen.
 */

/**
 * Generiert ein Bild mit Flux.
 * 
 * @param prompt Der Text-Prompt für das Bild (auf Englisch).
 * @param aspectRatio Das Seitenverhältnis (z.B. "16:9", "1:1", "9:16").
 * @param apiKey Der BFL API Key.
 * @param model Das zu verwendende Modell (z.B. "flux-2-pro-preview", "flux-1.1-pro").
 * @returns Ein Promise, das die Bild-URL (als Base64-Data-URI) zurückgibt.
 */
export async function generateImageWithFlux(
  prompt: string, 
  aspectRatio: string = "16:9", 
  apiKey: string, 
  model: string = "flux-2-pro-preview"
): Promise<string> {
  
  if (!apiKey) {
    throw new Error("Flux API Key fehlt.");
  }

  // 1. Seitenverhältnis in Pixel umrechnen (Flux erwartet width/height)
  let width = 1024;
  let height = 768; // Default
  
  if (aspectRatio === "16:9") {
    width = 1024;
    height = 576;
  } else if (aspectRatio === "9:16") {
    width = 576;
    height = 1024;
  } else if (aspectRatio === "1:1") {
    width = 1024;
    height = 1024;
  }

  // 2. Generierungs-Anfrage an die API senden (über den Server-Proxy)
  const generateResponse = await fetch(`/api/proxy/bfl/generate/${model}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "accept": "application/json",
      "Authorization": `Bearer ${apiKey}`
    },
    body: JSON.stringify({
      prompt: prompt,
      width: width,
      height: height,
      output_format: "png"
    })
  });

  if (!generateResponse.ok) {
    const err = await generateResponse.text();
    throw new Error(`Flux API Error: ${generateResponse.status} ${err}`);
  }

  const generateData = await generateResponse.json();
  
  // Die BFL API arbeitet asynchron und gibt eine Task-ID zurück
  const taskId = generateData.id;
  if (!taskId) {
    throw new Error("Flux API Error: Keine Task-ID erhalten.");
  }
  
  // 3. Polling: Regelmäßig prüfen, ob das Bild fertig ist
  let status = "Pending";
  let resultUrl = "";
  let pollCount = 0;
  const maxPolls = 60; // Maximal 2 Minuten warten (60 * 2 Sekunden)
  
  while (status !== "Ready" && status !== "Failed" && status !== "Error") {
    if (pollCount >= maxPolls) {
      throw new Error("Flux Timeout: Die Bildgenerierung hat zu lange gedauert.");
    }
    
    // 2 Sekunden warten vor der nächsten Abfrage
    await new Promise(resolve => setTimeout(resolve, 2000));
    pollCount++;
    
    try {
      const pollResponse = await fetch(`/api/proxy/bfl/get_result?id=${taskId}`, {
        headers: {
          "Authorization": `Bearer ${apiKey}`,
          "accept": "application/json"
        }
      });
      
      if (!pollResponse.ok) continue;
      
      const pollData = await pollResponse.json();
      status = pollData.status;
      
      if (status === "Ready") {
        resultUrl = pollData.result?.sample;
      } else if (status === "Failed" || status === "Error") {
        throw new Error(`Flux Generierung fehlgeschlagen: ${JSON.stringify(pollData)}`);
      }
    } catch (e) {
      console.warn("Fehler beim Polling, versuche es erneut...", e);
    }
  }
  
  if (!resultUrl) {
    throw new Error("Flux API Error: Keine Bild-URL im Ergebnis gefunden.");
  }
  
  // 4. Das fertige Bild herunterladen und als Base64 kodieren
  // Wir nutzen einen Proxy, um CORS-Probleme beim Herunterladen des Bildes zu vermeiden
  const imageResponse = await fetch(`/api/proxy/fetch-image?url=${encodeURIComponent(resultUrl)}`);
  if (!imageResponse.ok) {
    throw new Error("Fehler beim Herunterladen des generierten Bildes.");
  }
  
  const blob = await imageResponse.blob();
  
  // Blob in Base64 umwandeln
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result as string);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}
