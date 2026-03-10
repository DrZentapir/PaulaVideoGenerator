export const KIMI_API_KEY = import.meta.env.VITE_KIMI_API_KEY || (typeof process !== 'undefined' ? process.env?.KIMI_API_KEY : undefined) || '';
export const OPENAI_API_KEY = import.meta.env.VITE_OPENAI_API_KEY || (typeof process !== 'undefined' ? process.env?.OPENAI_API_KEY : undefined) || '';
export const FLUX_API_KEY = import.meta.env.VITE_FLUX_API_KEY || (typeof process !== 'undefined' ? process.env?.FLUX_API_KEY : undefined) || '';
export const ANTHROPIC_API_KEY = import.meta.env.VITE_ANTHROPIC_API_KEY || (typeof process !== 'undefined' ? process.env?.ANTHROPIC_API_KEY : undefined) || '';

export const ALIBABA_API_KEY = import.meta.env.VITE_ALIBABA_API_KEY || (typeof process !== 'undefined' ? process.env?.ALIBABA_API_KEY : undefined) || '';

// Helper for fetch with timeout
async function fetchWithTimeout(url: string, options: any, timeoutMs: number = 30000): Promise<Response> {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal
    });
    clearTimeout(id);
    return response;
  } catch (error: any) {
    clearTimeout(id);
    if (error.name === 'AbortError') {
      throw new Error(`Timeout: Die Anfrage an ${url} hat länger als ${timeoutMs / 1000} Sekunden gedauert.`);
    }
    throw error;
  }
}

// Kimi (Moonshot AI) Text Generation
export async function generateTextWithKimi(prompt: string, systemPrompt?: string, apiKey?: string, model: string = "kimi-k2-turbo-preview"): Promise<string> {
  let key = (apiKey || import.meta.env.VITE_KIMI_API_KEY || (typeof process !== 'undefined' ? process.env?.KIMI_API_KEY : undefined) || KIMI_API_KEY || '').trim();
  if (!key) throw new Error("KIMI_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");
  
  const messages = [];
  if (systemPrompt) {
    messages.push({ role: "system", content: systemPrompt });
  }
  messages.push({ role: "user", content: prompt });

  const kimiTemp = model.includes("kimi-") ? 1.0 : 0.7;

  const response = await fetchWithTimeout("/api/proxy/kimi/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify({
      model: model,
      messages: messages,
      temperature: kimiTemp
    })
  }, 45000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Kimi API Error: ${response.status} ${err}`);
  }

  const data = await response.json();
  return data.choices[0].message.content;
}

// OpenAI Text Generation
export async function generateTextWithOpenAI(prompt: string, systemPrompt?: string, apiKey?: string, model: string = "gpt-5.4"): Promise<string> {
  let key = (apiKey || import.meta.env.VITE_OPENAI_API_KEY || (typeof process !== 'undefined' ? process.env?.OPENAI_API_KEY : undefined) || OPENAI_API_KEY || '').trim();
  if (!key) throw new Error("OPENAI_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");
  
  const messages = [];
  if (systemPrompt) {
    messages.push({ role: "system", content: systemPrompt });
  }
  messages.push({ role: "user", content: prompt });

  const response = await fetchWithTimeout("/api/proxy/openai/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify({
      model: model,
      messages: messages,
      temperature: 0.7
    })
  }, 45000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`OpenAI API Error: ${response.status} ${err}`);
  }

  const data = await response.json();
  return data.choices[0].message.content;
}

// Claude Text Generation
export async function generateTextWithClaude(prompt: string, systemPrompt?: string, apiKey?: string, model: string = "claude-3-7-sonnet-20250219"): Promise<string> {
  let key = (apiKey || import.meta.env.VITE_ANTHROPIC_API_KEY || (typeof process !== 'undefined' ? process.env?.ANTHROPIC_API_KEY : undefined) || ANTHROPIC_API_KEY || '').trim();
  if (!key) throw new Error("ANTHROPIC_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");
  
  const body: any = {
    model: model,
    max_tokens: 4000,
    messages: [{ role: "user", content: prompt }]
  };
  
  if (systemPrompt) {
    body.system = systemPrompt;
  }

  const response = await fetchWithTimeout("/api/proxy/anthropic/messages", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-api-key": key,
      "anthropic-version": "2023-06-01"
    },
    body: JSON.stringify(body)
  }, 45000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Claude API Error: ${response.status} ${err}`);
  }

  const data = await response.json();
  return data.content[0].text;
}

// OpenAI Audio (TTS)
export async function generateAudioWithOpenAI(text: string, voice: string = "alloy", apiKey?: string, modelOverride?: string): Promise<Blob> {
  let key = (apiKey || import.meta.env.VITE_OPENAI_API_KEY || (typeof process !== 'undefined' ? process.env?.OPENAI_API_KEY : undefined) || OPENAI_API_KEY || '').trim();
  if (!key) throw new Error("OPENAI_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");

  // Map Gemini voices to OpenAI voices if possible, or just use alloy
  const voiceMap: Record<string, string> = {
    'Puck': 'alloy',
    'Charon': 'echo',
    'Kore': 'fable',
    'Fenrir': 'onyx',
    'Zephyr': 'nova'
  };
  const openAIVoice = voiceMap[voice] || 'alloy';

  const response = await fetchWithTimeout("/api/proxy/openai/audio", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify({
      model: modelOverride || "tts-1",
      input: text,
      voice: openAIVoice,
      response_format: "mp3"
    })
  }, 60000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`OpenAI TTS Error: ${response.status} ${err}`);
  }

  return await response.blob();
}

// Qwen Audio (TTS)
export async function generateAudioWithQwen(text: string, voice: string = "Kore", apiKey?: string): Promise<Blob> {
  let key = (apiKey || import.meta.env.VITE_ALIBABA_API_KEY || (typeof process !== 'undefined' ? process.env?.ALIBABA_API_KEY : undefined) || ALIBABA_API_KEY || '').trim();
  if (!key) throw new Error("ALIBABA_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");

  // Map Gemini voices to Qwen voices
  const voiceMap: Record<string, string> = {
    'Puck': 'longxiaochun',
    'Charon': 'longwan',
    'Kore': 'longcheng',
    'Fenrir': 'longshu',
    'Zephyr': 'longshuo'
  };
  const qwenVoice = voiceMap[voice] || 'longxiaochun';

  const response = await fetchWithTimeout("/api/proxy/qwen/audio", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify({
      model: "cosyvoice-v1",
      input: {
        text: text
      },
      parameters: {
        voice: qwenVoice,
        format: "mp3"
      }
    })
  }, 60000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Qwen TTS Error: ${response.status} ${err}`);
  }

  return await response.blob();
}

// Flux (BFL) Image Generation
export async function generateImageWithFlux(prompt: string, aspectRatio: string = "16:9", apiKey?: string, model: string = "flux-2-pro-preview"): Promise<string> {
  let key = (apiKey || import.meta.env.VITE_FLUX_API_KEY || (typeof process !== 'undefined' ? process.env?.FLUX_API_KEY : undefined) || FLUX_API_KEY || '').trim();
  if (!key) throw new Error("FLUX_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");

  // Map aspect ratio to width/height
  let width = 1024;
  let height = 768;
  if (aspectRatio === "16:9") {
    width = 1024;
    height = 576;
  } else if (aspectRatio === "9:16") {
    width = 576;
    height = 1024;
  } else if (aspectRatio === "1:1") {
    width = 1024;
    height = 1024;
  } else if (aspectRatio === "21:9") {
    width = 1024;
    height = 448;
  }

  const response = await fetchWithTimeout(`/api/proxy/bfl/generate/${model}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "accept": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify({
      prompt: prompt,
      width: width,
      height: height,
      output_format: "png"
    })
  }, 30000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Flux API Error: ${response.status} ${err}`);
  }

  const data = await response.json();
  
  // BFL API returns a task ID, we need to poll for the result
  const taskId = data.id;
  if (!taskId) {
    throw new Error(`Flux API Error: No task ID returned. Response: ${JSON.stringify(data)}`);
  }
  
  // Poll for result
  let status = "Pending";
  let resultUrl = "";
  let pollCount = 0;
  const maxPolls = 60; // 2 minutes max (60 * 2s)
  
  while (status !== "Ready" && status !== "Failed" && status !== "Error") {
    if (pollCount >= maxPolls) {
      throw new Error("Flux Timeout: Die Bildgenerierung hat zu lange gedauert (mehr als 2 Minuten).");
    }
    
    await new Promise(resolve => setTimeout(resolve, 2000)); // Wait 2 seconds
    pollCount++;
    
    try {
      const pollResponse = await fetchWithTimeout(`/api/proxy/bfl/get_result?id=${taskId}`, {
        headers: {
          "Authorization": `Bearer ${key}`,
          "accept": "application/json"
        }
      }, 15000);
      
      if (!pollResponse.ok) {
        console.warn(`Flux Polling Error: ${pollResponse.status}. Retrying...`);
        continue; // Don't throw immediately on polling error, might be a temporary network issue
      }
      
      const pollData = await pollResponse.json();
      status = pollData.status;
      
      if (status === "Ready") {
        resultUrl = pollData.result?.sample || "";
        if (!resultUrl) {
          throw new Error(`Flux Generation Failed: No image URL in response ${JSON.stringify(pollData)}`);
        }
      } else if (status === "Failed" || status === "Error") {
        throw new Error(`Flux Generation Failed: ${JSON.stringify(pollData)}`);
      }
    } catch (pollErr) {
      console.warn("Error during Flux polling:", pollErr);
      // Continue polling unless it's a hard error we threw above
      if (pollErr instanceof Error && pollErr.message.includes("Flux Generation Failed")) {
        throw pollErr;
      }
    }
  }
  
  return resultUrl;
}

// OpenAI Image Generation (DALL-E 3)
export async function generateImageWithOpenAI(prompt: string, apiKey?: string, aspectRatio: string = "16:9", modelOverride?: string): Promise<string> {
  let key = (apiKey || import.meta.env.VITE_OPENAI_API_KEY || (typeof process !== 'undefined' ? process.env?.OPENAI_API_KEY : undefined) || OPENAI_API_KEY || '').trim();
  if (!key) throw new Error("OPENAI_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");

  let size = "1024x1024";
  if (aspectRatio === "16:9" || aspectRatio === "21:9") size = "1792x1024";
  else if (aspectRatio === "9:16") size = "1024x1792";
  else if (aspectRatio === "1:1") size = "1024x1024";

  const response = await fetchWithTimeout("/api/proxy/openai/generate", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify({
      model: modelOverride || "dall-e-3",
      prompt: prompt,
      n: 1,
      size: size,
      response_format: "url"
    })
  }, 90000); // DALL-E 3 can be very slow

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`OpenAI Image API Error: ${response.status} ${err}`);
  }

  const data = await response.json();
  return data.data[0].url;
}

export async function editImageWithFlux(prompt: string, base64Image: string, apiKey?: string, model: string = "flux-kontext-pro", aspectRatio: string = "16:9"): Promise<string> {
  let key = (apiKey || import.meta.env.VITE_FLUX_API_KEY || (typeof process !== 'undefined' ? process.env?.FLUX_API_KEY : undefined) || FLUX_API_KEY || '').trim();
  if (!key) throw new Error("FLUX_API_KEY is missing. Bitte gib deinen API-Schlüssel in den Einstellungen ein.");

  // For Flux Image Editing, the endpoint is usually flux-kontext-pro
  const endpoint = `/api/proxy/bfl/generate/${model}`;

  // Map aspect ratio to Flux format
  let fluxAspectRatio = "16:9";
  if (aspectRatio === "9:16") fluxAspectRatio = "9:16";
  else if (aspectRatio === "1:1") fluxAspectRatio = "1:1";
  else if (aspectRatio === "4:3") fluxAspectRatio = "4:3";
  else if (aspectRatio === "3:4") fluxAspectRatio = "3:4";
  else if (aspectRatio === "21:9") fluxAspectRatio = "21:9";
  else if (aspectRatio === "9:21") fluxAspectRatio = "9:21";

  // Flux Image-to-Image / Editing requires image_prompt
  const requestBody: any = {
    prompt: prompt,
    image_prompt: base64Image,
    aspect_ratio: fluxAspectRatio,
    output_format: "jpeg"
  };

  const response = await fetchWithTimeout(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "accept": "application/json",
      "Authorization": `Bearer ${key}`
    },
    body: JSON.stringify(requestBody)
  }, 45000);

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`Flux API Error: ${response.status} ${err}`);
  }

  const data = await response.json();
  const taskId = data.id;

  if (!taskId) {
    throw new Error("Flux API returned no task ID.");
  }

  // Polling for the result
  let status = "Pending";
  let resultUrl = "";
  let attempts = 0;
  const maxAttempts = 60; // 60 * 2s = 120s timeout

  while (status !== "Ready" && attempts < maxAttempts) {
    await new Promise(resolve => setTimeout(resolve, 2000));
    attempts++;

    try {
      const pollResponse = await fetchWithTimeout(`/api/proxy/bfl/get_result?id=${taskId}`, {
        headers: {
          "Authorization": `Bearer ${key}`,
          "accept": "application/json"
        }
      }, 10000);

      if (!pollResponse.ok) {
        console.warn(`Flux polling returned ${pollResponse.status}, retrying...`);
        continue;
      }

      const pollData = await pollResponse.json();
      status = pollData.status;

      if (status === "Ready") {
        resultUrl = pollData.result.sample;
        break;
      } else if (status === "Failed" || status === "Error") {
        throw new Error(`Flux generation failed: ${JSON.stringify(pollData)}`);
      }
    } catch (pollErr) {
      console.warn("Error during Flux polling:", pollErr);
    }
  }

  if (status !== "Ready" || !resultUrl) {
    throw new Error("Flux generation timed out or failed to return a URL.");
  }

  return resultUrl;
}

// Validate API Key
export async function validateApiKey(provider: 'openai' | 'kimi' | 'flux' | 'gemini' | 'claude', apiKey: string): Promise<boolean> {
  const trimmedKey = (apiKey || '').trim();
  if (!trimmedKey) return false;
  
  try {
    if (provider === 'gemini') {
      const response = await fetchWithTimeout(`https://generativelanguage.googleapis.com/v1beta/models?key=${trimmedKey}`, {}, 10000);
      return response.ok;
    } else if (provider === 'openai') {
      const response = await fetchWithTimeout("/api/proxy/openai/models", {
        headers: { "Authorization": `Bearer ${trimmedKey}` }
      }, 10000);
      return response.ok;
    } else if (provider === 'kimi') {
      const response = await fetchWithTimeout("/api/proxy/kimi/models", {
        headers: { "Authorization": `Bearer ${trimmedKey}` }
      }, 10000);
      return response.ok;
    } else if (provider === 'claude') {
      const response = await fetchWithTimeout("/api/proxy/anthropic/messages", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": trimmedKey,
          "anthropic-version": "2023-06-01"
        },
        body: JSON.stringify({
          model: "claude-3-haiku-20240307",
          max_tokens: 1,
          messages: [{ role: "user", content: "hi" }]
        })
      }, 10000);
      return response.ok;
    } else if (provider === 'flux') {
      // Flux doesn't have a simple "models" endpoint, try a dummy result check
      const response = await fetchWithTimeout("/api/proxy/bfl/get_result?id=dummy", {
        headers: { 
          "Authorization": `Bearer ${trimmedKey}`,
          "accept": "application/json"
        }
      }, 10000);
      // 404 is actually "good" because it means the key was accepted but ID not found
      // 401/403 would mean invalid key
      return response.status !== 401 && response.status !== 403;
    }
    return false;
  } catch (e) {
    console.error(`Validation failed for ${provider}:`, e);
    return false;
  }
}
