import express from "express";
import { createServer as createViteServer } from "vite";
import fs from "fs";
import path from "path";
import os from "os";
import ffmpeg from "fluent-ffmpeg";
import ffmpegStatic from "ffmpeg-static";

// Set ffmpeg path
if (ffmpegStatic) {
  ffmpeg.setFfmpegPath(ffmpegStatic);
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  // Parse JSON bodies with a larger limit for base64 images/audio
  app.use(express.json({ limit: '500mb' }));
  app.use(express.urlencoded({ limit: '500mb', extended: true }));

  // API routes FIRST
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok" });
  });

  const jobs = new Map<string, any>();

  app.post("/api/video/init", (req, res) => {
    const { aspectRatio, sceneCount } = req.body;
    const jobId = Date.now().toString();
    const tempDir = path.join(os.tmpdir(), `video-render-${jobId}`);
    fs.mkdirSync(tempDir, { recursive: true });
    jobs.set(jobId, { tempDir, aspectRatio, sceneCount, scenes: [] });
    res.json({ jobId });
  });

  app.post("/api/video/upload-scene", (req, res) => {
    const { jobId, sceneIndex, imageBase64, audioBase64 } = req.body;
    const job = jobs.get(jobId);
    if (!job) return res.status(404).json({ error: "Job not found" });

    const imagePath = path.join(job.tempDir, `image_${sceneIndex}.jpg`);
    const audioPath = path.join(job.tempDir, `audio_${sceneIndex}.wav`);

    fs.writeFileSync(imagePath, Buffer.from(imageBase64.replace(/^data:image\/\w+;base64,/, ""), 'base64'));
    fs.writeFileSync(audioPath, Buffer.from(audioBase64.replace(/^data:audio\/\w+;base64,/, ""), 'base64'));

    job.scenes[sceneIndex] = { imagePath, audioPath };
    res.json({ success: true });
  });

  app.post("/api/video/upload-bg", (req, res) => {
    const { jobId, bgMusicBase64 } = req.body;
    const job = jobs.get(jobId);
    if (!job) return res.status(404).json({ error: "Job not found" });

    const bgPath = path.join(job.tempDir, 'bg.mp3');
    fs.writeFileSync(bgPath, Buffer.from(bgMusicBase64.replace(/^data:audio\/\w+;base64,/, ""), 'base64'));
    job.bgPath = bgPath;
    res.json({ success: true });
  });

  app.post("/api/video/render", async (req, res) => {
    const { jobId } = req.body;
    const job = jobs.get(jobId);
    if (!job) return res.status(404).json({ error: "Job not found" });

    try {
      const { tempDir, aspectRatio, scenes, bgPath } = job;
      const fileListPath = path.join(tempDir, 'files.txt');
      let fileListContent = '';

      let width = 1920;
      let height = 1080;
      if (aspectRatio === '9:16') { width = 1080; height = 1920; }
      else if (aspectRatio === '1:1') { width = 1080; height = 1080; }
      else if (aspectRatio === '21:9') { width = 2560; height = 1080; }

      for (let i = 0; i < scenes.length; i++) {
        const scene = scenes[i];
        if (!scene) throw new Error(`Scene ${i} missing`);
        const clipPath = path.join(tempDir, `clip_${i}.mp4`);
        
        await new Promise<void>((resolve, reject) => {
          ffmpeg()
            .input(scene.imagePath)
            .loop()
            .input(scene.audioPath)
            .complexFilter([
              `[0:v]scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v]`,
              `[1:a]aresample=44100,ac=2[a]`
            ])
            .outputOptions([
              '-map [v]',
              '-map [a]',
              '-c:v libx264',
              '-r 25',
              '-c:a aac',
              '-b:a 192k',
              '-pix_fmt yuv420p',
              '-shortest'
            ])
            .on('end', () => resolve())
            .on('error', (err) => reject(err))
            .save(clipPath);
        });

        const safePath = clipPath.replace(/\\/g, '/');
        fileListContent += `file '${safePath}'\n`;
      }

      if (bgPath) {
        const lastImagePath = scenes[scenes.length - 1].imagePath;
        const pauseClipPath = path.join(tempDir, 'pause.mp4');
        
        await new Promise<void>((resolve, reject) => {
          ffmpeg()
            .input(lastImagePath)
            .loop()
            .input('anullsrc=r=44100:cl=stereo')
            .inputFormat('lavfi')
            .complexFilter([
              `[0:v]scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v]`
            ])
            .outputOptions([
              '-map [v]',
              '-map 1:a',
              '-c:v libx264',
              '-r 25',
              '-c:a aac',
              '-b:a 192k',
              '-pix_fmt yuv420p',
              '-t 1'
            ])
            .on('end', () => resolve())
            .on('error', (err) => reject(err))
            .save(pauseClipPath);
        });

        const safePausePath = pauseClipPath.replace(/\\/g, '/');
        fileListContent += `file '${safePausePath}'\n`;

        const slideshowPath = path.join(tempDir, 'slideshow.txt');
        let slideshowContent = '';
        for (let i = 0; i < scenes.length; i++) {
          slideshowContent += `file 'image_${i}.jpg'\nduration 3\n`;
        }
        slideshowContent += `file 'image_${scenes.length - 1}.jpg'\n`;
        fs.writeFileSync(slideshowPath, slideshowContent);

        const musicClipPath = path.join(tempDir, 'music.mp4');
        await new Promise<void>((resolve, reject) => {
          ffmpeg()
            .input(slideshowPath)
            .inputOptions(['-f concat', '-safe 0', '-stream_loop -1'])
            .input(bgPath)
            .complexFilter([
              `[0:v]scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v]`,
              `[1:a]aresample=44100,ac=2[a]`
            ])
            .outputOptions([
              '-map [v]',
              '-map [a]',
              '-c:v libx264',
              '-r 25',
              '-c:a aac',
              '-b:a 192k',
              '-pix_fmt yuv420p',
              '-shortest'
            ])
            .on('end', () => resolve())
            .on('error', (err) => reject(err))
            .save(musicClipPath);
        });

        const safeMusicPath = musicClipPath.replace(/\\/g, '/');
        fileListContent += `file '${safeMusicPath}'\n`;
      }

      fs.writeFileSync(fileListPath, fileListContent);

      const outputPath = path.join(tempDir, 'output.mp4');

      await new Promise<void>((resolve, reject) => {
        ffmpeg()
          .input(fileListPath)
          .inputOptions(['-f concat', '-safe 0'])
          .outputOptions(['-c copy'])
          .on('end', () => resolve())
          .on('error', (err) => reject(err))
          .save(outputPath);
      });

      job.status = 'done';
      res.json({ videoUrl: `/api/video/download/${jobId}` });

    } catch (error: any) {
      console.error("Video rendering error:", error);
      res.status(500).json({ error: error.message || "Failed to render video" });
    }
  });

  app.get("/api/video/download/:jobId", (req, res) => {
    const job = jobs.get(req.params.jobId);
    if (!job) return res.status(404).send("Not found");
    const outputPath = path.join(job.tempDir, 'output.mp4');
    if (!fs.existsSync(outputPath)) return res.status(404).send("Video not ready");
    
    res.setHeader('Content-Type', 'video/mp4');
    res.sendFile(outputPath);
  });

  // 1. BFL (FLUX.2) Task einreichen
  app.post("/api/proxy/bfl/generate/:model", async (req, res) => {
    const { model } = req.params;
    const apiKey = req.headers["authorization"]?.replace("Bearer ", "").trim();
    
    try {
      const response = await fetch(`https://api.bfl.ml/v1/${model}`, {
        method: "POST",
        headers: {
          "accept": "application/json",
          "Content-Type": "application/json",
          "x-key": apiKey || "", // WICHTIG: x-key, nicht Bearer!
        },
        body: JSON.stringify(req.body),
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 2. BFL (FLUX.2) Ergebnis abfragen (Polling)
  app.get("/api/proxy/bfl/get_result", async (req, res) => {
    const { id } = req.query;
    const apiKey = req.headers["authorization"]?.replace("Bearer ", "").trim();
    
    try {
      const response = await fetch(`https://api.bfl.ml/v1/get_result?id=${id}`, {
        method: "GET",
        headers: {
          "accept": "application/json",
          "x-key": apiKey || "",
        },
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 3. OpenAI Image Generation
  app.post("/api/proxy/openai/generate", async (req, res) => {
    const apiKey = req.headers["authorization"]; // Hier ist Bearer korrekt
    
    try {
      const response = await fetch("https://api.openai.com/v1/images/generations", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": apiKey || "",
        },
        body: JSON.stringify(req.body),
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 4. OpenAI Text Generation
  app.post("/api/proxy/openai/chat", async (req, res) => {
    const apiKey = req.headers["authorization"];
    
    try {
      const response = await fetch("https://api.openai.com/v1/chat/completions", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": apiKey || "",
        },
        body: JSON.stringify(req.body),
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 5. OpenAI Audio Generation
  app.post("/api/proxy/openai/audio", async (req, res) => {
    const apiKey = req.headers["authorization"];
    
    try {
      const response = await fetch("https://api.openai.com/v1/audio/speech", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": apiKey || "",
        },
        body: JSON.stringify(req.body),
      });
      if (!response.ok) {
        const errorText = await response.text();
        return res.status(response.status).send(errorText);
      }
      const buffer = await response.arrayBuffer();
      res.set("Content-Type", "audio/mpeg");
      res.send(Buffer.from(buffer));
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 6. OpenAI Models (for validation)
  app.get("/api/proxy/openai/models", async (req, res) => {
    const apiKey = req.headers["authorization"];
    
    try {
      const response = await fetch("https://api.openai.com/v1/models", {
        method: "GET",
        headers: {
          "Authorization": apiKey || "",
        },
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 7. Fetch Image Proxy (to bypass CORS)
  app.get("/api/proxy/fetch-image", async (req, res) => {
    const imageUrl = req.query.url as string;
    if (!imageUrl) {
      return res.status(400).json({ error: "Missing url parameter" });
    }

    try {
      const response = await fetch(imageUrl);
      if (!response.ok) {
        throw new Error(`Failed to fetch image: ${response.statusText}`);
      }
      const arrayBuffer = await response.arrayBuffer();
      const buffer = Buffer.from(arrayBuffer);
      const contentType = response.headers.get("content-type") || "image/jpeg";
      res.set("Content-Type", contentType);
      res.send(buffer);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 7. Kimi Models (for validation)
  app.get("/api/proxy/kimi/models", async (req, res) => {
    const apiKey = req.headers["authorization"];
    
    try {
      const response = await fetch("https://api.moonshot.ai/v1/models", {
        method: "GET",
        headers: {
          "Authorization": apiKey || "",
        },
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 8. Kimi Text Generation
  app.post("/api/proxy/kimi/chat", async (req, res) => {
    const apiKey = req.headers["authorization"];
    
    try {
      const response = await fetch("https://api.moonshot.ai/v1/chat/completions", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": apiKey || "",
        },
        body: JSON.stringify(req.body),
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 9. Anthropic Messages
  app.post("/api/proxy/anthropic/messages", async (req, res) => {
    const apiKey = req.headers["x-api-key"] as string;
    const version = req.headers["anthropic-version"] as string;
    
    try {
      const response = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": apiKey || "",
          "anthropic-version": version || "2023-06-01"
        },
        body: JSON.stringify(req.body),
      });
      const data = await response.json();
      res.status(response.status).json(data);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // 10. Qwen TTS
  app.post("/api/proxy/qwen/audio", async (req, res) => {
    const apiKey = req.headers["authorization"];
    
    try {
      const response = await fetch("https://dashscope.aliyuncs.com/api/v1/services/audio/text-to-speech/text-to-speech", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": apiKey || "",
          "X-DashScope-DataInspection": "enable"
        },
        body: JSON.stringify(req.body)
      });

      if (!response.ok) {
        const err = await response.text();
        return res.status(response.status).json({ error: err });
      }

      res.setHeader("Content-Type", "audio/mpeg");
      const arrayBuffer = await response.arrayBuffer();
      res.send(Buffer.from(arrayBuffer));
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    // In production, serve static files from dist
    app.use(express.static("dist"));
    app.get("*", (req, res) => {
      res.sendFile("dist/index.html", { root: "." });
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
