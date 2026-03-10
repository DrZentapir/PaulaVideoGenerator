import React, { useState, useRef } from 'react';
import { GoogleGenAI, Type, Modality } from '@google/genai';
import { generateTextWithKimi, generateTextWithOpenAI, generateTextWithClaude, generateAudioWithOpenAI, generateImageWithFlux, generateImageWithOpenAI, OPENAI_API_KEY, KIMI_API_KEY, FLUX_API_KEY, ANTHROPIC_API_KEY, ALIBABA_API_KEY, validateApiKey, editImageWithFlux, generateAudioWithQwen } from './services/apiFallbacks';
import { Loader2, Play, CheckCircle2, Video, Image as ImageIcon, Mic, FileText, Search, ArrowRight, RefreshCw, X, Download, Wand2, ImagePlus, Upload, Settings, Music, FileUp, Sparkles } from 'lucide-react';
import JSZip from 'jszip';
import { saveAs } from 'file-saver';
import { FFmpeg } from '@ffmpeg/ffmpeg';
import { fetchFile, toBlobURL } from '@ffmpeg/util';

declare global {
  interface Window {
    aistudio?: {
      openSelectKey: () => Promise<void>;
      hasSelectedApiKey: () => Promise<boolean>;
    };
  }
}

// Initialize Gemini API
const getGeminiClient = () => {
  const customKey = typeof window !== 'undefined' ? localStorage.getItem('customGeminiKey') : null;
  const apiKey = customKey || 
                 (typeof process !== 'undefined' ? process.env?.API_KEY : undefined) || 
                 import.meta.env.VITE_GEMINI_API_KEY || 
                 (typeof process !== 'undefined' ? process.env?.GEMINI_API_KEY : undefined);
                 
  if (!apiKey || apiKey === 'MISSING_API_KEY') {
    throw new Error('Gemini API-Schlüssel fehlt. Bitte gib deinen eigenen Schlüssel in den Einstellungen ein.');
  }
  
  return new GoogleGenAI({ apiKey });
};

type Scene = {
  id: string;
  text: string;
  imagePrompt: string;
  audioUrl?: string;
  imageUrl?: string;
  status: 'pending' | 'generating' | 'done' | 'error';
  regeneratePrompt?: string;
  comment?: string;
  imageHistory?: string[];
  audioHistory?: string[];
  currentImageIndex?: number;
  currentAudioIndex?: number;
};

// Helper for PCM to WAV
function pcmToWav(pcmData: Uint8Array, sampleRate: number): Blob {
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const dataSize = pcmData.length % 2 === 0 ? pcmData.length : pcmData.length + 1;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeString = (view: DataView, offset: number, string: string) => {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  };

  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeString(view, 36, 'data');
  view.setUint32(40, dataSize, true);

  const pcmView = new Uint8Array(buffer, 44);
  pcmView.set(pcmData);
  if (pcmData.length !== dataSize) {
    pcmView[pcmData.length] = 0;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

function base64ToUint8Array(base64: string): Uint8Array {
  const binaryString = window.atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

// Markdown-Editor mit Live-Vorschau (Toggle)
function QuizMarkdownEditor({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const [preview, setPreview] = React.useState(true);
  const renderMarkdown = (text: string) => {
    return text
      .replace(/^### (.+)$/gm, '<h3 class="text-base font-bold mt-4 mb-1 text-neutral-800">$1</h3>')
      .replace(/^## (.+)$/gm, '<h2 class="text-lg font-bold mt-5 mb-2 text-neutral-900">$1</h2>')
      .replace(/^# (.+)$/gm, '<h1 class="text-xl font-bold mt-6 mb-2 text-neutral-900">$1</h1>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/^- (.+)$/gm, '<li class="ml-4 list-disc">$1</li>')
      .replace(/^\d+\. (.+)$/gm, '<li class="ml-4 list-decimal">$1</li>')
      .replace(/\n\n/g, '</p><p class="mb-2">')
      .replace(/\n/g, '<br/>');
  };
  return (
    <div className="w-full">
      <div className="flex justify-end mb-1 gap-2">
        <button onClick={() => setPreview(false)} className={`text-xs px-3 py-1 rounded-lg font-medium transition-colors ${!preview ? 'bg-indigo-600 text-white' : 'bg-neutral-100 text-neutral-600 hover:bg-neutral-200'}`}>Bearbeiten</button>
        <button onClick={() => setPreview(true)} className={`text-xs px-3 py-1 rounded-lg font-medium transition-colors ${preview ? 'bg-indigo-600 text-white' : 'bg-neutral-100 text-neutral-600 hover:bg-neutral-200'}`}>Vorschau</button>
      </div>
      {preview ? (
        <div
          className="w-full p-4 border border-neutral-200 rounded-xl text-sm text-neutral-700 min-h-[250px] prose max-w-none"
          dangerouslySetInnerHTML={{ __html: '<p class="mb-2">' + renderMarkdown(value) + '</p>' }}
        />
      ) : (
        <textarea
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="w-full p-4 border border-neutral-200 rounded-xl text-sm text-neutral-700 whitespace-pre-wrap resize-y min-h-[250px] outline-none focus:ring-2 focus:ring-indigo-500 font-mono"
        />
      )}
    </div>
  );
}

const savedState = (() => {
  try {
    const saved = localStorage.getItem('ai_video_generator_state');
    if (saved) return JSON.parse(saved);
  } catch (e) {}
  return {};
})();

export default function App() {
  const [step, setStep] = useState<number>(savedState.step || 1);
  const [topic, setTopic] = useState(savedState.topic || '');
  const [targetAudience, setTargetAudience] = useState(savedState.targetAudience || 'kinderfreundlich');
  const [audienceName, setAudienceName] = useState(savedState.audienceName || 'Paula');
  const [audiencePronoun, setAudiencePronoun] = useState(savedState.audiencePronoun || 'du');
  const [characters, setCharacters] = useState<{name: string, description: string}[]>(savedState.characters || [{name: '', description: ''}, {name: '', description: ''}, {name: '', description: ''}]);
  const [presentationStyle, setPresentationStyle] = useState(savedState.presentationStyle || '');
  const [visualStyleKeywords, setVisualStyleKeywords] = useState(savedState.visualStyleKeywords || '');
  const [specialConsiderations, setSpecialConsiderations] = useState(savedState.specialConsiderations || '');
  const [stepPrompts, setStepPrompts] = useState<Record<number, string>>(savedState.stepPrompts || { 1: '', 2: '', 3: '', 4: '' });
  
  const [researchExplanation, setResearchExplanation] = useState(savedState.researchExplanation || '');
  const [learningGoals, setLearningGoals] = useState<string[]>(savedState.learningGoals || ['', '', '']);
  const [contentPoints, setContentPoints] = useState<string>(savedState.contentPoints || '');
  const [scriptVariants, setScriptVariants] = useState<string[]>(savedState.scriptVariants || []);
  const [selectedVariantIndex, setSelectedVariantIndex] = useState<number | null>(savedState.selectedVariantIndex !== undefined ? savedState.selectedVariantIndex : null);
  const [customVariantText, setCustomVariantText] = useState(savedState.customVariantText || '');
  const [sceneCount, setSceneCount] = useState<number>(savedState.sceneCount || 8);

  const [aiProviderText, setAiProviderText] = useState(savedState.aiProviderText || 'gemini');
  const [aiProviderFastText, setAiProviderFastText] = useState(savedState.aiProviderFastText || 'gemini');
  const [aiProviderImage, setAiProviderImage] = useState(
    (savedState.aiProviderImage && savedState.aiProviderImage !== 'gemini') ? savedState.aiProviderImage : 'flux'
  );
  const [aiProviderImageCorrection, setAiProviderImageCorrection] = useState(savedState.aiProviderImageCorrection || 'flux');
  const [aiProviderAudio, setAiProviderAudio] = useState(savedState.aiProviderAudio || 'gemini');

  const [voice, setVoice] = useState(savedState.voice || 'Kore');
  const [imageStyle, setImageStyle] = useState(savedState.imageStyle || 'realistic');
  const [customImageStyle, setCustomImageStyle] = useState(savedState.customImageStyle || '');
  const [styleReferenceImage, setStyleReferenceImage] = useState<string | null>(savedState.styleReferenceImage || null);
  const [stylePreviewImages, setStylePreviewImages] = useState<string[]>([]);
  const [imageModel, setImageModel] = useState(savedState.imageModel || 'gemini-2.5-flash-image');
  const [audioModel, setAudioModel] = useState(savedState.audioModel || 'gemini-2.5-flash-preview-tts');
  const [textModel, setTextModel] = useState(savedState.textModel || 'gemini-3.1-pro-preview');
  const [fastTextModel, setFastTextModel] = useState(savedState.fastTextModel || 'gemini-3.1-flash-lite-preview');
  const [aspectRatio, setAspectRatio] = useState(savedState.aspectRatio || '16:9');
  const [characterDescription, setCharacterDescription] = useState(savedState.characterDescription || '');
  const [deepResearchResult, setDeepResearchResult] = useState(savedState.deepResearchResult || '');
  const [songSuggestions, setSongSuggestions] = useState(savedState.songSuggestions || '');
  const [scenes, setScenes] = useState<Scene[]>(savedState.scenes || []);
  const [videoUrl, setVideoUrl] = useState<string | undefined>(savedState.videoUrl || undefined);
  const [backgroundMusicFile, setBackgroundMusicFile] = useState<File | null>(null);
  const [backgroundMusicUrl, setBackgroundMusicUrl] = useState<string | undefined>(undefined);
  const [isProcessing, setIsProcessing] = useState(false);
  const [progressMessage, setProgressMessage] = useState('');
  const [customGeminiKey, setCustomGeminiKey] = useState(() => {
    return typeof window !== 'undefined' ? localStorage.getItem('customGeminiKey') || '' : '';
  });
  const [openAiKey, setOpenAiKey] = useState(savedState.openAiKey || OPENAI_API_KEY || '');
  const [kimiKey, setKimiKey] = useState(savedState.kimiKey || KIMI_API_KEY || '');
  const [openAiModel, setOpenAiModel] = useState(savedState.openAiModel || 'gpt-5.4');
  const [kimiModel, setKimiModel] = useState(savedState.kimiModel || 'kimi-k2.5');
  const [fluxKey, setFluxKey] = useState(savedState.fluxKey || FLUX_API_KEY || '');
  const [claudeKey, setClaudeKey] = useState(savedState.claudeKey || ANTHROPIC_API_KEY || '');
  const [claudeModel, setClaudeModel] = useState(savedState.claudeModel || 'claude-3-5-haiku-20241022');
  const [alibabaKey, setAlibabaKey] = useState(savedState.alibabaKey || ALIBABA_API_KEY || '');
  const [textModelOverride, setTextModelOverride] = useState(savedState.textModelOverride || '');
  const [fastTextModelOverride, setFastTextModelOverride] = useState(savedState.fastTextModelOverride || '');
  const [imageModelOverride, setImageModelOverride] = useState(savedState.imageModelOverride || '');
  const [audioModelOverride, setAudioModelOverride] = useState(savedState.audioModelOverride || '');
  const [researchFileContent, setResearchFileContent] = useState(savedState.researchFileContent || '');
  const [researchFileName, setResearchFileName] = useState(savedState.researchFileName || '');
  const [styleDropdown1, setStyleDropdown1] = useState(savedState.styleDropdown1 || '');
  const [styleDropdown2, setStyleDropdown2] = useState(savedState.styleDropdown2 || '');
  const [styleFreeText, setStyleFreeText] = useState(savedState.styleFreeText || '');

  // Session-Images: alle in dieser Sitzung generierten Bilder pro Szene (sceneId → url[])
  const [sessionImages, setSessionImages] = useState<Record<string, string[]>>({});
  // Review-Vorschaubilder: im Review-Step generierte Bilder (index → url)
  const [reviewImages, setReviewImages] = useState<Record<number, string>>({});
  const [reviewGenerating, setReviewGenerating] = useState<Record<number, boolean>>({});
  // Galerie-Modal
  const [galleryScene, setGalleryScene] = useState<{id: string, idx: number} | null>(null);
  const [showAdvancedSettings, setShowAdvancedSettings] = useState(false);
  const [fluxModel, setFluxModel] = useState(() => {
    const saved = savedState.fluxModel;
    if (saved === 'flux-2-pro' || saved === 'flux-2-flex' || saved === 'flux-2-dev') return 'flux-2-pro-preview';
    return saved || 'flux-2-pro-preview';
  });
  const [error, setError] = useState<string | null>(null);
  const [validationStatus, setValidationStatus] = useState<Record<string, 'valid' | 'invalid' | 'checking' | null>>({});
  const [songGenerating, setSongGenerating] = useState(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  React.useEffect(() => {
    const state = {
      step, topic, targetAudience, audienceName, audiencePronoun, presentationStyle, specialConsiderations,
      stepPrompts, researchExplanation, learningGoals, contentPoints, scriptVariants, selectedVariantIndex, customVariantText, sceneCount,
      scenes: scenes.map(s => ({
        id: s.id, text: s.text, imagePrompt: s.imagePrompt,
        status: 'pending', regeneratePrompt: s.regeneratePrompt, comment: s.comment
      })),
      deepResearchResult, songSuggestions,
      voice, imageStyle, customImageStyle, characterDescription, imageModel, audioModel, textModel, fastTextModel, kimiModel, aiProviderText, aiProviderFastText, aiProviderImage, aiProviderImageCorrection, aiProviderAudio, styleReferenceImage, videoUrl, openAiKey, kimiKey, fluxKey, fluxModel, claudeKey, claudeModel, alibabaKey, 
      textModelOverride, fastTextModelOverride, imageModelOverride, audioModelOverride, researchFileContent, researchFileName, styleDropdown1, styleDropdown2, styleFreeText,
      aspectRatio
    };
    try {
      localStorage.setItem('ai_video_generator_state', JSON.stringify(state));
      localStorage.setItem('customGeminiKey', customGeminiKey);
    } catch (e) {
      // Try to save a lightweight version without scenes if it fails due to quota
      try {
        const lightweightState = { ...state, scenes: [] };
        localStorage.setItem('ai_video_generator_state', JSON.stringify(lightweightState));
        localStorage.setItem('customGeminiKey', customGeminiKey);
      } catch (e2) {
        // Silently fail if even lightweight state cannot be saved
      }
    }
  }, [
    step, topic, targetAudience, audienceName, audiencePronoun, presentationStyle, specialConsiderations,
    stepPrompts, researchExplanation, learningGoals, contentPoints, scriptVariants, selectedVariantIndex, customVariantText, sceneCount, scenes, deepResearchResult,
    voice, imageStyle, customImageStyle, characterDescription, imageModel, audioModel, textModel, fastTextModel, kimiModel, aiProviderText, aiProviderFastText, aiProviderImage, aiProviderImageCorrection, aiProviderAudio, styleReferenceImage, videoUrl, openAiKey, kimiKey, fluxKey, fluxModel, customGeminiKey, claudeKey, claudeModel, alibabaKey, 
    textModelOverride, fastTextModelOverride, imageModelOverride, audioModelOverride, researchFileContent, researchFileName, styleDropdown1, styleDropdown2, styleFreeText,
    aspectRatio
  ]);

  const handleError = (err: unknown, defaultMessage: string) => {
    console.error(defaultMessage, err);
    let msg = err instanceof Error ? err.message : String(err);
    if (msg.includes('429') || msg.includes('quota') || msg.includes('RESOURCE_EXHAUSTED')) {
      msg = 'API-Limit erreicht (Quota exceeded). Bitte überprüfe deine API-Schlüssel/Billing-Einstellungen oder warte einen Moment.';
    } else if (msg.includes('fetch')) {
      msg = 'Netzwerkfehler. Bitte überprüfe deine Verbindung.';
    }
    setError(`${defaultMessage}: ${msg}`);
    setTimeout(() => setError(null), 8000);
  };

  const extractJson = (str: string) => {
    let clean = str.trim();
    const codeBlockMatch = clean.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
    if (codeBlockMatch) {
      clean = codeBlockMatch[1].trim();
    } else {
      if (clean.startsWith('```json')) clean = clean.replace(/^```json\n?/, '');
      if (clean.startsWith('```')) clean = clean.replace(/^```\n?/, '');
      if (clean.endsWith('```')) clean = clean.replace(/\n?```$/, '');
      clean = clean.trim();
    }

    try {
      JSON.parse(clean);
      return clean;
    } catch (e) {}

    const arrayMatch = clean.match(/\[[\s\S]*\]/);
    if (arrayMatch) {
      try {
        JSON.parse(arrayMatch[0]);
        return arrayMatch[0];
      } catch (e) {}
    }

    const objectMatch = clean.match(/\{[\s\S]*\}/);
    if (objectMatch) {
      try {
        JSON.parse(objectMatch[0]);
        return objectMatch[0];
      } catch (e) {}
    }

    if (clean.includes('{') && clean.includes('}')) {
      const multiObjectMatch = clean.match(/\{[\s\S]*\}/);
      if (multiObjectMatch) {
        const wrapped = `[${multiObjectMatch[0]}]`;
        try {
          JSON.parse(wrapped);
          return wrapped;
        } catch (e) {}
      }
    }

    return clean;
  };

  const parseScenesJson = (jsonStr: string) => {
    const extracted = extractJson(jsonStr);
    let parsed = JSON.parse(extracted);
    if (!Array.isArray(parsed)) {
      if (parsed.scenes && Array.isArray(parsed.scenes)) {
        parsed = parsed.scenes;
      } else {
        parsed = [parsed];
      }
    }
    return parsed;
  };

  const handleExportState = () => {
    const state = {
      step, topic, targetAudience, audienceName, audiencePronoun, presentationStyle, specialConsiderations,
      stepPrompts, researchExplanation, learningGoals, contentPoints, scriptVariants, selectedVariantIndex, customVariantText, sceneCount, scenes, deepResearchResult,
      voice, imageStyle, customImageStyle, characterDescription, imageModel, audioModel, textModel, fastTextModel, openAiModel, kimiModel, aiProviderText, aiProviderFastText, aiProviderImage, aiProviderImageCorrection, aiProviderAudio, styleReferenceImage, videoUrl, openAiKey, kimiKey, fluxKey, fluxModel, claudeKey, claudeModel, alibabaKey, 
      textModelOverride, fastTextModelOverride, imageModelOverride, audioModelOverride, researchFileContent, researchFileName, styleDropdown1, styleDropdown2, styleFreeText,
      aspectRatio
    };
    const safeTopic = topic ? topic.replace(/[^a-z0-9]/gi, '_').toLowerCase().substring(0, 25) : 'video';
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: 'application/json' });
    saveAs(blob, `ai_video_state_${safeTopic}.json`);
  };

  const handleImportState = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const state = JSON.parse(event.target?.result as string);
        if (state.step) setStep(state.step);
        if (state.topic) setTopic(state.topic);
        if (state.targetAudience) setTargetAudience(state.targetAudience);
        if (state.audienceName) setAudienceName(state.audienceName);
        if (state.audiencePronoun) setAudiencePronoun(state.audiencePronoun);
        if (state.presentationStyle) setPresentationStyle(state.presentationStyle);
        if (state.specialConsiderations) setSpecialConsiderations(state.specialConsiderations);
        if (state.stepPrompts) setStepPrompts(state.stepPrompts);
        if (state.researchExplanation) setResearchExplanation(state.researchExplanation);
        if (state.learningGoals) setLearningGoals(state.learningGoals);
        if (state.contentPoints) setContentPoints(state.contentPoints);
        if (state.scriptVariants) setScriptVariants(state.scriptVariants);
        if (state.selectedVariantIndex !== undefined) setSelectedVariantIndex(state.selectedVariantIndex);
        if (state.customVariantText !== undefined) setCustomVariantText(state.customVariantText);
        if (state.sceneCount !== undefined) setSceneCount(state.sceneCount);
        if (state.scenes) setScenes(state.scenes);
        if (state.deepResearchResult) setDeepResearchResult(state.deepResearchResult);
        if (state.voice) setVoice(state.voice);
        if (state.imageStyle) setImageStyle(state.imageStyle);
        if (state.customImageStyle) setCustomImageStyle(state.customImageStyle);
        if (state.characterDescription) setCharacterDescription(state.characterDescription);
        if (state.imageModel) setImageModel(state.imageModel);
        if (state.audioModel) setAudioModel(state.audioModel);
        if (state.textModel) setTextModel(state.textModel);
        if (state.fastTextModel) setFastTextModel(state.fastTextModel);
        if (state.openAiModel) setOpenAiModel(state.openAiModel);
        if (state.aiProviderText) setAiProviderText(state.aiProviderText);
        if (state.aiProviderFastText) setAiProviderFastText(state.aiProviderFastText);
        if (state.aiProviderImage) setAiProviderImage(state.aiProviderImage);
        if (state.aiProviderImageCorrection) setAiProviderImageCorrection(state.aiProviderImageCorrection);
        if (state.aiProviderAudio) setAiProviderAudio(state.aiProviderAudio);
        if (state.styleReferenceImage) setStyleReferenceImage(state.styleReferenceImage);
        if (state.videoUrl) setVideoUrl(state.videoUrl);
        if (state.openAiKey) setOpenAiKey(state.openAiKey);
        if (state.kimiKey) setKimiKey(state.kimiKey);
        if (state.kimiModel) setKimiModel(state.kimiModel);
        if (state.claudeKey) setClaudeKey(state.claudeKey);
        if (state.claudeModel) setClaudeModel(state.claudeModel);
        if (state.alibabaKey) setAlibabaKey(state.alibabaKey);
        if (state.textModelOverride) setTextModelOverride(state.textModelOverride);
        if (state.fastTextModelOverride) setFastTextModelOverride(state.fastTextModelOverride);
        if (state.imageModelOverride) setImageModelOverride(state.imageModelOverride);
        if (state.audioModelOverride) setAudioModelOverride(state.audioModelOverride);
        if (state.researchFileContent) setResearchFileContent(state.researchFileContent);
        if (state.researchFileName) setResearchFileName(state.researchFileName);
        if (state.styleDropdown1) setStyleDropdown1(state.styleDropdown1);
        if (state.styleDropdown2) setStyleDropdown2(state.styleDropdown2);
        if (state.styleFreeText) setStyleFreeText(state.styleFreeText);
        if (state.fluxKey) setFluxKey(state.fluxKey);
        if (state.aspectRatio) setAspectRatio(state.aspectRatio);
        if (state.fluxModel) {
          if (state.fluxModel === 'flux-2-pro' || state.fluxModel === 'flux-2-flex' || state.fluxModel === 'flux-2-dev') {
            setFluxModel('flux-2-pro-preview');
          } else {
            setFluxModel(state.fluxModel);
          }
        }
      } catch (err) {
        handleError(err, "Fehler beim Laden der Datei");
      }
    };
    reader.readAsText(file);
  };

  // Step 1: Research
  const handleResearch = async () => {
    if (!topic) return;
    setIsProcessing(true);
    setProgressMessage('Erstelle Themenübersicht und Varianten...');
    try {
      const researchContext = researchFileContent ? `\n      Zusätzlicher Kontext aus hochgeladenem Dokument (${researchFileName}):\n      ${researchFileContent}\n` : '';
      const prompt = `Recherchiere das Thema "${topic}".${researchContext}
      Zielgruppe: ${targetAudience} ${targetAudience === 'kinderfreundlich' ? `(Ansprache: ${audienceName}, Pronomen: ${audiencePronoun})` : ''}
      Skript-Stil: ${presentationStyle}
      Visueller Stil (Stichworte): ${visualStyleKeywords}
      Besondere Hinweise: ${specialConsiderations}
      Zusätzliche Anweisung: ${stepPrompts[1]}
      
      Erstelle:
      1. 1-3 konkrete Lernziele für dieses Video.
      2. Die wichtigsten Inhalte als Thesen oder Definitionen in Bulletpoints. WICHTIG: Dieser Bereich muss wie ein kurzer wissenschaftlicher Artikel sein, maximale Intelligenz, stichwortartig. Es soll NICHT einfach oder kindlich sein, sondern eine fundierte, detaillierte und hochgradig intelligente Faktensammlung.
      3. Genau 4 kurze Konzepte/Varianten für das Skript:
         - Variante 1: Detektiv-Geschichte (Ein Rätsel muss gelöst werden)
         - Variante 2: Problem & Lösung (Ein Problem wird bestimmt und die Lösung im Thema gefunden)
         - Variante 3: Reise durch das Thema (Eine metaphorische oder reale Reise)
         - Variante 4: Neutral / Sachlich (Klassische Wissensvermittlung)
      4. Schlage 1-3 Charaktere vor, die im Video vorkommen könnten. WICHTIG: Wenn eine Zielgruppe mit Namen (z.B. ${audienceName}) angegeben ist, MUSS dieser Name als Hauptcharakter verwendet werden (z.B. ${audienceName} als Entdeckerin/Protagonistin). Beschreibe ihr Aussehen sehr detailliert, damit eine Bild-KI sie konsistent generieren kann.
      5. Erstelle einen sehr detaillierten, englischen Prompt-Zusatz für den visuellen Stil des Videos basierend auf den Stichworten "${visualStyleKeywords}" (z.B. "cinematic lighting, 3d animation style, vibrant colors, highly detailed").
      
      Antworte im JSON-Format mit folgendem Schema:
      {
        "learningGoals": ["Ziel 1", "Ziel 2", "Ziel 3"],
        "contentPoints": "Thesis 1\nThesis 2\nDefinition...",
        "variants": [
          "Detektiv: ...",
          "Problem/Lösung: ...",
          "Reise: ...",
          "Neutral: ..."
        ],
        "suggestedCharacters": [
          { "name": "...", "description": "..." }
        ],
        "detailedStylePrompt": "..."
      }`;

      let resultStr = await safeGenerateText(prompt, "Du bist ein hilfreicher Assistent für die Erstellung von Video-Skripten. Antworte IMMER mit validem JSON.", undefined, true, true);
      
      // Clean up potential markdown formatting from JSON response
      let cleanResultStr = resultStr.trim();
      if (cleanResultStr.startsWith('```json')) {
        cleanResultStr = cleanResultStr.replace(/^```json\n?/, '').replace(/\n?```$/, '');
      } else if (cleanResultStr.startsWith('```')) {
        cleanResultStr = cleanResultStr.replace(/^```\n?/, '').replace(/\n?```$/, '');
      }
      
      // Fallback for object JSON
      const jsonMatch = cleanResultStr.match(/\{[\s\S]*\}/);
      if (jsonMatch) {
        cleanResultStr = jsonMatch[0];
      }
      
      let result;
      try {
        result = JSON.parse(cleanResultStr);
      } catch (parseError) {
        console.error("Failed to parse JSON from research:", cleanResultStr);
        throw new Error("Die KI hat keine gültige JSON-Antwort geliefert. Bitte versuche es erneut.");
      }
      
      setLearningGoals(result.learningGoals || []);
      setContentPoints(result.contentPoints || '');
      setScriptVariants(result.variants || []);
      if (result.suggestedCharacters && Array.isArray(result.suggestedCharacters)) {
        const chars = result.suggestedCharacters.slice(0, 3);
        while (chars.length < 3) chars.push({ name: '', description: '' });
        setCharacters(chars);
      }
      if (result.detailedStylePrompt) {
        setCustomImageStyle(result.detailedStylePrompt);
        setImageStyle('custom');
      }
      setStep(2);
    } catch (error) {
      handleError(error, 'Fehler bei der Recherche');
    } finally {
      setIsProcessing(false);
    }
  };

  // Step 2: Generate Script
  const handleGenerateScript = async () => {
    setIsProcessing(true);
    setProgressMessage('Erstelle Skript...');
    try {
      const researchContext = researchFileContent ? `\n      Zusätzlicher Kontext aus hochgeladenem Dokument (${researchFileName}):\n      ${researchFileContent}\n` : '';
      const selectedVariantText = selectedVariantIndex === 4
        ? `Eigene Richtung: ${customVariantText}` 
        : (selectedVariantIndex !== null ? scriptVariants[selectedVariantIndex] : 'Keine spezifische Variante gewählt.');
      
      const activeCharacters = characters.filter(c => c.name.trim() !== '');
      const charactersText = activeCharacters.length > 0 
        ? `\n      Charaktere im Video: ${activeCharacters.map(c => `${c.name} (${c.description})`).join(', ')}\n      Verwende diese Charaktere im Skript und beschreibe sie konsistent in den Bild-Prompts.` 
        : '';

      const promptContent = `Erstelle ein Videoskript basierend auf diesen Inhalten:${researchContext}
      Lernziele: ${learningGoals.join(', ')}
      Thesen/Inhalte: ${contentPoints}
      
      Gewähltes Konzept/Variante: ${selectedVariantText}
      
      Zielgruppe: ${targetAudience} ${targetAudience === 'kinderfreundlich' ? `(Ansprache: ${audienceName}, Pronomen: ${audiencePronoun})` : ''}
      Skript-Stil: ${presentationStyle}
      Visueller Stil (für Bild-Prompts): ${visualStyleKeywords}${charactersText}
      Besondere Hinweise: ${specialConsiderations}
      Zusätzliche Anweisung für diesen Schritt: ${stepPrompts[2]}
      
      Teile das Skript in exakt ${sceneCount} kurze Abschnitte (Szenen) auf. Jede Szene sollte etwa 15 Sekunden gesprochenem Text entsprechen (ca. 30-40 Wörter pro Szene), damit häufig die Bilder wechseln.
      Gib das Skript als JSON-Array von Objekten aus. Jedes Objekt muss ein Feld 'text' (der gesprochene Text auf Deutsch) und ein Feld 'imagePrompt' (ein detaillierter englischer Prompt für einen KI-Bildgenerator, um die Szene zu illustrieren) haben.`;

      let jsonStr = await safeGenerateText(promptContent, "Du bist ein Experte für Video-Skripte. Antworte IMMER mit validem JSON.", undefined, true);

      const parsedScenes = parseScenesJson(jsonStr);
      setScenes(parsedScenes.map((s: any, i: number) => ({
        id: `scene-${i}`,
        text: s.text,
        imagePrompt: s.imagePrompt,
        status: 'pending'
      })));
      setStep(3);
    } catch (error) {
      handleError(error, 'Fehler bei der Skripterstellung');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleAddScene = (index: number) => {
    const newScenes = [...scenes];
    const newScene: Scene = {
      id: `scene-${Date.now()}`,
      text: 'Neuer Text...',
      imagePrompt: 'A simple illustration of the topic',
      status: 'pending'
    };
    newScenes.splice(index + 1, 0, newScene);
    setScenes(newScenes);
  };

  const handleDeleteScene = (index: number) => {
    const newScenes = scenes.filter((_, i) => i !== index);
    setScenes(newScenes);
  };

  const handleMoveScene = (index: number, direction: 'up' | 'down') => {
    if (direction === 'up' && index === 0) return;
    if (direction === 'down' && index === scenes.length - 1) return;
    
    const newScenes = [...scenes];
    const targetIndex = direction === 'up' ? index - 1 : index + 1;
    [newScenes[index], newScenes[targetIndex]] = [newScenes[targetIndex], newScenes[index]];
    setScenes(newScenes);
  };

  const handleRefineStyleFromReview = async () => {
    setIsProcessing(true);
    setProgressMessage('Verfeinere visuellen Stil...');
    try {
      const reviewImpulses = scenes.map((s, i) => `Szene ${i+1}: ${s.comment || 'Kein Kommentar'}`).join('\n');
      const prompt = `Basierend auf den folgenden Review-Impulsen (Änderungswünschen) der Nutzer, erstelle eine detaillierte, konsistente Beschreibung für den visuellen Stil der Bilder.
      
      Review-Impulse:
      ${reviewImpulses}
      
      Aktueller visueller Stil (Stichworte): ${visualStyleKeywords}
      Gewählte Stilrichtung: ${styleDropdown1}
      Gewähltes Licht: ${styleDropdown2}
      
      Erstelle eine prägnante, aber detaillierte Stil-Beschreibung (max. 3 Sätze), die für eine Bild-KI (wie Flux oder DALL-E) optimiert ist. Antworte NUR mit der Stil-Beschreibung auf Englisch.`;
      
      const refinedStyle = await safeGenerateText(prompt, "Du bist ein Experte für Prompt-Engineering für Bild-KIs.");
      setStyleFreeText(refinedStyle.trim());
    } catch (error) {
      handleError(error, "Fehler bei der Stil-Verfeinerung");
    } finally {
      setIsProcessing(false);
    }
  };

  const handleUpdateAllScenesWithPrompt = async (globalPrompt: string) => {
    if (!globalPrompt.trim()) return;
    setIsProcessing(true);
    setProgressMessage('Überarbeite alle Szenen basierend auf deinem Wunsch...');
    
    try {
      const promptContent = `Überarbeite das gesamte Skript basierend auf diesem globalen Änderungswunsch: "${globalPrompt}"
      
      Aktuelles Skript:
      ${JSON.stringify(scenes.map(s => ({ id: s.id, text: s.text, imagePrompt: s.imagePrompt })))}
      
      Gib das überarbeitete Skript im exakt gleichen JSON-Format zurück (Array von Objekten mit id, text, imagePrompt).`;

      let jsonStr = await safeGenerateText(promptContent, "Du bist ein Skript-Editor. Antworte IMMER mit validem JSON.", aiProviderFastText, true);

      const parsedScenes = parseScenesJson(jsonStr);
      const newScenes = scenes.map(scene => {
        const updated = parsedScenes.find((s: any) => s.id === scene.id);
        return updated ? { ...scene, text: updated.text, imagePrompt: updated.imagePrompt } : scene;
      });
      setScenes(newScenes);
    } catch (error) {
      handleError(error, 'Fehler bei der globalen Überarbeitung');
    } finally {
      setIsProcessing(false);
    }
  };

  // Step 3.5: Review to Assets (Check spelling and formulation)
  const handleReviewToAssets = async () => {
    // Vorher: reviewImages in Szenen übertragen
    if (Object.keys(reviewImages).length > 0) {
      setScenes(prev => prev.map((s, i) =>
        reviewImages[i] ? { ...s, imageUrl: reviewImages[i] } : s
      ));
    }
    setIsProcessing(true);
    setProgressMessage('Prüfe Rechtschreibung und TTS-Kompatibilität...');
    try {
      const promptContent = `Überprüfe das folgende Skript auf Rechtschreibung, Grammatik und gute Formulierungen. Achte besonders darauf, dass der Text gut von einer Text-to-Speech (TTS) Engine vorgelesen werden kann (z.B. Zahlen ausschreiben, Abkürzungen auflösen).
        
        Zusätzliche Anweisung: ${stepPrompts[3]}
        
        Skript:
        ${JSON.stringify(scenes.map(s => ({ id: s.id, text: s.text, imagePrompt: s.imagePrompt })))}
        
        Gib das korrigierte Skript im exakt gleichen JSON-Format zurück.`;

      let jsonStr = await safeGenerateText(promptContent, "Du bist ein Lektor für Video-Skripte. Antworte IMMER mit validem JSON.", undefined, true);

      const parsedScenes = parseScenesJson(jsonStr);
      
      // Update scenes with corrected text
      const newScenes = scenes.map(scene => {
        const corrected = parsedScenes.find((s: any) => s.id === scene.id);
        return corrected ? { ...scene, text: corrected.text, imagePrompt: corrected.imagePrompt } : scene;
      });
      
      setScenes(newScenes);
      setStep(4);
    } catch (error) {
      handleError(error, 'Fehler bei der Überprüfung. Gehe trotzdem zum nächsten Schritt.');
      setStep(4);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleRegenerateSinglePrompt = async (index: number) => {
    const scene = scenes[index];
    setIsProcessing(true);
    setProgressMessage(`Optimiere Bild-Prompt für Szene ${index + 1}...`);
    try {
      const promptContent = `Erstelle einen detaillierten, englischen Prompt für einen KI-Bildgenerator basierend auf diesem Text. Der Prompt soll nur die visuelle Beschreibung enthalten, keine Einleitung.
        Text: ${scene.text}`;
      
      let newPrompt = await safeGenerateText(promptContent);
      newPrompt = newPrompt.trim() || scene.imagePrompt;
      
      updateScene(index, 'imagePrompt', newPrompt);
    } catch (error) {
      handleError(error, "Fehler beim Generieren des Prompts");
    }
    setIsProcessing(false);
  };

  const handleUpdateCommentedScenes = async () => {
    setIsProcessing(true);
    setProgressMessage('Überarbeite kommentierte Szenen...');
    
    const updatedScenes = [...scenes];
    
    for (let i = 0; i < updatedScenes.length; i++) {
      const scene = updatedScenes[i];
      if (scene.comment && scene.comment.trim() !== '') {
        try {
          const promptContent = `Überarbeite die folgende Szene basierend auf dem Kommentar des Nutzers.
            
            Aktueller Text (Deutsch): ${scene.text}
            Aktueller Bild-Prompt (Englisch): ${scene.imagePrompt}
            Kommentar des Nutzers: ${scene.comment}
            
            Gib das Ergebnis als JSON-Objekt mit den Feldern 'text' und 'imagePrompt' zurück.`;
            
          let jsonStr = await safeGenerateText(promptContent, "Du bist ein Assistent. Antworte IMMER mit validem JSON.", aiProviderFastText, true);
          
          const parsed = JSON.parse(extractJson(jsonStr)); // Here we keep JSON.parse because it's a single object, not an array of scenes
          
          if (parsed.text) updatedScenes[i].text = parsed.text;
          if (parsed.imagePrompt) updatedScenes[i].imagePrompt = parsed.imagePrompt;
          updatedScenes[i].comment = ''; // Clear comment after processing
          
        } catch (error) {
          console.error(`Error updating scene ${i}:`, error);
        }
      }
    }
    
    setScenes(updatedScenes);
    setIsProcessing(false);
  };

  const handleRegenerateAllPrompts = async () => {
    setIsProcessing(true);
    setProgressMessage('Optimiere alle Bild-Prompts...');
    const updatedScenes = [...scenes];
    
    for (let i = 0; i < updatedScenes.length; i++) {
      try {
        const promptContent = `Erstelle einen detaillierten, englischen Prompt für einen KI-Bildgenerator basierend auf diesem Text. Der Prompt soll nur die visuelle Beschreibung enthalten, keine Einleitung.
          Text: ${updatedScenes[i].text}`;
          
        let newPrompt = await safeGenerateText(promptContent, undefined, aiProviderFastText);
        newPrompt = newPrompt.trim() || updatedScenes[i].imagePrompt;
        
        updatedScenes[i].imagePrompt = newPrompt;
      } catch (error) {
        console.error(`Error regenerating prompt for scene ${i}:`, error);
      }
    }
    setScenes(updatedScenes);
    setIsProcessing(false);
  };

  const handleGenerateStyleExample = async () => {
    setIsProcessing(true);
    setProgressMessage('Generiere Beispielbild für den Stil...');
    try {
      const finalImagePrompt = imageStyle === 'none' 
        ? `A beautiful landscape showing a mountain and a lake${customImageStyle ? `, ${customImageStyle}` : ''}`
        : imageStyle === 'custom' 
          ? `A beautiful landscape showing a mountain and a lake. Style: ${customImageStyle}`
          : `A beautiful landscape showing a mountain and a lake. Style: ${imageStyle}${customImageStyle ? `, ${customImageStyle}` : ''}`;

      const imageUrl = await safeGenerateImage(finalImagePrompt);
      setStyleReferenceImage(imageUrl);
    } catch (error) {
      handleError(error, 'Fehler beim Generieren des Beispielbildes');
    }
    setIsProcessing(false);
  };

  const handleDownloadAll = async () => {
    setIsProcessing(true);
    setProgressMessage('Erstelle ZIP-Datei zum Download...');
    try {
      const zip = new JSZip();
      
      // Create a nice HTML document that Word can open
      let htmlContent = `
        <html>
        <head><meta charset="utf-8"><title>Video Assets</title></head>
        <body style="font-family: Arial, sans-serif;">
        <h1>Video Projekt: ${topic}</h1>
        <h2>Zielgruppe: ${targetAudience}</h2>
        <hr/>
        <h3>Skript & Prompts</h3>
      `;
      
      scenes.forEach((scene, i) => {
        htmlContent += `
          <div style="margin-bottom: 20px;">
            <h4>Szene ${i + 1}</h4>
            <p><strong>Text:</strong> ${scene.text}</p>
            <p><strong>Bild-Prompt:</strong> ${scene.imagePrompt}</p>
          </div>
        `;
      });
      
      htmlContent += `
        <hr/>
        <h3>Lernmaterial & Quiz</h3>
        <div style="white-space: pre-wrap;">${deepResearchResult}</div>
        </body>
        </html>
      `;
      
      zip.file("Projekt_Inhalte.html", htmlContent);
      
      // Add images
      const imgFolder = zip.folder("Bilder");
      if (imgFolder) {
        for (let i = 0; i < scenes.length; i++) {
          const scene = scenes[i];
          if (scene.imageUrl) {
            if (scene.imageUrl.startsWith('data:image')) {
              const base64Data = scene.imageUrl.split(',')[1];
              imgFolder.file(`Szene_${i + 1}.jpg`, base64Data, { base64: true });
            } else {
              try {
                const response = await fetch(scene.imageUrl);
                const blob = await response.blob();
                imgFolder.file(`Szene_${i + 1}.jpg`, blob);
              } catch (e) {
                console.error(`Failed to fetch image for scene ${i + 1}`, e);
              }
            }
          }
        }
      }
      
      // Add video if available
      if (videoUrl) {
        const response = await fetch(videoUrl);
        const blob = await response.blob();
        zip.file("Video.mp4", blob);
      }
      
      const content = await zip.generateAsync({ type: "blob" });
      saveAs(content, "AI_Video_Projekt.zip");
    } catch (error) {
      handleError(error, "Fehler beim Erstellen des Downloads");
    }
    setIsProcessing(false);
  };

  // Step 4: Generate Assets
  const handleCheckKeys = async () => {
    const status: Record<string, 'valid' | 'invalid' | 'checking' | null> = { ...validationStatus };
    
    if (customGeminiKey) {
      status.gemini = 'checking';
      setValidationStatus({ ...status });
      const isValid = await validateApiKey('gemini', customGeminiKey);
      status.gemini = isValid ? 'valid' : 'invalid';
      setValidationStatus({ ...status });
    }

    if (openAiKey) {
      status.openai = 'checking';
      setValidationStatus({ ...status });
      const isValid = await validateApiKey('openai', openAiKey);
      status.openai = isValid ? 'valid' : 'invalid';
      setValidationStatus({ ...status });
    }
    
    if (kimiKey) {
      status.kimi = 'checking';
      setValidationStatus({ ...status });
      const isValid = await validateApiKey('kimi', kimiKey);
      status.kimi = isValid ? 'valid' : 'invalid';
      setValidationStatus({ ...status });
    }
    
    if (fluxKey) {
      status.flux = 'checking';
      setValidationStatus({ ...status });
      const isValid = await validateApiKey('flux', fluxKey);
      status.flux = isValid ? 'valid' : 'invalid';
      setValidationStatus({ ...status });
    }

    if (claudeKey) {
      status.claude = 'checking';
      setValidationStatus({ ...status });
      const isValid = await validateApiKey('claude', claudeKey);
      status.claude = isValid ? 'valid' : 'invalid';
      setValidationStatus({ ...status });
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setResearchFileName(file.name);
    const reader = new FileReader();
    reader.onload = (event) => {
      setResearchFileContent(event.target?.result as string);
    };
    if (file.name.endsWith('.pdf')) {
      // For PDF we would need a library, but for now we'll just read as text
      // and hope it's not binary or the user provides text-based files.
      // Realistically, PDF parsing is hard in browser without pdf.js.
      // I'll stick to text-based for now or mention it.
      reader.readAsText(file);
    } else {
      reader.readAsText(file);
    }
  };

  const safeGenerateText = async (prompt: string, systemPrompt?: string, providerOverride?: string, isJson: boolean = false, useSearch: boolean = false, modelOverride?: string): Promise<string> => {
    const currentProvider = providerOverride || aiProviderText;
    const isFast = providerOverride === aiProviderFastText;
    const activeOverride = isFast ? fastTextModelOverride : textModelOverride;
    const defaultModel = isFast ? fastTextModel : textModel;
    
    try {
      if (currentProvider === 'gemini') {
        const config: any = {};
        if (systemPrompt) config.systemInstruction = systemPrompt;
        if (isJson) config.responseMimeType = "application/json";
        if (useSearch) config.tools = [{ googleSearch: {} }];
        
        const response = await getGeminiClient().models.generateContent({
          model: activeOverride || modelOverride || defaultModel,
          contents: prompt,
          config
        });
        return response.text || (isJson ? '{}' : '');
      } else if (currentProvider === 'openai') {
        return await generateTextWithOpenAI(prompt, systemPrompt, openAiKey, activeOverride || modelOverride || openAiModel);
      } else if (currentProvider === 'kimi') {
        return await generateTextWithKimi(prompt, systemPrompt, kimiKey, activeOverride || modelOverride || kimiModel);
      } else if (currentProvider === 'claude') {
        return await generateTextWithClaude(prompt, systemPrompt, claudeKey, activeOverride || modelOverride || claudeModel);
      }
      throw new Error(`Unknown text provider: ${currentProvider}`);
    } catch (error: any) {
      console.warn(`Text generation failed with ${currentProvider}: ${error.message}`);
      // Fallback chain: Kimi -> Claude -> OpenAI -> Gemini
      if (currentProvider === 'kimi') {
        console.warn(`Falling back to Claude for text generation...`);
        return safeGenerateText(prompt, systemPrompt, 'claude', isJson, useSearch, modelOverride);
      } else if (currentProvider === 'claude') {
        console.warn(`Falling back to OpenAI for text generation...`);
        return safeGenerateText(prompt, systemPrompt, 'openai', isJson, useSearch, modelOverride);
      } else if (currentProvider === 'openai') {
        console.warn(`Falling back to Gemini for text generation...`);
        return safeGenerateText(prompt, systemPrompt, 'gemini', isJson, useSearch, modelOverride);
      }
      throw error;
    }
  };

  const safeGenerateAudio = async (text: string, attempt = 1, providerOverride?: string): Promise<string> => {
    const currentProvider = providerOverride || aiProviderAudio;
    try {
      if (currentProvider === 'gemini') {
        const response = await getGeminiClient().models.generateContent({
          model: audioModelOverride || audioModel,
          contents: [{ parts: [{ text }] }],
          config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: voice as any },
              },
            },
          },
        });
        
        const audioPart = response.candidates?.[0]?.content?.parts?.[0]?.inlineData;
        if (audioPart) {
          const audioBytes = base64ToUint8Array(audioPart.data);
          let audioBlob: Blob;
          if (audioPart.mimeType.includes('wav')) {
            audioBlob = new Blob([audioBytes], { type: audioPart.mimeType });
          } else {
            audioBlob = pcmToWav(audioBytes, 24000);
          }
          return URL.createObjectURL(audioBlob);
        }
        throw new Error("No audio data returned from Gemini");
      } else if (currentProvider === 'openai') {
        const audioBlob = await generateAudioWithOpenAI(text, voice, openAiKey, audioModelOverride || openAiModel);
        return URL.createObjectURL(audioBlob);
      } else if (currentProvider === 'qwen') {
        const audioBlob = await generateAudioWithQwen(text, voice, alibabaKey);
        return URL.createObjectURL(audioBlob);
      }
      throw new Error("Unknown audio provider");
    } catch (error: any) {
      if (attempt < 3) {
        console.warn(`Audio generation attempt ${attempt} failed with ${currentProvider}: ${error.message}. Retrying...`);
        await new Promise(resolve => setTimeout(resolve, 2000 * attempt));
        return safeGenerateAudio(text, attempt + 1, currentProvider);
      } else if (currentProvider !== 'gemini') {
        console.warn(`Audio generation failed 3 times with ${currentProvider}. Falling back to Gemini...`);
        return safeGenerateAudio(text, 1, 'gemini');
      }
      throw error;
    }
  };

  const safeGenerateImage = async (prompt: string, attempt = 1, providerOverride?: string, contextImage?: string): Promise<string> => {
    const currentProvider = providerOverride || aiProviderImage;
    try {
      if (currentProvider === 'gemini') {
        const imageParts: any[] = [{ text: prompt }];
        const refImg = contextImage || styleReferenceImage;
        if (refImg) {
          imageParts.push({
            inlineData: {
              data: refImg.split(',')[1],
              mimeType: refImg.split(';')[0].split(':')[1]
            }
          });
          if (contextImage) {
            imageParts[0].text += " (Modify this image based on the prompt while maintaining its core elements)";
          } else {
            imageParts[0].text += " (Use the provided image strictly as a visual style reference)";
          }
        }

        const imgResponse = await getGeminiClient().models.generateContent({
          model: imageModelOverride || imageModel,
          contents: { parts: imageParts },
          config: { imageConfig: { aspectRatio: aspectRatio as any } }
        });
        
        let imgBase64 = '';
        for (const part of imgResponse.candidates?.[0]?.content?.parts || []) {
          if (part.inlineData) {
            imgBase64 = part.inlineData.data;
            break;
          }
        }
        if (imgBase64) return `data:image/jpeg;base64,${imgBase64}`;
        throw new Error("No image data returned from Gemini");
      } else if (currentProvider === 'flux') {
        return await generateImageWithFlux(prompt, aspectRatio, fluxKey, imageModelOverride || fluxModel);
      } else if (currentProvider === 'openai') {
        return await generateImageWithOpenAI(prompt, openAiKey, aspectRatio, imageModelOverride || "dall-e-3");
      }
      throw new Error("Unknown image provider");
    } catch (error: any) {
      if (attempt < 2) { // Try current provider 2 times before falling back
        console.warn(`Image generation attempt ${attempt} failed with ${currentProvider}: ${error.message}. Retrying...`);
        let newPrompt = prompt;
        if (error.message?.includes('content_policy_violation') || error.message?.includes('content filters')) {
          try {
            const rewritePrompt = `The following image generation prompt was blocked by content filters. Please rewrite it to be completely safe, family-friendly, and compliant with strict safety guidelines, while keeping the core visual idea if possible. Return ONLY the rewritten prompt.\n\nPrompt: ${prompt}`;
            newPrompt = await safeGenerateText(rewritePrompt);
            newPrompt = newPrompt.trim() || prompt;
          } catch (e) {
            console.error("Failed to rewrite prompt", e);
          }
        }
        await new Promise(resolve => setTimeout(resolve, 3000 * attempt));
        return safeGenerateImage(newPrompt, attempt + 1, currentProvider);
      } else {
        // Fallback chain: Flux -> OpenAI -> Gemini -> Placeholder
        if (currentProvider === 'flux') {
          console.warn(`Image generation failed with Flux. Falling back to OpenAI...`);
          return safeGenerateImage(prompt, 1, 'openai');
        } else if (currentProvider === 'openai') {
          console.warn(`Image generation failed with OpenAI. Falling back to Gemini...`);
          return safeGenerateImage(prompt, 1, 'gemini');
        } else if (currentProvider === 'gemini') {
          console.warn(`Image generation failed completely with Gemini. Using placeholder image.`);
          return `https://picsum.photos/seed/${encodeURIComponent(prompt.substring(0, 20))}/1920/1080?blur=2`;
        }
      }
      throw error;
    }
  };

  const handleGenerateAssets = async () => {
    setStep(4);
    setIsProcessing(true);
    setProgressMessage('Asset-Generierung gestartet...');
    
    // Mark all as generating
    setScenes(prev => prev.map(s => ({ ...s, status: 'generating' })));

    try {
      // Process in parallel with a concurrency limit of 3
      const concurrencyLimit = 3;
      const tasks = scenes.map((scene, idx) => async () => {
        try {
          let audioUrl = scene.audioUrl;
          let imageUrl = scene.imageUrl;
          
          // 1. Generate Audio (TTS)
          if (!audioUrl) {
            audioUrl = await safeGenerateAudio(scene.text);
          }

          // 2. Generate Image
          if (!imageUrl) {
            const basePrompt = characterDescription 
              ? `${scene.imagePrompt}. Featuring character: ${characterDescription}`
              : scene.imagePrompt;

            const finalImagePrompt = imageStyle === 'none' 
              ? `${basePrompt}${customImageStyle ? `, ${customImageStyle}` : ''}`
              : imageStyle === 'custom' 
                ? `${basePrompt}. Style: ${customImageStyle}`
                : `${basePrompt}. Style: ${imageStyle}${customImageStyle ? `, ${customImageStyle}` : ''}`;

            imageUrl = await safeGenerateImage(finalImagePrompt);
          }
          
          setScenes(prev => {
            const newScenes = [...prev];
            const updatedScene = { ...newScenes[idx] };
            if (audioUrl && !updatedScene.audioUrl) {
              updatedScene.audioUrl = audioUrl;
              updatedScene.audioHistory = [...(updatedScene.audioHistory || []), audioUrl];
              updatedScene.currentAudioIndex = updatedScene.audioHistory.length - 1;
            }
            if (imageUrl && !updatedScene.imageUrl) {
              updatedScene.imageUrl = imageUrl;
              updatedScene.imageHistory = [...(updatedScene.imageHistory || []), imageUrl];
              updatedScene.currentImageIndex = updatedScene.imageHistory.length - 1;
            }
            updatedScene.status = 'done';
            newScenes[idx] = updatedScene;
            return newScenes;
          });
        } catch (error) {
          console.error(`Error generating assets for scene ${idx}:`, error);
          setScenes(prev => {
            const newScenes = [...prev];
            newScenes[idx] = { ...newScenes[idx], status: 'error' };
            return newScenes;
          });
          throw error;
        }
      });

      // Simple pool implementation
      const pool = new Set<Promise<void>>();
      let hasErrors = false;
      
      for (const task of tasks) {
        if (pool.size >= concurrencyLimit) {
          await Promise.race(pool);
        }
        const promise = task().catch(() => { hasErrors = true; });
        pool.add(promise);
        promise.finally(() => pool.delete(promise));
      }
      await Promise.all(pool);
      
      if (hasErrors) {
        setError("Einige Assets konnten nicht generiert werden. Bitte prüfe die Fehler und versuche es erneut.");
      }
    } catch (error) {
      handleError(error, "Fehler bei der Asset-Generierung");
    } finally {
      setIsProcessing(false);
    }
  };

  // Helper: Bild zur Session-Galerie hinzufügen
  const addToSessionImages = (sceneId: string, url: string) => {
    if (!url || url.startsWith('https://picsum')) return; // Placeholder nicht speichern
    setSessionImages(prev => {
      const existing = prev[sceneId] || [];
      if (existing.includes(url)) return prev; // Duplikat verhindern
      return { ...prev, [sceneId]: [url, ...existing].slice(0, 10) }; // Max 10 pro Szene
    });
  };

  // Bild im Review-Step für eine Szene generieren
  const handleGenerateReviewImage = async (index: number) => {
    const scene = scenes[index];
    if (!scene) return;
    setReviewGenerating(prev => ({ ...prev, [index]: true }));
    try {
      const basePrompt = scene.imagePrompt;
      const finalPrompt = imageStyle === 'none'
        ? `${basePrompt}${customImageStyle ? `, ${customImageStyle}` : ''}`
        : imageStyle === 'custom'
          ? `${basePrompt}. Style: ${customImageStyle}`
          : `${basePrompt}. Style: ${imageStyle}${customImageStyle ? `, ${customImageStyle}` : ''}`;
      const url = await safeGenerateImage(finalPrompt);
      setReviewImages(prev => ({ ...prev, [index]: url }));
      addToSessionImages(scene.id, url);
    } catch (err) {
      console.error('Review-Bild Fehler:', err);
    } finally {
      setReviewGenerating(prev => ({ ...prev, [index]: false }));
    }
  };

  const handleRegenerateImage = async (index: number) => {
    const scene = scenes[index];
    if (!scene) return;

    // Vorhandenes Bild für Image Editing merken BEVOR wir es löschen
    const existingImageUrl = scene.imageUrl;

    // Sofort imageUrl löschen damit altes Bild verschwindet
    setScenes(prev => {
      const newScenes = [...prev];
      newScenes[index] = { ...newScenes[index], imageUrl: undefined, status: 'generating' };
      return newScenes;
    });

    try {
      const basePrompt = characterDescription 
        ? `${scene.imagePrompt}. Featuring character: ${characterDescription}`
        : scene.imagePrompt;

      const finalImagePrompt = imageStyle === 'none' 
        ? `${basePrompt}${customImageStyle ? `, ${customImageStyle}` : ''}${scene.regeneratePrompt ? `. User feedback: ${scene.regeneratePrompt}` : ''}`
        : imageStyle === 'custom' 
          ? `${basePrompt}. Style: ${customImageStyle}${scene.regeneratePrompt ? `. User feedback: ${scene.regeneratePrompt}` : ''}`
          : `${basePrompt}. Style: ${imageStyle}${customImageStyle ? `, ${customImageStyle}` : ''}${scene.regeneratePrompt ? `. User feedback: ${scene.regeneratePrompt}` : ''}`;

      let imageUrl: string;
      const isCorrection = aiProviderImageCorrection !== 'none';

      // Image Editing / Correction
      if (
        aiProviderImageCorrection === 'flux' &&
        existingImageUrl &&
        existingImageUrl.startsWith('data:') &&
        fluxKey &&
        typeof editImageWithFlux === 'function'
      ) {
        try {
          console.log('[BildNeu] Flux Image Editing mit vorhandenem Bild...');
          const base64Raw = existingImageUrl.split(',')[1];
          imageUrl = await editImageWithFlux(finalImagePrompt, base64Raw, fluxKey, fluxModel, aspectRatio || '16:9');
        } catch (editErr: any) {
          console.warn('[BildNeu] Flux Image Editing fehlgeschlagen, Fallback auf Text-to-Image:', editErr.message);
          imageUrl = await safeGenerateImage(finalImagePrompt);
        }
      } else if (
        aiProviderImageCorrection === 'gemini' &&
        existingImageUrl &&
        existingImageUrl.startsWith('data:')
      ) {
        try {
          console.log('[BildNeu] Gemini Image Correction mit vorhandenem Bild...');
          imageUrl = await safeGenerateImage(finalImagePrompt, 1, 'gemini', existingImageUrl);
        } catch (editErr: any) {
          console.warn('[BildNeu] Gemini Image Correction fehlgeschlagen, Fallback:', editErr.message);
          imageUrl = await safeGenerateImage(finalImagePrompt);
        }
      } else {
        imageUrl = await safeGenerateImage(finalImagePrompt);
      }
      
      addToSessionImages(scenes[index]?.id || '', imageUrl);
      setScenes(prev => {
        const newScenes = [...prev];
        const updatedScene = { ...newScenes[index] };
        updatedScene.imageUrl = imageUrl;
        updatedScene.imageHistory = [...(updatedScene.imageHistory || []), imageUrl];
        updatedScene.currentImageIndex = updatedScene.imageHistory.length - 1;
        updatedScene.status = 'done';
        newScenes[index] = updatedScene;
        return newScenes;
      });
    } catch (error) {
      console.error(`Error regenerating image for scene ${index}:`, error);
      setScenes(prev => {
        const newScenes = [...prev];
        newScenes[index] = { ...newScenes[index], status: 'error' };
        return newScenes;
      });
    }
  };

  const handleRegenerateAllImages = async () => {
    setIsProcessing(true);
    for (let i = 0; i < scenes.length; i++) {
      setScenes(prev => {
        const newScenes = [...prev];
        newScenes[i] = { ...newScenes[i], status: 'generating' };
        return newScenes;
      });
      setProgressMessage(`Generiere Bild für Szene ${i + 1} von ${scenes.length}...`);
      
      try {
        const scene = scenes[i];
        const basePrompt = characterDescription 
          ? `${scene.imagePrompt}. Featuring character: ${characterDescription}`
          : scene.imagePrompt;

        const finalImagePrompt = imageStyle === 'none' 
          ? `${basePrompt}${customImageStyle ? `, ${customImageStyle}` : ''}`
          : imageStyle === 'custom' 
            ? `${basePrompt}. Style: ${customImageStyle}`
            : `${basePrompt}. Style: ${imageStyle}${customImageStyle ? `, ${customImageStyle}` : ''}`;

        const imageUrl = await safeGenerateImage(finalImagePrompt);
        
        setScenes(prev => {
          const newScenes = [...prev];
          const updatedScene = { ...newScenes[i] };
          updatedScene.imageUrl = imageUrl;
          updatedScene.imageHistory = [...(updatedScene.imageHistory || []), imageUrl];
          updatedScene.currentImageIndex = updatedScene.imageHistory.length - 1;
          updatedScene.status = 'done';
          newScenes[i] = updatedScene;
          return newScenes;
        });
      } catch (error) {
        handleError(error, `Fehler beim Generieren von Bild ${i + 1}`);
        setScenes(prev => {
          const newScenes = [...prev];
          newScenes[i] = { ...newScenes[i], status: 'error' };
          return newScenes;
        });
      }
    }
    setIsProcessing(false);
  };

  const handleRegenerateAudio = async (index: number) => {
    const scene = scenes[index];
    if (!scene) return;

    setScenes(prev => {
      const newScenes = [...prev];
      newScenes[index] = { ...newScenes[index], status: 'generating' };
      return newScenes;
    });

    try {
      const audioUrl = await safeGenerateAudio(scene.text);
      
      setScenes(prev => {
        const newScenes = [...prev];
        const updatedScene = { ...newScenes[index] };
        updatedScene.audioUrl = audioUrl;
        updatedScene.audioHistory = [...(updatedScene.audioHistory || []), audioUrl];
        updatedScene.currentAudioIndex = updatedScene.audioHistory.length - 1;
        updatedScene.status = 'done';
        newScenes[index] = updatedScene;
        return newScenes;
      });
    } catch (error) {
      console.error(`Error regenerating audio for scene ${index}:`, error);
      setScenes(prev => {
        const newScenes = [...prev];
        newScenes[index] = { ...newScenes[index], status: 'error' };
        return newScenes;
      });
    }
  };

  const handleRegenerateAllAudio = async () => {
    setIsProcessing(true);
    for (let i = 0; i < scenes.length; i++) {
      setScenes(prev => {
        const newScenes = [...prev];
        newScenes[i] = { ...newScenes[i], status: 'generating' };
        return newScenes;
      });
      setProgressMessage(`Generiere Audio für Szene ${i + 1} von ${scenes.length}...`);
      
      try {
        const scene = scenes[i];
        const audioUrl = await safeGenerateAudio(scene.text);
        
        setScenes(prev => {
          const newScenes = [...prev];
          const updatedScene = { ...newScenes[i] };
          updatedScene.audioUrl = audioUrl;
          updatedScene.audioHistory = [...(updatedScene.audioHistory || []), audioUrl];
          updatedScene.currentAudioIndex = updatedScene.audioHistory.length - 1;
          updatedScene.status = 'done';
          newScenes[i] = updatedScene;
          return newScenes;
        });
      } catch (error) {
        handleError(error, `Fehler beim Generieren von Audio ${i + 1}`);
        setScenes(prev => {
          const newScenes = [...prev];
          newScenes[i] = { ...newScenes[i], status: 'error' };
          return newScenes;
        });
      }
    }
    setIsProcessing(false);
  };

  const handleGenerateMissingAssets = async () => {
    setIsProcessing(true);
    let hasErrors = false;
    
    for (let i = 0; i < scenes.length; i++) {
      const scene = scenes[i];
      if (!scene.imageUrl || !scene.audioUrl) {
        setScenes(prev => {
          const newScenes = [...prev];
          newScenes[i] = { ...newScenes[i], status: 'generating' };
          return newScenes;
        });
        setProgressMessage(`Generiere fehlende Assets für Szene ${i + 1}...`);
        
        try {
          let audioUrl = scene.audioUrl;
          let imageUrl = scene.imageUrl;

          if (!audioUrl) {
            audioUrl = await safeGenerateAudio(scene.text);
          }

          if (!imageUrl) {
            const basePrompt = characterDescription 
              ? `${scene.imagePrompt}. Featuring character: ${characterDescription}`
              : scene.imagePrompt;

            const finalImagePrompt = imageStyle === 'none' 
              ? `${basePrompt}${customImageStyle ? `, ${customImageStyle}` : ''}`
              : imageStyle === 'custom' 
                ? `${basePrompt}. Style: ${customImageStyle}`
                : `${basePrompt}. Style: ${imageStyle}${customImageStyle ? `, ${customImageStyle}` : ''}`;

            imageUrl = await safeGenerateImage(finalImagePrompt);
          }
          
          setScenes(prev => {
            const newScenes = [...prev];
            const updatedScene = { ...newScenes[i] };
            if (audioUrl && !updatedScene.audioUrl) {
              updatedScene.audioUrl = audioUrl;
              updatedScene.audioHistory = [...(updatedScene.audioHistory || []), audioUrl];
              updatedScene.currentAudioIndex = updatedScene.audioHistory.length - 1;
            }
            if (imageUrl && !updatedScene.imageUrl) {
              updatedScene.imageUrl = imageUrl;
              updatedScene.imageHistory = [...(updatedScene.imageHistory || []), imageUrl];
              updatedScene.currentImageIndex = updatedScene.imageHistory.length - 1;
            }
            updatedScene.status = 'done';
            newScenes[i] = updatedScene;
            return newScenes;
          });
        } catch (error) {
          console.error(`Error generating missing assets for scene ${i}:`, error);
          hasErrors = true;
          setScenes(prev => {
            const newScenes = [...prev];
            newScenes[i] = { ...newScenes[i], status: 'error' };
            return newScenes;
          });
        }
      }
    }
    
    if (hasErrors) {
      setError("Einige Assets konnten nicht generiert werden. Bitte prüfe die Fehler und versuche es erneut.");
    }
    setIsProcessing(false);
  };

  // Helper to convert any URL (blob, data, http) to base64
  const urlToBase64 = async (url: string): Promise<string> => {
    if (url.startsWith('data:')) return url;
    try {
      const response = await fetch(url);
      const blob = await response.blob();
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(reader.result as string);
        reader.onerror = reject;
        reader.readAsDataURL(blob);
      });
    } catch (e) {
      console.error("Failed to convert URL to base64:", url, e);
      throw e;
    }
  };

  // Step 5: Assemble Video
  const handleAssembleVideo = async () => {
    const missingAssets = scenes.filter(s => !s.imageUrl || !s.audioUrl);
    if (missingAssets.length > 0) {
      const confirmRegen = window.confirm(`Es fehlen Assets (Bilder oder Audio) für ${missingAssets.length} Szene(n). Sollen diese jetzt generiert werden?`);
      if (confirmRegen) {
        await handleGenerateMissingAssets();
        return; // Stop here, user can click assemble again
      } else {
        return; // Abort
      }
    }

    setIsProcessing(true);
    setProgressMessage('Initialisiere Video-Rendering...');
    
    try {
      // 1. Init Job
      const initRes = await fetch('/api/video/init', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ aspectRatio, sceneCount: scenes.length })
      });
      if (!initRes.ok) throw new Error('Failed to init video job');
      const { jobId } = await initRes.json();

      // 2. Upload Scenes
      for (let i = 0; i < scenes.length; i++) {
        setProgressMessage(`Lade Szene ${i + 1} von ${scenes.length} hoch...`);
        const scene = scenes[i];
        
        let imageUrl = scene.imageUrl!;
        if (imageUrl.startsWith('http') && !imageUrl.includes('localhost')) {
          try {
            await fetch(imageUrl);
          } catch (e) {
            imageUrl = `/api/proxy/fetch-image?url=${encodeURIComponent(imageUrl)}`;
          }
        }

        const imageBase64 = await urlToBase64(imageUrl);
        const audioBase64 = await urlToBase64(scene.audioUrl!);

        const uploadRes = await fetch('/api/video/upload-scene', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ jobId, sceneIndex: i, imageBase64, audioBase64 })
        });
        if (!uploadRes.ok) throw new Error(`Failed to upload scene ${i + 1}`);
      }

      // 3. Upload Background Music
      if (backgroundMusicFile) {
        setProgressMessage('Lade Hintergrundmusik hoch...');
        const bgMusicBase64 = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onloadend = () => resolve(reader.result as string);
          reader.onerror = reject;
          reader.readAsDataURL(backgroundMusicFile);
        });

        const bgRes = await fetch('/api/video/upload-bg', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ jobId, bgMusicBase64 })
        });
        if (!bgRes.ok) throw new Error('Failed to upload background music');
      }

      // 4. Render Video
      setProgressMessage('Video wird auf dem Server gerendert (Bitte warten, dies kann einige Minuten dauern)...');
      const renderRes = await fetch('/api/video/render', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jobId })
      });

      if (!renderRes.ok) {
        const errData = await renderRes.json().catch(() => ({}));
        throw new Error(errData.error || `Server error: ${renderRes.status}`);
      }

      const data = await renderRes.json();
      setVideoUrl(data.videoUrl);
      
      // Quiz wird jetzt separat generiert (nicht mehr blockierend)
      if (!deepResearchResult) {
        handleGenerateQuiz();
      }

    } catch (error) {
      handleError(error, 'Fehler beim Zusammenstellen des Videos');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleGenerateQuiz = async () => {
    setProgressMessage('Erstelle Lernmaterial (Fragen & Antworten)...');
    try {
      const quizResponse = await getGeminiClient().models.generateContent({
        model: 'gemini-3-flash-preview', // Flash 3.0 – Fallback: gemini-2.5-flash
        contents: `Erstelle basierend auf dem folgenden Skript ein ausführliches Lernmaterial-Dokument.
WICHTIG: Antworte NUR mit dem Lernmaterial. Verwende KEINE Einleitungen wie "Hier ist das Begleitdokument" oder "Hallo Paula". Beginne direkt mit der ersten Überschrift.

TEIL 1: Fragen
Stelle 15 bis 30 offene Fragen, die möglichst alle Fakten aus dem Video abfragen.

TEIL 2: Antworten & Erklärungen
Beantworte die Fragen ausführlich. Liefere zu jeder Antwort genaue Erklärungen, Herkunft der Worte/Namen, weiteren Kontext und konkrete Eselsbrücken.

Skript:
${scenes.map((s, i) => `Szene ${i+1}: ${s.text}`).join('\n')}
`,
      });
      setDeepResearchResult(quizResponse.text || '');
    } catch (e) { handleError(e, 'Fehler bei der Quiz-Generierung'); }
  };

  const handleGenerateSongs = async () => {
    if (songGenerating || scenes.length === 0) return;
    setSongGenerating(true);
    try {
      const songPrompt = `Du bist ein kreativer Songwriter. Erstelle zu folgendem Videothema DREI Varianten des GLEICHEN Lieds.
WICHTIG: Antworte NUR mit dem Liedtext und den Meta-Informationen (Titel, Stil, Melodie). Verwende KEINE Einleitungen wie "Hallo Paula" oder "Hier ist dein Lied". Beginne direkt mit dem ersten Liedtitel.

Thema: "${topic}"
Zielgruppe: ${targetAudience}
${targetAudience === 'kinderfreundlich' ? `Für: ${audienceName}` : ''}

WICHTIG: Alle Fakten und Inhalte aus dem Skript müssen im Lied vorkommen!
Das Lied MUSS sich reimen und muss gut klingen wenn man es singt. Jede Variante ist das gleiche Lied in einem anderen Stil.

Skript-Inhalte:
${scenes.map((s, i) => `Szene ${i+1}: ${s.text}`).join('\n')}

VARIANTE 1: Fröhlich / Upbeat (Kinderlied-Stil, eingängiger Refrain)
VARIANTE 2: Ruhig / Nachdenklich (Ballade, emotionale Tiefe)
VARIANTE 3: Kreativ / Ungewöhnlich (Rap, Spoken Word oder Musical)

Für jede Variante:
1. Liedtitel
2. Stil/Genre
3. Kompletter Text (mind. 3 Strophen + Refrain), der sich sauber reimt
4. Melodie-Hinweise und Tempo für Suno AI`;

      const songResponse = await getGeminiClient().models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: songPrompt,
        config: { systemInstruction: 'Du bist ein erfahrener deutscher Songwriter. Alle Inhalte des Skripts müssen im Lied verarbeitet werden. Achte auf saubere, natürliche Reime. Antworte nur mit dem Liedtext, ohne Einleitung.' }
      });
      setSongSuggestions(songResponse.text || '');
    } catch (e) { handleError(e, 'Fehler bei der Lied-Generierung'); }
    finally { setSongGenerating(false); }
  };

  // Auto-Generierung Songs wenn Step 4 betreten wird
  React.useEffect(() => {
    if (step === 4 && scenes.length > 0 && !songSuggestions && !songGenerating) {
      handleGenerateSongs();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step]);

  const updateScene = (index: number, field: keyof Scene, value: any) => {
    const newScenes = [...scenes];
    newScenes[index] = { ...newScenes[index], [field]: value };
    setScenes(newScenes);
  };

  return (
    <div className="min-h-screen bg-neutral-50 text-neutral-900 font-sans">
      <header className="bg-white border-b border-neutral-200 px-6 py-4 sticky top-0 z-10">
        <div className="max-w-5xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="bg-indigo-600 p-2 rounded-lg text-white">
              <Video size={24} />
            </div>
            <h1 className="text-xl font-semibold tracking-tight">AI Video Generator</h1>
          </div>
          <div className="flex items-center gap-4">
            <button onClick={handleExportState} className="text-sm flex items-center gap-1.5 text-neutral-600 hover:text-indigo-600 font-medium transition-colors">
              <Download size={16}/> Export
            </button>
            <label className="text-sm flex items-center gap-1.5 text-neutral-600 hover:text-indigo-600 font-medium cursor-pointer transition-colors">
              <Upload size={16}/> Import
              <input type="file" accept=".json" className="hidden" onChange={handleImportState} />
            </label>
          </div>
        </div>
      </header>

      {error && (
        <div className="fixed top-20 left-1/2 -translate-x-1/2 z-50 bg-red-50 border border-red-200 text-red-800 px-6 py-4 rounded-xl shadow-lg max-w-2xl w-full flex items-start gap-4 animate-in slide-in-from-top-4">
          <div className="bg-red-100 p-2 rounded-full shrink-0">
            <svg className="w-5 h-5 text-red-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          </div>
          <div className="flex-1">
            <h3 className="font-semibold text-red-900 mb-1">Ein Fehler ist aufgetreten</h3>
            <p className="text-sm text-red-700">{error}</p>
          </div>
          <button onClick={() => setError(null)} className="text-red-500 hover:text-red-700 p-1">
            <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
      )}

      <main className="max-w-5xl mx-auto p-6 py-12">
        
        {/* Progress Stepper */}
        <div className="flex items-center justify-between mb-12 relative">
          <div className="absolute left-0 top-1/2 -translate-y-1/2 w-full h-0.5 bg-neutral-200 -z-10"></div>
          {[
            { num: 1, label: 'Thema & Research', icon: Search },
            { num: 2, label: 'Skript', icon: FileText },
            { num: 3, label: 'Review', icon: CheckCircle2 },
            { num: 4, label: 'Assets & Video', icon: ImageIcon }
          ].map((s) => (
            <div 
              key={s.num} 
              className={`flex flex-col items-center gap-2 bg-neutral-50 px-2 transition-transform ${isProcessing ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer hover:scale-105'}`}
              onClick={() => !isProcessing && setStep(s.num)}
            >
              <div className={`w-10 h-10 rounded-full flex items-center justify-center border-2 transition-colors ${
                step > s.num ? 'bg-indigo-600 border-indigo-600 text-white' :
                step === s.num ? 'bg-white border-indigo-600 text-indigo-600' :
                'bg-white border-neutral-300 text-neutral-400'
              }`}>
                <s.icon size={18} />
              </div>
              <span className={`text-xs font-medium ${step >= s.num ? 'text-neutral-900' : 'text-neutral-400'}`}>
                {s.label}
              </span>
            </div>
          ))}
        </div>

        {/* Loading Overlay */}
        {isProcessing && step !== 4 && (
          <div className="fixed inset-0 bg-white/80 backdrop-blur-sm z-50 flex flex-col items-center justify-center">
            <Loader2 className="w-12 h-12 text-indigo-600 animate-spin mb-4" />
            <p className="text-lg font-medium text-neutral-800">{progressMessage}</p>
          </div>
        )}

        {/* Step 1: Topic Input */}
        {step === 1 && (
          <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-8 max-w-4xl mx-auto">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-2xl font-semibold">Worüber möchtest du ein Video erstellen?</h2>
            </div>
            
            <div className="p-4 bg-neutral-50 rounded-xl border border-neutral-200 mb-6">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold flex items-center gap-2"><Settings size={16}/> KI-Anbieter Einstellungen</h3>
                <button 
                  onClick={() => setShowAdvancedSettings(!showAdvancedSettings)}
                  className="text-xs text-indigo-600 hover:text-indigo-800 font-medium flex items-center gap-1"
                >
                  <Settings size={14} /> {showAdvancedSettings ? 'Erweiterte Einstellungen ausblenden' : 'Erweiterte Einstellungen anzeigen'}
                </button>
              </div>
              
              {showAdvancedSettings && (
                <div className="animate-in fade-in slide-in-from-top-2">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
                    <div className="bg-neutral-50 p-4 rounded-xl border border-neutral-200">
                      <h4 className="font-semibold text-sm mb-3 text-neutral-800">Text & Logik KI</h4>
                      <div className="space-y-4">
                        <div>
                          <label className="block text-xs font-medium text-neutral-700 mb-1">Komplexe Aufgaben (Skript, Recherche)</label>
                          <div className="flex flex-col gap-2">
                            <div className="flex gap-2">
                              <select value={aiProviderText} onChange={e => setAiProviderText(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                <option value="gemini">Google Gemini</option>
                                <option value="openai">OpenAI (ChatGPT)</option>
                                <option value="claude">Anthropic Claude</option>
                                <option value="kimi">Moonshot KIMI</option>
                              </select>
                              {aiProviderText === 'gemini' && (
                                <select value={textModel} onChange={e => setTextModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gemini-3.1-pro-preview">Pro 3.1 (Höchste Qualität)</option>
                                  <option value="gemini-3-flash-preview">Flash 3.0 (Standard)</option>
                                  <option value="gemini-3.1-flash-lite-preview">Flash 3.1 Lite (Effizient)</option>
                                </select>
                              )}
                              {aiProviderText === 'openai' && (
                                <select value={openAiModel} onChange={e => setOpenAiModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gpt-4o">GPT-4o (Standard)</option>
                                  <option value="gpt-4o-mini">GPT-4o mini (Schnell)</option>
                                  <option value="gpt-4.5-preview">GPT-4.5 Preview</option>
                                </select>
                              )}
                              {aiProviderText === 'kimi' && (
                                <select value={kimiModel} onChange={e => setKimiModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="kimi-k2.5">Kimi K2.5 (Aktuell)</option>
                                  <option value="kimi-k2-turbo-preview">Kimi K2 Turbo (Empfohlen)</option>
                                  <option value="kimi-k2-thinking">Kimi K2 Thinking</option>
                                  <option value="kimi-k2-thinking-turbo">Kimi K2 Thinking Turbo</option>
                                  <option value="moonshot-v1-8k">v1-8k (Legacy)</option>
                                </select>
                              )}
                              {aiProviderText === 'claude' && (
                                <select value={claudeModel} onChange={e => setClaudeModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="claude-3-7-sonnet-20250219">Claude 3.7 Sonnet (Empfohlen)</option>
                                  <option value="claude-3-5-sonnet-20241022">Claude 3.5 Sonnet</option>
                                  <option value="claude-3-5-haiku-20241022">Claude 3.5 Haiku</option>
                                </select>
                              )}
                            </div>
                            <input 
                              type="text"
                              value={textModelOverride}
                              onChange={e => setTextModelOverride(e.target.value)}
                              placeholder="Modell-ID überschreiben (z.B. sonnet-4.7)"
                              className="w-full p-2 text-xs border rounded-lg outline-none bg-white italic"
                            />
                          </div>
                        </div>
                        <div>
                          <label className="block text-xs font-medium text-neutral-700 mb-1">Schnelle Aufgaben (Korrektur, Prompts)</label>
                          <div className="flex flex-col gap-2">
                            <div className="flex gap-2">
                              <select value={aiProviderFastText} onChange={e => setAiProviderFastText(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                <option value="gemini">Google Gemini</option>
                                <option value="openai">OpenAI (ChatGPT)</option>
                                <option value="claude">Anthropic Claude</option>
                                <option value="kimi">Moonshot KIMI</option>
                              </select>
                              {aiProviderFastText === 'gemini' && (
                                <select value={fastTextModel} onChange={e => setFastTextModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gemini-3.1-flash-lite-preview">Flash 3.1 Lite (Schnell & Günstig)</option>
                                  <option value="gemini-3-flash-preview">Flash 3.0 (Standard)</option>
                                </select>
                              )}
                              {aiProviderFastText === 'openai' && (
                                <select value={openAiModel} onChange={e => setOpenAiModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gpt-4o-mini">GPT-4o mini (Schnell)</option>
                                  <option value="gpt-4o">GPT-4o (Standard)</option>
                                </select>
                              )}
                              {aiProviderFastText === 'claude' && (
                                <select value={claudeModel} onChange={e => setClaudeModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="claude-3-5-haiku-20241022">Claude 3.5 Haiku</option>
                                  <option value="claude-3-haiku-20240307">Claude 3 Haiku</option>
                                </select>
                              )}
                              {aiProviderFastText === 'kimi' && (
                                <select value={kimiModel} onChange={e => setKimiModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="kimi-k2.5">Kimi K2.5</option>
                                  <option value="kimi-k2-turbo-preview">Kimi K2 Turbo</option>
                                </select>
                              )}
                            </div>
                            <input 
                              type="text"
                              value={fastTextModelOverride}
                              onChange={e => setFastTextModelOverride(e.target.value)}
                              placeholder="Modell-ID überschreiben"
                              className="w-full p-2 text-xs border rounded-lg outline-none bg-white italic"
                            />
                          </div>
                        </div>
                      </div>
                    </div>

                    <div className="bg-neutral-50 p-4 rounded-xl border border-neutral-200">
                      <h4 className="font-semibold text-sm mb-3 text-neutral-800">Bild & Audio KI</h4>
                      <div className="space-y-4">
                        <div>
                          <label className="block text-xs font-medium text-neutral-700 mb-1">Bild-Generierung (Text-zu-Bild)</label>
                          <div className="flex flex-col gap-2">
                            <div className="flex gap-2">
                              <select value={aiProviderImage} onChange={e => setAiProviderImage(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                <option value="gemini">Google Gemini</option>
                                <option value="openai">OpenAI (DALL-E 3)</option>
                              </select>
                              {aiProviderImage === 'gemini' && (
                                <select value={imageModel} onChange={e => setImageModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gemini-2.5-flash-image">Flash Image (Schnell)</option>
                                  <option value="gemini-3.1-flash-image-preview">Flash 3.1 Image (Qualität)</option>
                                </select>
                              )}
                            </div>
                            <input 
                              type="text"
                              value={imageModelOverride}
                              onChange={e => setImageModelOverride(e.target.value)}
                              placeholder="Modell-ID überschreiben"
                              className="w-full p-2 text-xs border rounded-lg outline-none bg-white italic"
                            />
                          </div>
                        </div>
                        <div>
                          <label className="block text-xs font-medium text-neutral-700 mb-1">Bild-Korrektur (In-Context)</label>
                          <div className="flex flex-col gap-2">
                            <div className="flex gap-2">
                              <select value={aiProviderImageCorrection} onChange={e => setAiProviderImageCorrection(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                <option value="gemini">Google Gemini</option>
                                <option value="openai">OpenAI (DALL-E 3)</option>
                              </select>
                              {aiProviderImageCorrection === 'gemini' && (
                                <select value={imageModel} onChange={e => setImageModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gemini-2.5-flash-image">Flash Image (Schnell)</option>
                                  <option value="gemini-3.1-flash-image-preview">Flash 3.1 Image (Qualität)</option>
                                </select>
                              )}
                            </div>
                          </div>
                        </div>
                        <div>
                          <label className="block text-xs font-medium text-neutral-700 mb-1">Audio-Generierung (Sprache)</label>
                          <div className="flex flex-col gap-2">
                            <div className="flex gap-2">
                              <select value={aiProviderAudio} onChange={e => setAiProviderAudio(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                <option value="gemini">Google Gemini</option>
                                <option value="openai">OpenAI (TTS)</option>
                              </select>
                              {aiProviderAudio === 'gemini' && (
                                <select value={audioModel} onChange={e => setAudioModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="gemini-2.5-flash-preview-tts">Gemini 2.5 Flash TTS</option>
                                </select>
                              )}
                              {aiProviderAudio === 'openai' && (
                                <select value={openAiModel} onChange={e => setOpenAiModel(e.target.value)} className="w-1/2 p-2 text-sm border rounded-lg outline-none bg-white">
                                  <option value="tts-1">TTS-1 (Schnell)</option>
                                  <option value="tts-1-hd">TTS-1 HD (Qualität)</option>
                                </select>
                              )}
                            </div>
                            <input 
                              type="text"
                              value={audioModelOverride}
                              onChange={e => setAudioModelOverride(e.target.value)}
                              placeholder="Modell-ID überschreiben"
                              className="w-full p-2 text-xs border rounded-lg outline-none bg-white italic"
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                  <div className="mt-4 p-3 bg-blue-50 border border-blue-200 rounded-lg">
                <p className="text-xs text-blue-800 font-medium mb-2">Gemini API-Schlüssel (für höhere Limits / eigene Abrechnung):</p>
                <div className="flex flex-col gap-2">
                  <div className="flex items-center gap-2">
                    <button 
                      onClick={async () => {
                        if (window.aistudio && window.aistudio.openSelectKey) {
                          await window.aistudio.openSelectKey();
                        } else {
                          alert("API Key Auswahl ist in dieser Umgebung nicht verfügbar.");
                        }
                      }}
                      className="px-3 py-1.5 bg-blue-600 text-white text-xs rounded hover:bg-blue-700 transition-colors"
                    >
                      Eigenen Gemini Key auswählen (AI Studio)
                    </button>
                    <span className="text-xs text-blue-600">
                      (Empfohlen bei "Quota exceeded" Fehlern)
                    </span>
                  </div>
                  <div className="flex items-center gap-2 mt-2">
                    <label className="text-xs text-blue-900 w-24">Manueller Key:</label>
                    <div className="flex-1 flex items-center gap-1">
                      <input 
                        type="password" 
                        value={customGeminiKey} 
                        onChange={e => setCustomGeminiKey(e.target.value)} 
                        placeholder="AIzaSy..." 
                        className="flex-1 p-1.5 text-xs border border-blue-300 rounded outline-none focus:ring-1 focus:ring-blue-500 bg-white"
                      />
                      {validationStatus.gemini === 'valid' && <CheckCircle2 size={14} className="text-green-600" />}
                      {validationStatus.gemini === 'invalid' && <X size={14} className="text-red-600" />}
                      {validationStatus.gemini === 'checking' && <Loader2 size={14} className="animate-spin text-blue-600" />}
                    </div>
                  </div>
                  <p className="text-[10px] text-blue-700 mt-1">
                    Hinweis: Wenn ein manueller Key eingegeben wird, wird dieser bevorzugt verwendet.
                  </p>
                </div>
              </div>

              {(aiProviderText !== 'gemini' || aiProviderFastText !== 'gemini' || aiProviderImage !== 'gemini' || aiProviderAudio !== 'gemini') && (
                <div className="mt-4 p-3 bg-amber-50 border border-amber-200 rounded-lg">
                  <p className="text-xs text-amber-800 font-medium mb-2">API-Schlüssel für Drittanbieter (werden nur lokal im Browser gespeichert):</p>
                  <div className="space-y-2">
                    {(aiProviderText === 'openai' || aiProviderFastText === 'openai' || aiProviderAudio === 'openai' || aiProviderImage === 'openai') && (
                      <div className="flex items-center gap-2">
                        <label className="text-xs text-amber-900 w-24">OpenAI Key:</label>
                        <div className="flex-1 flex items-center gap-1">
                          <input 
                            type="password" 
                            value={openAiKey} 
                            onChange={e => setOpenAiKey(e.target.value)} 
                            placeholder="sk-..." 
                            className="flex-1 p-1.5 text-xs border border-amber-300 rounded outline-none focus:ring-1 focus:ring-amber-500 bg-white"
                          />
                          {validationStatus.openai === 'valid' && <CheckCircle2 size={14} className="text-green-600" />}
                          {validationStatus.openai === 'invalid' && <X size={14} className="text-red-600" />}
                          {validationStatus.openai === 'checking' && <Loader2 size={14} className="animate-spin text-amber-600" />}
                        </div>
                      </div>
                    )}
                    {aiProviderImage === 'flux' && (
                      <div className="flex items-center gap-2">
                        <label className="text-xs text-amber-900 w-24">Flux Key:</label>
                        <div className="flex-1 flex items-center gap-1">
                          <input 
                            type="password" 
                            value={fluxKey} 
                            onChange={e => setFluxKey(e.target.value)} 
                            placeholder="BFL API Key..." 
                            className="flex-1 p-1.5 text-xs border border-amber-300 rounded outline-none focus:ring-1 focus:ring-amber-500 bg-white"
                          />
                          {validationStatus.flux === 'valid' && <CheckCircle2 size={14} className="text-green-600" />}
                          {validationStatus.flux === 'invalid' && <X size={14} className="text-red-600" />}
                          {validationStatus.flux === 'checking' && <Loader2 size={14} className="animate-spin text-amber-600" />}
                        </div>
                      </div>
                    )}
                    {(aiProviderText === 'kimi' || aiProviderFastText === 'kimi') && (
                      <div className="flex items-center gap-2">
                        <label className="text-xs text-amber-900 w-24">Kimi Key:</label>
                        <div className="flex-1 flex items-center gap-1">
                          <input 
                            type="password" 
                            value={kimiKey} 
                            onChange={e => setKimiKey(e.target.value)} 
                            placeholder="sk-..." 
                            className="flex-1 p-1.5 text-xs border border-amber-300 rounded outline-none focus:ring-1 focus:ring-amber-500 bg-white"
                          />
                          {validationStatus.kimi === 'valid' && <CheckCircle2 size={14} className="text-green-600" />}
                          {validationStatus.kimi === 'invalid' && <X size={14} className="text-red-600" />}
                          {validationStatus.kimi === 'checking' && <Loader2 size={14} className="animate-spin text-amber-600" />}
                        </div>
                      </div>
                    )}
                    {(aiProviderText === 'claude' || aiProviderFastText === 'claude') && (
                      <div className="flex items-center gap-2">
                        <label className="text-xs text-amber-900 w-24">Claude Key:</label>
                        <div className="flex-1 flex items-center gap-1">
                          <input 
                            type="password" 
                            value={claudeKey} 
                            onChange={e => setClaudeKey(e.target.value)} 
                            placeholder="sk-ant-..." 
                            className="flex-1 p-1.5 text-xs border border-amber-300 rounded outline-none focus:ring-1 focus:ring-amber-500 bg-white"
                          />
                          {validationStatus.claude === 'valid' && <CheckCircle2 size={14} className="text-green-600" />}
                          {validationStatus.claude === 'invalid' && <X size={14} className="text-red-600" />}
                          {validationStatus.claude === 'checking' && <Loader2 size={14} className="animate-spin text-amber-600" />}
                        </div>
                      </div>
                    )}
                    {aiProviderAudio === 'qwen' && (
                      <div className="flex items-center gap-2">
                        <label className="text-xs text-amber-900 w-24">Alibaba Key:</label>
                        <div className="flex-1 flex items-center gap-1">
                          <input 
                            type="password" 
                            value={alibabaKey} 
                            onChange={e => setAlibabaKey(e.target.value)} 
                            placeholder="sk-..." 
                            className="flex-1 p-1.5 text-xs border border-amber-300 rounded outline-none focus:ring-1 focus:ring-amber-500 bg-white"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
              
              <button 
                onClick={handleCheckKeys}
                disabled={isProcessing}
                className="w-full mt-4 py-2 text-xs bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium rounded-lg transition-colors flex items-center justify-center gap-2 border border-neutral-300"
              >
                <RefreshCw size={14} className={Object.values(validationStatus).includes('checking') ? 'animate-spin' : ''} />
                Alle eingegebenen API-Keys prüfen
              </button>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-6">
              <div>
                <label className="block text-sm font-medium text-neutral-700 mb-2">Für wen? (Zielgruppe)</label>
                <select value={targetAudience} onChange={e => setTargetAudience(e.target.value)} className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500">
                  <option value="kinderfreundlich">Kinderfreundlich</option>
                  <option value="neutral">Neutral / Allgemein</option>
                  <option value="sachlich">Sachlich / Professionell</option>
                </select>
                {targetAudience === 'kinderfreundlich' && (
                  <div className="flex gap-2 mt-2">
                    <input type="text" value={audienceName} onChange={e => setAudienceName(e.target.value)} placeholder="Name (z.B. Paula)" className="w-1/2 p-2 text-sm border rounded-lg outline-none focus:ring-2 focus:ring-indigo-500" />
                    <input type="text" value={audiencePronoun} onChange={e => setAudiencePronoun(e.target.value)} placeholder="Pronomen (z.B. du)" className="w-1/2 p-2 text-sm border rounded-lg outline-none focus:ring-2 focus:ring-indigo-500" />
                  </div>
                )}
              </div>
              <div>
                <label className="block text-sm font-medium text-neutral-700 mb-2">Skript-Stil</label>
                <input type="text" value={presentationStyle} onChange={e => setPresentationStyle(e.target.value)} placeholder="z.B. Märchenhaft, Dokumentarisch..." className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500" />
              </div>
              <div>
                <label className="block text-sm font-medium text-neutral-700 mb-2">Visueller Stil (Stichworte)</label>
                <input type="text" value={visualStyleKeywords} onChange={e => setVisualStyleKeywords(e.target.value)} placeholder="z.B. 3D Animation, Pixar, bunt..." className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500" />
              </div>
              <div>
                <label className="block text-sm font-medium text-neutral-700 mb-2">Besondere Hinweise</label>
                <input type="text" value={specialConsiderations} onChange={e => setSpecialConsiderations(e.target.value)} placeholder="Was ist bei dem Thema zu bedenken?" className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500" />
              </div>
            </div>

            <div className="mb-6">
              <label className="block text-sm font-medium text-neutral-700 mb-2">Thema des Videos</label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  placeholder="z.B. Die Geschichte der künstlichen Intelligenz"
                  className="flex-1 px-4 py-3 rounded-xl border border-neutral-300 focus:ring-2 focus:ring-indigo-500 outline-none transition-all text-lg"
                  onKeyDown={(e) => e.key === 'Enter' && handleResearch()}
                />
                <div className="relative">
                  <input
                    type="file"
                    id="research-upload"
                    className="hidden"
                    onChange={handleFileUpload}
                    accept=".pdf,.md,.txt,.doc,.docx"
                  />
                  <label
                    htmlFor="research-upload"
                    className="h-full px-4 flex items-center justify-center bg-neutral-100 hover:bg-neutral-200 text-neutral-600 rounded-xl border border-neutral-300 cursor-pointer transition-colors"
                    title="Recherche-Dokument hochladen (PDF, MD, Text)"
                  >
                    <FileUp size={20} />
                  </label>
                </div>
              </div>
              {researchFileName && (
                <div className="mt-2 flex items-center gap-2 text-xs text-indigo-600 font-medium bg-indigo-50 p-2 rounded-lg border border-indigo-100">
                  <FileText size={14} /> {researchFileName}
                  <button onClick={() => { setResearchFileName(''); setResearchFileContent(''); }} className="text-red-500 hover:text-red-700 ml-auto"><X size={14}/></button>
                </div>
              )}
            </div>
            
            <div className="mb-8">
              <label className="block text-sm font-medium text-neutral-700 mb-2">Zusätzlicher freier Prompt (Optional)</label>
              <textarea 
                value={stepPrompts[1]} 
                onChange={e => setStepPrompts({...stepPrompts, 1: e.target.value})} 
                placeholder="Weitere Anweisungen für die Recherche..." 
                className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500" 
                rows={2} 
              />
            </div>
            
            <div className="flex flex-col sm:flex-row gap-3">
              <button
                onClick={handleResearch}
                disabled={!topic || isProcessing}
                className="flex-1 bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-3 px-6 rounded-xl transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
              >
                Recherche & Varianten erstellen <ArrowRight size={18} />
              </button>
              <button
                onClick={() => setStep(2)}
                disabled={isProcessing}
                className="flex-1 bg-white hover:bg-neutral-50 text-neutral-700 border border-neutral-300 font-medium py-3 px-6 rounded-xl transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
              >
                Direkt zum Skript <ArrowRight size={18} />
              </button>
            </div>
          </div>
        )}

        {/* Step 2: Script Generation */}
        {step === 2 && (
          <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-8 max-w-4xl mx-auto">
            <div className="flex justify-between items-center mb-6">
              <button
                onClick={() => setStep(1)}
                disabled={isProcessing}
                className="text-neutral-500 hover:text-neutral-900 font-medium py-2 px-4 rounded-xl transition-colors flex items-center gap-2"
              >
                <ArrowRight size={18} className="rotate-180" /> Zurück
              </button>
            </div>
            
            <h2 className="text-2xl font-semibold mb-6">Inhalt & Varianten</h2>
            
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mb-8">
              <div>
                <h3 className="text-lg font-medium mb-2">Lernziele</h3>
                <div className="space-y-2">
                  {learningGoals.map((goal, idx) => (
                    <input
                      key={idx}
                      type="text"
                      value={goal}
                      onChange={(e) => {
                        const newGoals = [...learningGoals];
                        newGoals[idx] = e.target.value;
                        setLearningGoals(newGoals);
                      }}
                      placeholder={`Lernziel ${idx + 1}...`}
                      className="w-full p-2 text-sm border border-neutral-200 rounded-lg outline-none focus:ring-2 focus:ring-indigo-500"
                    />
                  ))}
                </div>
              </div>
              <div>
                <h3 className="text-lg font-medium mb-2">Inhalte (Thesen / Definitionen)</h3>
                <textarea
                  value={contentPoints}
                  onChange={(e) => setContentPoints(e.target.value)}
                  placeholder="Bulletpoints der wichtigsten Inhalte..."
                  className="w-full p-3 bg-neutral-50 border border-neutral-200 rounded-xl text-sm text-neutral-700 outline-none focus:ring-2 focus:ring-indigo-500 resize-y min-h-[120px]"
                />
              </div>
            </div>

            <div className="mb-8">
              <h3 className="text-lg font-medium mb-3">Wähle eine Variante für die Umsetzung:</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
                {scriptVariants.map((variant, idx) => (
                  <div 
                    key={idx}
                    onClick={() => setSelectedVariantIndex(idx)}
                    className={`p-4 rounded-xl border cursor-pointer transition-all flex flex-col ${selectedVariantIndex === idx ? 'border-indigo-500 bg-indigo-50 shadow-md' : 'border-neutral-200 hover:border-indigo-300'}`}
                  >
                    <div className="font-medium text-indigo-900 mb-1 text-xs uppercase tracking-wider">
                      {idx === 0 ? 'Detektiv' : idx === 1 ? 'Problem/Lösung' : idx === 2 ? 'Reise' : 'Neutral'}
                    </div>
                    {selectedVariantIndex === idx ? (
                      <textarea
                        value={variant}
                        onChange={(e) => {
                          const newVariants = [...scriptVariants];
                          newVariants[idx] = e.target.value;
                          setScriptVariants(newVariants);
                        }}
                        className="w-full p-2 mt-1 text-xs border border-indigo-200 rounded-lg outline-none focus:ring-2 focus:ring-indigo-500 flex-1 min-h-[150px] resize-y bg-white"
                        onClick={(e) => e.stopPropagation()}
                      />
                    ) : (
                      <p className="text-xs text-neutral-600 whitespace-pre-wrap">{variant}</p>
                    )}
                  </div>
                ))}
                <div 
                  onClick={() => setSelectedVariantIndex(4)}
                  className={`p-4 rounded-xl border cursor-pointer transition-all flex flex-col ${selectedVariantIndex === 4 ? 'border-indigo-500 bg-indigo-50 shadow-md' : 'border-neutral-200 hover:border-indigo-300'}`}
                >
                  <div className="font-medium text-indigo-900 mb-1 text-xs uppercase tracking-wider">Eigene Richtung</div>
                  {selectedVariantIndex === 4 ? (
                    <textarea
                      value={customVariantText}
                      onChange={(e) => setCustomVariantText(e.target.value)}
                      placeholder="Grobe Richtung hier eingeben..."
                      className="w-full p-2 mt-1 text-xs border border-indigo-200 rounded-lg outline-none focus:ring-2 focus:ring-indigo-500 flex-1 min-h-[150px] resize-y bg-white"
                      onClick={(e) => e.stopPropagation()}
                    />
                  ) : (
                    <p className="text-xs text-neutral-600">Eigene grobe Richtung vorgeben.</p>
                  )}
                </div>
              </div>
            </div>

            <div className="mb-8 p-5 bg-neutral-50 rounded-xl border border-neutral-200">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-medium">Charaktere (Optional)</h3>
                <span className="text-xs text-neutral-500 bg-white px-2 py-1 rounded border border-neutral-200">Werden in Bild-Prompts verwendet</span>
              </div>
              <p className="text-sm text-neutral-600 mb-4">Definiere bis zu 3 Charaktere, die im Video vorkommen sollen. Die KI hat bereits Vorschläge gemacht, du kannst diese aber anpassen.</p>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {characters.map((char, idx) => (
                  <div key={idx} className="flex flex-col gap-2 bg-white p-3 rounded-lg border border-neutral-200">
                    <input 
                      type="text" 
                      value={char.name} 
                      onChange={e => {
                        const newChars = [...characters];
                        newChars[idx].name = e.target.value;
                        setCharacters(newChars);
                      }} 
                      placeholder={`Name (z.B. Odin)`} 
                      className="w-full p-2 text-sm border rounded-lg outline-none focus:ring-2 focus:ring-indigo-500" 
                    />
                    <textarea 
                      value={char.description} 
                      onChange={e => {
                        const newChars = [...characters];
                        newChars[idx].description = e.target.value;
                        setCharacters(newChars);
                      }} 
                      placeholder={`Aussehen (z.B. kleiner Hund, braunes Fell...)`} 
                      className="w-full p-2 text-sm border rounded-lg outline-none focus:ring-2 focus:ring-indigo-500 resize-y min-h-[80px]" 
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
              <div>
                <label className="block text-sm font-medium text-neutral-700 mb-2">Anzahl der Szenen: {sceneCount}</label>
                <div className="flex items-center gap-4">
                  <span className="text-xs text-neutral-500">4</span>
                  <input 
                    type="range" 
                    min="4" 
                    max="20" 
                    value={sceneCount} 
                    onChange={e => setSceneCount(parseInt(e.target.value))} 
                    className="flex-1 accent-indigo-600" 
                  />
                  <span className="text-xs text-neutral-500">20</span>
                </div>
                <p className="text-xs text-neutral-500 mt-2">Bestimmt die Länge des Videos und die Ausführlichkeit der Inhalte.</p>
              </div>
              <div>
                <label className="block text-sm font-medium text-neutral-700 mb-2">Zusätzlicher freier Prompt für die Skripterstellung (Optional)</label>
                <textarea 
                  value={stepPrompts[2]} 
                  onChange={e => setStepPrompts({...stepPrompts, 2: e.target.value})} 
                  placeholder="Besondere Wünsche für das Skript..." 
                  className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500" 
                  rows={2} 
                />
              </div>
            </div>

            <button
              onClick={handleGenerateScript}
              disabled={isProcessing || selectedVariantIndex === null}
              className="w-full bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-3 px-6 rounded-xl transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
            >
              Skript generieren <ArrowRight size={18} />
            </button>
          </div>
        )}

        {/* Step 3: Review Script */}
        {step === 3 && (
          <div className="space-y-6">
            <button
              onClick={() => setStep(2)}
              disabled={isProcessing}
              className="text-neutral-500 hover:text-neutral-900 font-medium py-2 px-4 rounded-xl transition-colors flex items-center gap-2 mb-4"
            >
              <ArrowRight size={18} className="rotate-180" /> Zurück
            </button>
            <div className="flex items-center justify-between mb-6">
              <div>
                <h2 className="text-2xl font-semibold">Skript Review</h2>
                <p className="text-neutral-500">Überprüfe und bearbeite den Text und die Bild-Prompts.</p>
              </div>
              <button
                onClick={handleReviewToAssets}
                className="bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2"
              >
                Prüfen & Assets generieren <ArrowRight size={18} />
              </button>
            </div>
            
            <div className="mb-8">
              <label className="block text-sm font-medium text-neutral-700 mb-2">Zusätzlicher freier Prompt für die Überprüfung (Optional)</label>
              <textarea 
                value={stepPrompts[3]} 
                onChange={e => setStepPrompts({...stepPrompts, 3: e.target.value})} 
                placeholder="Besondere Wünsche für die Überprüfung..." 
                className="w-full p-3 border rounded-xl outline-none focus:ring-2 focus:ring-indigo-500" 
                rows={2} 
              />
            </div>

            <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-6 mb-8">
              <h3 className="text-sm font-semibold mb-3 flex items-center gap-2 text-indigo-900">
                <Wand2 size={16} /> Globaler Änderungswunsch für alle Szenen
              </h3>
              <div className="flex gap-3">
                <input 
                  type="text" 
                  id="global-prompt-input"
                  placeholder="z.B. Mache alle Texte lustiger oder ändere den Stil der Bilder zu Cyberpunk..." 
                  className="flex-1 p-3 border border-neutral-200 rounded-xl outline-none focus:ring-2 focus:ring-indigo-500"
                />
                <button 
                  onClick={() => {
                    const input = document.getElementById('global-prompt-input') as HTMLInputElement;
                    handleUpdateAllScenesWithPrompt(input.value);
                  }}
                  className="bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-3 px-6 rounded-xl transition-colors flex items-center gap-2"
                >
                  Anwenden
                </button>
              </div>
            </div>

            <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-6 mb-8">
              <h3 className="text-lg font-semibold mb-4 flex items-center gap-2 text-indigo-900">
                <Wand2 size={20} /> Detaillierter visueller Stil (Review-Impulse)
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
                <div>
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Stilrichtung</label>
                  <select 
                    value={styleDropdown1} 
                    onChange={e => setStyleDropdown1(e.target.value)}
                    className="w-full p-2.5 border border-neutral-300 rounded-lg focus:ring-2 focus:ring-indigo-500 outline-none"
                  >
                    <option value="">Standard</option>
                    <option value="cinematic">Cinematic (Kino-Look)</option>
                    <option value="realistic">Fotorealistisch</option>
                    <option value="3d-render">3D Render (Octane/Unreal)</option>
                    <option value="anime">Anime / Manga</option>
                    <option value="pixar">Pixar / Disney Style</option>
                    <option value="oil-painting">Ölgemälde</option>
                    <option value="sketch">Skizze / Handgezeichnet</option>
                    <option value="cyberpunk">Cyberpunk / Neon</option>
                    <option value="minimalist">Minimalistisch</option>
                  </select>
                </div>
                <div>
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Licht & Atmosphäre</label>
                  <select 
                    value={styleDropdown2} 
                    onChange={e => setStyleDropdown2(e.target.value)}
                    className="w-full p-2.5 border border-neutral-300 rounded-lg focus:ring-2 focus:ring-indigo-500 outline-none"
                  >
                    <option value="">Standard</option>
                    <option value="golden-hour">Golden Hour (Warm)</option>
                    <option value="moody">Moody / Dark</option>
                    <option value="bright">Hell / High Key</option>
                    <option value="neon">Neon / Vibrant</option>
                    <option value="soft">Soft Lighting</option>
                    <option value="dramatic">Dramatisch (Chiaroscuro)</option>
                    <option value="natural">Natürliches Tageslicht</option>
                  </select>
                </div>
                <div>
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Zusätzliche Stil-Details</label>
                  <input 
                    type="text" 
                    value={styleFreeText} 
                    onChange={e => setStyleFreeText(e.target.value)}
                    placeholder="z.B. 8k resolution, highly detailed..."
                    className="w-full p-2.5 border border-neutral-300 rounded-lg focus:ring-2 focus:ring-indigo-500 outline-none"
                  />
                </div>
              </div>
              <div className="flex justify-between items-center">
                <p className="text-xs text-neutral-500 italic">
                  Tipp: Nutze die Review-Impulse (Kommentare), um den Stil für alle Bilder zu verfeinern.
                </p>
                <button
                  onClick={handleRefineStyleFromReview}
                  disabled={isProcessing}
                  className="text-sm bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-2 px-4 rounded-xl transition-colors flex items-center gap-2 disabled:opacity-50"
                >
                  <Sparkles size={16} /> Stil aus Review-Impulsen verfeinern
                </button>
              </div>
            </div>

            <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 overflow-hidden">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="bg-neutral-50 border-b border-neutral-200">
                    <th className="p-4 font-medium text-neutral-600 w-12 text-center">#</th>
                    <th className="p-4 font-medium text-neutral-600">Gesprochener Text (TTS)</th>
                    <th className="p-4 font-medium text-neutral-600">Bild-Prompt + Vorschau</th>
                    <th className="p-4 font-medium text-neutral-600">Kommentar</th>
                    <th className="p-4 font-medium text-neutral-600 w-16"></th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-200">
                  {scenes.map((scene, idx) => (
                    <tr key={scene.id} className="group align-top hover:bg-neutral-50/50 transition-colors">
                      <td className="p-4 text-neutral-400 font-mono text-center pt-6">
                        <div className="flex flex-col items-center gap-1">
                          <button onClick={() => handleMoveScene(idx, 'up')} className="p-1 hover:bg-neutral-200 rounded text-neutral-500"><ArrowRight size={14} className="-rotate-90" /></button>
                          {idx + 1}
                          <button onClick={() => handleMoveScene(idx, 'down')} className="p-1 hover:bg-neutral-200 rounded text-neutral-500"><ArrowRight size={14} className="rotate-90" /></button>
                        </div>
                      </td>
                      <td className="p-4">
                        <textarea
                          value={scene.text}
                          onChange={(e) => updateScene(idx, 'text', e.target.value)}
                          className="w-full p-3 border border-transparent group-hover:border-neutral-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 rounded-lg outline-none resize-y min-h-[100px] transition-all bg-transparent focus:bg-white"
                        />
                      </td>
                      <td className="p-4">
                        <textarea
                          value={scene.imagePrompt}
                          onChange={(e) => updateScene(idx, 'imagePrompt', e.target.value)}
                          className="w-full p-3 border border-transparent group-hover:border-neutral-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 rounded-lg outline-none resize-y min-h-[80px] transition-all font-mono text-sm text-neutral-700 bg-transparent focus:bg-white"
                        />
                        <div className="flex gap-2 mt-2 items-center">
                          <button onClick={() => handleRegenerateSinglePrompt(idx)} className="text-[10px] uppercase tracking-wider font-bold text-indigo-600 hover:text-indigo-800 flex items-center gap-1"><RefreshCw size={10}/> Prompt</button>
                          <button
                            onClick={() => handleGenerateReviewImage(idx)}
                            disabled={reviewGenerating[idx]}
                            className="text-[10px] uppercase tracking-wider font-bold text-emerald-700 hover:text-emerald-900 flex items-center gap-1 disabled:opacity-50"
                          >
                            {reviewGenerating[idx] ? <Loader2 size={10} className="animate-spin"/> : <ImagePlus size={10}/>}
                            {reviewGenerating[idx] ? 'Generiert...' : 'Bild generieren'}
                          </button>
                          {reviewImages[idx] && (
                            <button
                              onClick={() => setReviewImages(prev => { const n = {...prev}; delete n[idx]; return n; })}
                              className="text-[10px] text-red-500 hover:text-red-700"
                            ><X size={10}/></button>
                          )}
                        </div>
                        {reviewImages[idx] && (
                          <div className="mt-2 relative">
                            <img src={reviewImages[idx]} alt={`Vorschau ${idx+1}`} className="w-full max-h-32 object-contain rounded-lg border border-emerald-300 bg-neutral-900" />
                            <span className="absolute top-1 left-1 text-[10px] bg-emerald-600 text-white px-1.5 py-0.5 rounded font-bold">✔ Vorschau</span>
                          </div>
                        )}
                      </td>
                      <td className="p-4">
                        <textarea
                          value={scene.comment || ''}
                          onChange={(e) => updateScene(idx, 'comment', e.target.value)}
                          placeholder="Änderungswunsch..."
                          className="w-full p-3 border border-transparent group-hover:border-neutral-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 rounded-lg outline-none resize-y min-h-[80px] transition-all text-sm bg-transparent focus:bg-white"
                        />
                        <div className="flex gap-2 mt-2">
                          <button onClick={() => handleAddScene(idx)} className="text-[10px] uppercase tracking-wider font-bold text-green-600 hover:text-green-800 flex items-center gap-1"><Play size={10} className="rotate-90" /> Szene danach einfügen</button>
                        </div>
                      </td>
                      <td className="p-4 pt-6">
                        <button 
                          onClick={() => handleDeleteScene(idx)}
                          className="p-2 text-neutral-300 hover:text-red-500 transition-colors"
                          title="Szene löschen"
                        >
                          <X size={18} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="flex justify-end mt-4 gap-3">
              <button
                onClick={handleRegenerateAllPrompts}
                className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-2 px-4 rounded-xl transition-colors flex items-center gap-2"
              >
                Alle Bild-Prompts neu generieren <Wand2 size={16} />
              </button>
              <button
                onClick={handleUpdateCommentedScenes}
                className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-2 px-4 rounded-xl transition-colors flex items-center gap-2"
              >
                Kommentierte Szenen anpassen <RefreshCw size={16} />
              </button>
            </div>
          </div>
        )}

        {/* Step 4: Assets & Video */}
        {step === 4 && (
          <div className="space-y-8">
            <button
              onClick={() => setStep(step - 1)}
              disabled={isProcessing}
              className="text-neutral-500 hover:text-neutral-900 font-medium py-2 px-4 rounded-xl transition-colors flex items-center gap-2 mb-4"
            >
              <ArrowRight size={18} className="rotate-180" /> Zurück
            </button>
            {step === 4 && (
              <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-6 mb-8 flex flex-wrap gap-6">
                <div className="flex-1 min-w-[200px]">
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Stimme (TTS)</label>
                  <select 
                    value={voice} 
                    onChange={(e) => setVoice(e.target.value)}
                    className="w-full p-2.5 border border-neutral-300 rounded-lg focus:ring-2 focus:ring-indigo-500 outline-none"
                  >
                    <option value="Kore">Kore (Weiblich)</option>
                    <option value="Puck">Puck (Männlich)</option>
                    <option value="Charon">Charon (Männlich)</option>
                    <option value="Fenrir">Fenrir (Männlich)</option>
                    <option value="Zephyr">Zephyr (Weiblich)</option>
                  </select>
                </div>
                <div className="flex-1 min-w-[200px]">
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Bild-Format</label>
                  <select 
                    value={aspectRatio} 
                    onChange={(e) => setAspectRatio(e.target.value)}
                    className="w-full p-2.5 border border-neutral-300 rounded-lg focus:ring-2 focus:ring-indigo-500 outline-none"
                  >
                    <option value="16:9">16:9 (Querformat / YouTube)</option>
                    <option value="9:16">9:16 (Hochformat / TikTok)</option>
                    <option value="1:1">1:1 (Quadratisch / Instagram)</option>
                    <option value="21:9">21:9 (Kinoformat)</option>
                  </select>
                </div>
                <div className="flex-1 min-w-[200px]">
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Detaillierter visueller Stil (für Bild-KI)</label>
                  <textarea 
                    value={customImageStyle}
                    onChange={(e) => setCustomImageStyle(e.target.value)}
                    placeholder="Detaillierte Stil-Anweisungen (z.B. cinematic lighting, 3d animation style...)"
                    className="w-full p-2.5 border border-neutral-300 rounded-lg focus:ring-2 focus:ring-indigo-500 outline-none resize-y min-h-[80px]"
                  />
                  <div className="mt-2">
                    <label className="block text-xs font-medium text-neutral-500 mb-1">Referenzbild für Stil (optional)</label>
                    <input 
                      type="file" 
                      accept="image/*"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) {
                          const reader = new FileReader();
                          reader.onloadend = () => {
                            setStyleReferenceImage(reader.result as string);
                          };
                          reader.readAsDataURL(file);
                        } else {
                          setStyleReferenceImage(null);
                        }
                      }}
                      className="w-full text-sm text-neutral-500 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100 mb-2"
                    />
                    <button
                      onClick={handleGenerateStyleExample}
                      disabled={isProcessing}
                      className="text-xs bg-indigo-50 hover:bg-indigo-100 text-indigo-700 font-medium py-1.5 px-3 rounded-lg transition-colors flex items-center gap-1 disabled:opacity-50"
                    >
                      <ImagePlus size={14} /> Beispielbild für Stil generieren
                    </button>
                    {styleReferenceImage && (
                      <div className="mt-2 relative inline-block">
                        <img src={styleReferenceImage} alt="Style Reference" className="h-16 rounded-md object-cover" />
                        <button onClick={() => setStyleReferenceImage(null)} className="absolute -top-2 -right-2 bg-red-500 text-white rounded-full p-1"><X size={12}/></button>
                      </div>
                    )}
                  </div>
                </div>
                <div className="flex-1 min-w-[200px]">
                  <label className="block text-sm font-medium text-neutral-700 mb-2">Hintergrundmusik (Optional, MP3)</label>
                  <input 
                    type="file" 
                    accept="audio/mpeg, audio/mp3" 
                    onChange={e => {
                      const file = e.target.files?.[0];
                      if (file) {
                        setBackgroundMusicFile(file);
                        setBackgroundMusicUrl(URL.createObjectURL(file));
                      }
                    }} 
                    className="w-full text-sm text-neutral-500 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100 mb-2"
                  />
                  {backgroundMusicUrl && (
                    <audio src={backgroundMusicUrl} controls className="mt-2 w-full h-10" />
                  )}
                </div>
                <div className="w-full mt-4 p-4 bg-indigo-50 rounded-xl border border-indigo-100 text-sm text-indigo-800 flex flex-col gap-2">
                  <h4 className="font-semibold">Aktuelle KI-Konfiguration:</h4>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <span className="font-medium">Text (Komplex):</span> {aiProviderText === 'gemini' ? 'Google Gemini' : aiProviderText === 'kimi' ? 'Kimi (Moonshot)' : aiProviderText === 'claude' ? 'Claude' : 'OpenAI'}
                      <span className="text-xs ml-1 opacity-75">({aiProviderText === 'gemini' ? textModel : aiProviderText === 'kimi' ? kimiModel : aiProviderText === 'claude' ? claudeModel : openAiModel})</span>
                    </div>
                    <div>
                      <span className="font-medium">Text (Schnell):</span> {aiProviderFastText === 'gemini' ? 'Google Gemini (Flash)' : aiProviderFastText === 'kimi' ? 'Kimi (Moonshot)' : aiProviderFastText === 'claude' ? 'Claude' : 'OpenAI'}
                    </div>
                    <div>
                      <span className="font-medium">Bild (Generierung):</span> {aiProviderImage === 'gemini' ? 'Google Gemini' : 'OpenAI (DALL-E 3)'} 
                      <span className="text-xs ml-1 opacity-75">({aiProviderImage === 'gemini' ? imageModel : 'dall-e-3'})</span>
                    </div>
                    <div>
                      <span className="font-medium">Bild (Korrektur):</span> {aiProviderImageCorrection === 'gemini' ? 'Google Gemini' : 'OpenAI (DALL-E 3)'} 
                      <span className="text-xs ml-1 opacity-75">({aiProviderImageCorrection === 'openai' ? 'dall-e-3' : imageModel})</span>
                    </div>
                    <div>
                      <span className="font-medium">Audio-KI:</span> {aiProviderAudio === 'gemini' ? 'Google Gemini' : 'OpenAI (TTS)'}
                      <span className="text-xs ml-1 opacity-75">({voice})</span>
                    </div>
                  </div>
                </div>
                <div className="w-full flex justify-end mt-4 gap-3">
                  <button
                    onClick={handleRegenerateAllAudio}
                    disabled={isProcessing}
                    className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2 disabled:opacity-50"
                  >
                    Nur Audio neu generieren <Mic size={18} />
                  </button>
                  <button
                    onClick={handleRegenerateAllImages}
                    disabled={isProcessing}
                    className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2 disabled:opacity-50"
                  >
                    Nur Bilder neu generieren <ImageIcon size={18} />
                  </button>
                  <button
                    onClick={handleGenerateAssets}
                    disabled={isProcessing}
                    className="bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2 disabled:opacity-50"
                  >
                    Fehlende Assets generieren <ImageIcon size={18} />
                  </button>
                </div>
              </div>
            )}

            <div className="flex items-center justify-between mb-8">
              <div>
                <h2 className="text-2xl font-semibold">
                  Vorschau & Asset-Generierung
                </h2>
                <p className="text-neutral-500 flex items-center gap-2">
                  {isProcessing ? (
                    <>
                      <Loader2 className="w-4 h-4 text-indigo-600 animate-spin" />
                      {progressMessage}
                    </>
                  ) : (
                    'Bilder und Sprache können hier bearbeitet und neu generiert werden.'
                  )}
                </p>
              </div>
              {step === 4 && !isProcessing && scenes.length > 0 && scenes.every(s => s.status === 'done') && !videoUrl && (
                <button
                  onClick={handleAssembleVideo}
                  className="bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2"
                >
                  Video zusammenfügen <Play size={18} />
                </button>
              )}
              {step === 4 && videoUrl && (
                <div className="flex items-center gap-4">
                  <button
                    onClick={handleAssembleVideo}
                    className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2"
                  >
                    <RefreshCw size={18} /> Video neu zusammenfügen
                  </button>
                  <button
                    onClick={() => {
                      if (window.confirm('Möchtest du das generierte Video wirklich löschen?')) {
                        setVideoUrl(undefined);
                      }
                    }}
                    className="bg-red-50 hover:bg-red-100 text-red-600 font-medium py-2.5 px-6 rounded-xl transition-colors flex items-center gap-2"
                  >
                    <X size={18} /> Video löschen
                  </button>
                </div>
              )}
            </div>

            {videoUrl && step === 4 && (
              <div className="bg-black rounded-2xl overflow-hidden shadow-xl max-w-3xl mx-auto aspect-video flex items-center justify-center relative group mb-8">
                <video 
                  src={videoUrl} 
                  controls 
                  className="w-full h-full object-contain"
                  autoPlay
                />
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {scenes.map((scene, idx) => (
                <div key={scene.id} className="bg-white rounded-2xl shadow-sm border border-neutral-200 overflow-hidden flex flex-col">
                  <div className="aspect-video bg-neutral-100 relative flex items-center justify-center">
                    {scene.imageUrl ? (
                      <img src={scene.imageUrl} alt={`Scene ${idx + 1}`} className="w-full h-full object-cover" />
                    ) : (
                      <div className="flex flex-col items-center text-neutral-400">
                        {scene.status === 'generating' ? (
                          <Loader2 className="w-8 h-8 animate-spin mb-2" />
                        ) : (
                          <ImageIcon className="w-8 h-8 mb-2 opacity-50" />
                        )}
                        <span className="text-sm font-medium">
                          {scene.status === 'generating' ? 'Generiere Bild...' : 'Wartend...'}
                        </span>
                      </div>
                    )}
                  </div>
                  <div className="p-4 flex-1 flex flex-col">
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-xs font-bold uppercase tracking-wider text-neutral-500">Szene {idx + 1}</span>
                      <div className="flex items-center gap-2">
                        {scene.audioHistory && scene.audioHistory.length > 1 && (
                          <div className="flex items-center gap-1 text-xs">
                            <button 
                              onClick={() => {
                                const newIdx = Math.max(0, (scene.currentAudioIndex || 0) - 1);
                                updateScene(idx, 'currentAudioIndex', newIdx);
                                updateScene(idx, 'audioUrl', scene.audioHistory![newIdx]);
                              }}
                              disabled={scene.currentAudioIndex === 0}
                              className="p-1 hover:bg-neutral-100 rounded disabled:opacity-30"
                            >
                              ◀
                            </button>
                            <span>{(scene.currentAudioIndex || 0) + 1}/{scene.audioHistory.length}</span>
                            <button 
                              onClick={() => {
                                const newIdx = Math.min(scene.audioHistory!.length - 1, (scene.currentAudioIndex || 0) + 1);
                                updateScene(idx, 'currentAudioIndex', newIdx);
                                updateScene(idx, 'audioUrl', scene.audioHistory![newIdx]);
                              }}
                              disabled={scene.currentAudioIndex === scene.audioHistory.length - 1}
                              className="p-1 hover:bg-neutral-100 rounded disabled:opacity-30"
                            >
                              ▶
                            </button>
                          </div>
                        )}
                        {scene.audioUrl && (
                          <audio src={scene.audioUrl} controls className="h-8 w-32" />
                        )}
                      </div>
                    </div>
                    <p className="text-sm text-neutral-700 line-clamp-4 flex-1 mb-4">{scene.text}</p>
                    
                    {step === 4 && (scene.status === 'done' || scene.status === 'error' || !scene.imageUrl) && (
                      <div className="mt-auto pt-4 border-t border-neutral-100 flex flex-col gap-2">
                        {scene.imageHistory && scene.imageHistory.length > 1 && (
                          <div className="flex items-center justify-between text-xs text-neutral-500 mb-2">
                            <span>Bild Versionen:</span>
                            <div className="flex items-center gap-1">
                              <button 
                                onClick={() => {
                                  const newIdx = Math.max(0, (scene.currentImageIndex || 0) - 1);
                                  updateScene(idx, 'currentImageIndex', newIdx);
                                  updateScene(idx, 'imageUrl', scene.imageHistory![newIdx]);
                                }}
                                disabled={scene.currentImageIndex === 0}
                                className="p-1 hover:bg-neutral-100 rounded disabled:opacity-30"
                              >
                                ◀
                              </button>
                              <span>{(scene.currentImageIndex || 0) + 1}/{scene.imageHistory.length}</span>
                              <button 
                                onClick={() => {
                                  const newIdx = Math.min(scene.imageHistory!.length - 1, (scene.currentImageIndex || 0) + 1);
                                  updateScene(idx, 'currentImageIndex', newIdx);
                                  updateScene(idx, 'imageUrl', scene.imageHistory![newIdx]);
                                }}
                                disabled={scene.currentImageIndex === scene.imageHistory.length - 1}
                                className="p-1 hover:bg-neutral-100 rounded disabled:opacity-30"
                              >
                                ▶
                              </button>
                            </div>
                          </div>
                        )}
                        <input
                          type="text"
                          placeholder="Änderungswunsch für Bild..."
                          value={scene.regeneratePrompt || ''}
                          onChange={(e) => updateScene(idx, 'regeneratePrompt', e.target.value)}
                          className="w-full p-2 text-sm border border-neutral-300 rounded-lg outline-none focus:border-indigo-500"
                        />
                        <div className="flex gap-2">
                          <button
                            onClick={() => handleRegenerateImage(idx)}
                            disabled={isProcessing}
                            className="flex-1 bg-neutral-100 hover:bg-neutral-200 text-neutral-700 text-xs font-medium py-2 rounded-lg transition-colors disabled:opacity-50"
                          >
                            {scene.status === 'error' ? 'Bild Retry' : 'Bild Neu'}
                          </button>
                          {(sessionImages[scene.id]?.length || 0) > 1 && (
                            <button
                              onClick={() => setGalleryScene({id: scene.id, idx})}
                              className="bg-indigo-50 hover:bg-indigo-100 text-indigo-700 text-xs font-medium px-2 rounded-lg transition-colors"
                              title={`${sessionImages[scene.id].length} Varianten aus dieser Sitzung`}
                            >
                              🖼️ {sessionImages[scene.id].length}
                            </button>
                          )}
                          <button
                            onClick={() => {
                              updateScene(idx, 'imageUrl', undefined);
                              updateScene(idx, 'status', 'pending');
                            }}
                            disabled={isProcessing || !scene.imageUrl}
                            title="Bild löschen"
                            className="bg-red-50 hover:bg-red-100 text-red-600 px-2 rounded-lg transition-colors disabled:opacity-50 flex items-center justify-center"
                          >
                            <X size={14} />
                          </button>
                          <button
                            onClick={() => handleRegenerateAudio(idx)}
                            disabled={isProcessing}
                            className="flex-1 bg-neutral-100 hover:bg-neutral-200 text-neutral-700 text-xs font-medium py-2 rounded-lg transition-colors disabled:opacity-50"
                          >
                            Audio Neu
                          </button>
                          <button
                            onClick={() => {
                              updateScene(idx, 'audioUrl', undefined);
                              updateScene(idx, 'status', 'pending');
                            }}
                            disabled={isProcessing || !scene.audioUrl}
                            title="Audio löschen"
                            className="bg-red-50 hover:bg-red-100 text-red-600 px-2 rounded-lg transition-colors disabled:opacity-50 flex items-center justify-center"
                          >
                            <X size={14} />
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>

            {/* Liedvorschläge - Step 4 - automatisch generiert */}
            <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-8 mt-4">
              <div className="flex justify-between items-center mb-4">
                <h3 className="text-xl font-semibold flex items-center gap-2">
                  🎵 Liedvorschläge
                  {songGenerating && <span className="text-sm font-normal text-indigo-600 flex items-center gap-1"><Loader2 size={14} className="animate-spin"/> wird generiert...</span>}
                </h3>
                <button onClick={handleGenerateSongs} disabled={songGenerating || scenes.length === 0} className="text-xs bg-indigo-50 hover:bg-indigo-100 text-indigo-700 font-medium py-1.5 px-3 rounded-lg transition-colors flex items-center gap-1 disabled:opacity-50">
                  <RefreshCw size={12} /> Neu generieren
                </button>
              </div>
              {songSuggestions ? (
                <QuizMarkdownEditor value={songSuggestions} onChange={setSongSuggestions} />
              ) : (
                <div className="text-center py-8 text-neutral-400">
                  <Mic size={32} className="mx-auto mb-2 opacity-50" />
                  <p className="text-sm">{songGenerating ? '3 Lied-Varianten werden automatisch erstellt...' : 'Noch keine Lieder generiert.'}</p>
                </div>
              )}
            </div>

            <div className="space-y-6 mt-12">
              {/* Quiz / Lernmaterial */}
              <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-8">
                <div className="flex justify-between items-center mb-4">
                  <h3 className="text-xl font-semibold">Fragen & Antworten (Quiz)</h3>
                    <div className="flex gap-2">
                      <button onClick={handleGenerateQuiz} disabled={isProcessing || scenes.length === 0} className="text-xs bg-indigo-50 hover:bg-indigo-100 text-indigo-700 font-medium py-1.5 px-3 rounded-lg transition-colors flex items-center gap-1 disabled:opacity-50">
                        <RefreshCw size={12} /> {deepResearchResult ? 'Neu generieren' : 'Generieren'}
                      </button>
                    </div>
                  </div>
                  {deepResearchResult ? (
                    <>
                      <QuizMarkdownEditor value={deepResearchResult} onChange={setDeepResearchResult} />
                      <div className="flex gap-3 mt-3">
                        <input type="text" id="quiz-correction-prompt" placeholder="Korrektur: z.B. 'Fragen kürzer' oder 'Mehr Eselsbrücken'..." className="flex-1 p-2.5 border border-neutral-200 rounded-xl outline-none focus:ring-2 focus:ring-indigo-500 text-sm" />
                        <button onClick={async () => { const p = (document.getElementById('quiz-correction-prompt') as HTMLInputElement).value; if (!p.trim()) return; setProgressMessage('Korrigiere...'); try { const r = await getGeminiClient().models.generateContent({ model: 'gemini-3-flash-preview', contents: `Überarbeite:\n"${p}"\n\nMaterial:\n${deepResearchResult}` }); if (r.text) setDeepResearchResult(r.text); } catch (e) { handleError(e, 'Korrektur fehlgeschlagen'); } }} disabled={isProcessing} className="bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-medium py-2.5 px-5 rounded-xl transition-colors flex items-center gap-2 disabled:opacity-50"><Wand2 size={14} /> Korrigieren</button>
                      </div>
                    </>
                  ) : (
                    <div className="text-center py-8 text-neutral-400">
                      <FileText size={32} className="mx-auto mb-2 opacity-50" />
                      <p className="text-sm">Noch kein Quiz vorhanden. Klicke "Generieren" um Fragen & Antworten zu erstellen.</p>
                    </div>
                  )}
                </div>

                {/* Downloads */}
                <div className="bg-white rounded-2xl shadow-sm border border-neutral-200 p-6">
                  <h3 className="text-lg font-semibold mb-4">Downloads & Export</h3>
                  <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-3">
                    <button onClick={() => { const d = scenes.map((s,i) => `Szene ${i+1}:\nText: ${s.text}\nBild-Prompt: ${s.imagePrompt}`).join('\n\n---\n\n'); const b = new Blob([`Technische Daten \u2013 ${topic}\n\nFormat: ${aspectRatio} | Stil: ${imageStyle} | Bild-KI: ${aiProviderImage} | Text-KI: ${aiProviderText} | Audio-KI: ${aiProviderAudio} | Stimme: ${voice}\n\n${d}`], {type:'text/plain'}); saveAs(b, 'Technische_Daten.txt'); }} className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-3 px-3 rounded-xl transition-colors flex items-center justify-center gap-2 text-sm"><FileText size={14}/> Prompts</button>
                    <button onClick={() => { if (!deepResearchResult) return; const b = new Blob([deepResearchResult], {type:'text/plain'}); saveAs(b, 'Quiz_Lernmaterial.txt'); }} disabled={!deepResearchResult} className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-3 px-3 rounded-xl transition-colors flex items-center justify-center gap-2 text-sm disabled:opacity-50"><FileText size={14}/> Quiz</button>
                    <button onClick={() => { if (!songSuggestions) return; const b = new Blob([songSuggestions], {type:'text/plain'}); saveAs(b, 'Liedvorschlaege.txt'); }} disabled={!songSuggestions} className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-3 px-3 rounded-xl transition-colors flex items-center justify-center gap-2 text-sm disabled:opacity-50"><Mic size={14}/> Lieder</button>
                    <button onClick={handleDownloadAll} disabled={isProcessing} className="bg-neutral-100 hover:bg-neutral-200 text-neutral-700 font-medium py-3 px-3 rounded-xl transition-colors flex items-center justify-center gap-2 text-sm disabled:opacity-50"><Download size={14}/> ZIP (Alles)</button>
                    <button onClick={() => alert("MP3 Export (Slideshow) wird vorbereitet...")} className="bg-emerald-600 hover:bg-emerald-700 text-white font-medium py-3 px-3 rounded-xl transition-colors flex items-center justify-center gap-2 text-sm"><Music size={14}/> MP3 (Slideshow)</button>
                    <button onClick={() => alert("MP4 Video Export wird vorbereitet...")} className="bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-3 px-3 rounded-xl transition-colors flex items-center justify-center gap-2 text-sm"><Video size={14}/> MP4 Video</button>
                  </div>
                </div>
              </div>
          </div>
        )}

      </main>

      {/* Session-Galerie Modal */}
      {galleryScene && (
        <div
          className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center p-4"
          onClick={() => setGalleryScene(null)}
        >
          <div
            className="bg-white rounded-2xl p-6 max-w-3xl w-full max-h-[80vh] overflow-y-auto"
            onClick={e => e.stopPropagation()}
          >
            <div className="flex justify-between items-center mb-4">
              <h3 className="text-lg font-semibold">Szene {galleryScene.idx + 1} – Varianten aus dieser Sitzung</h3>
              <button onClick={() => setGalleryScene(null)} className="text-neutral-400 hover:text-neutral-700"><X size={20}/></button>
            </div>
            <div className="grid grid-cols-2 gap-3">
              {(sessionImages[galleryScene.id] || []).map((url, i) => (
                <div
                  key={i}
                  className={`relative cursor-pointer rounded-xl overflow-hidden border-2 transition-all ${
                    scenes[galleryScene.idx]?.imageUrl === url
                      ? 'border-indigo-600 ring-2 ring-indigo-300'
                      : 'border-neutral-200 hover:border-indigo-400'
                  }`}
                  onClick={() => {
                    updateScene(galleryScene.idx, 'imageUrl', url);
                    updateScene(galleryScene.idx, 'status', 'done');
                    setGalleryScene(null);
                  }}
                >
                  <img src={url} alt={`Variante ${i+1}`} className="w-full aspect-video object-contain bg-neutral-900" />
                  <div className="absolute bottom-0 left-0 right-0 bg-black/50 text-white text-xs text-center py-1">
                    {scenes[galleryScene.idx]?.imageUrl === url ? '✔ Aktiv' : `Variante ${i+1} – Klicken zum Auswählen`}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
