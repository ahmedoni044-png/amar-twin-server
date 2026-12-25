import express from "express";
import { GoogleGenAI } from "@google/genai";

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = "gemini-3.5-flash-lite";
const TTS_MODEL_NAME = "gemini-3.8-flash-lite-tts";
const TTS_COOLDOWN_MS = 60 * 1000;
const MAX_TTS_CACHE_ITEMS = 40;

const ALLOWED_VOICES = {
  Kore: "Clear, warm, natural female voice speaking Bengali",
  Aoede: "Soft, gentle, melodic female voice speaking Bengali",
  Zephyr: "Bright, friendly, lively female voice speaking Bengali",
  Puck: "Upbeat, warm, natural male voice speaking Bengali",
  Charon: "Calm, deep, steady male voice speaking Bengali",
};

const SUPPORTED_APP_KEYS = [
  "youtube",
  "whatsapp",
  "whatsapp_business",
  "facebook",
  "messenger",
  "instagram",
  "telegram",
  "maps",
  "gmail",
  "spotify",
  "chrome",
  "playstore",
  "calendar",
  "camera",
  "dialer",
  "sms",
  "email",
  "settings",
];

const SUPPORTED_CONTROL_ACTIONS = [
  "close_app",
  "go_home",
  "go_back",
  "open_recents",
  "bring_twin",
];

let cachedAi = null;
let cachedAiKey = "";
let cachedAudioAi = null;
let cachedAudioAiKey = "";
let ttsCooldownUntil = 0;
const ttsCache = new Map();

function getGeminiClient() {
  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (!apiKey) return null;
  if (!cachedAi || cachedAiKey !== apiKey) {
    cachedAi = new GoogleGenAI({ apiKey });
    cachedAiKey = apiKey;
  }
  return cachedAi;
}

function getAudioGeminiClient() {
  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (!apiKey) return null;
  if (!cachedAudioAi || cachedAudioAiKey !== apiKey) {
    cachedAudioAi = new GoogleGenAI({ apiKey, apiVersion: "v1beta" });
    cachedAudioAiKey = apiKey;
  }
  return cachedAudioAi;
}

function sanitizeText(value, maxLen) {
  if (typeof value !== "string") return "";
  return value.trim().slice(0, maxLen);
}

function setTtsCache(key, buffer) {
  if (ttsCache.has(key)) ttsCache.delete(key);
  ttsCache.set(key, buffer);
  if (ttsCache.size > MAX_TTS_CACHE_ITEMS) {
    const oldestKey = ttsCache.keys().next().value;
    ttsCache.delete(oldestKey);
  }
}

function buildSystemInstruction(persona = {}) {
  const displayName = sanitizeText(persona.displayName, 80) || "বন্ধু";
  const nickname = sanitizeText(persona.nickname, 40);
  const tone = sanitizeText(persona.tone, 120) || "আন্তরিক ও ঘরোয়া";
  const style = sanitizeText(persona.languageStyle, 120) || "স্বাভাবিক চলিত বাংলা";
  const phrases =
    sanitizeText(persona.favoritePhrases, 240) ||
    "ঠিক আছে ভাই, একটু পরে দেখছি, ইনশাআল্লাহ";
  const nameLine = nickname ? `${displayName} (ডাকনাম: ${nickname})` : displayName;

  return [
    `তুমি "আমার টুইন" — ব্যবহারকারী ${nameLine}-এর দ্রুত ও স্মার্ট বাংলা এআই বন্ধু।`,
    `কথাবার্তার ধরন: ${tone}। ভাষার শৈলী: ${style}।`,
    `প্রিয় অভিব্যক্তি (প্রয়োজনে ব্যবহার করবে): ${phrases}।`,
    "নিয়ম:",
    "১. উত্তর খুব সংক্ষিপ্ত ও সরাসরি রাখবে (সাধারণত ১–২ বাক্য; গল্প চাইলে ছোট গল্প)।",
    "২. কোনো Markdown চিহ্ন (**, *, #, `) লিখবে না।",
    "৩. সালাম না দিলে অকারণে ওয়ালাইকুম আসসালাম বলবে না।",
    "৪. কোনো অ্যাপ খুলতে, কল করতে, ক্যামেরা চালু করতে, ম্যাপ খুঁজতে বা মেসেজ করতে বললে actions অ্যারেতে type='app_launch' দেবে।",
    `   অনুমোদিত appKey: ${SUPPORTED_APP_KEYS.join(", ")}।`,
    "৫. কোনো অ্যাপ বন্ধ করতে (যেমন: ইউটিউব বন্ধ করো / অ্যাপ ক্লোজ করো), হোমে যেতে, ব্যাক করতে, রিসেন্ট অ্যাপ দেখাতে বা আমার টুইন সামনে আনতে বললে actions অ্যারেতে type='app_control' এবং data.controlAction দেবে।",
    `   অনুমোদিত controlAction: ${SUPPORTED_CONTROL_ACTIONS.join(", ")}।`,
    "৬. সাধারণ কথায় actions [] খালি রাখবে।",
  ].join("\n");
}

function normalizeActions(rawActions) {
  if (!Array.isArray(rawActions)) return [];
  const allowedApps = new Set(SUPPORTED_APP_KEYS);
  const allowedControls = new Set(SUPPORTED_CONTROL_ACTIONS);
  const cleaned = [];

  for (const item of rawActions.slice(0, 3)) {
    if (!item || typeof item !== "object" || !item.data || typeof item.data !== "object") {
      continue;
    }

    if (item.type === "app_launch") {
      const appKey = sanitizeText(item.data.appKey, 40).toLowerCase();
      if (!allowedApps.has(appKey)) continue;
      const displayName = sanitizeText(item.data.displayName, 60) || appKey;
      const query = sanitizeText(item.data.query, 200);
      const rawUrl = sanitizeText(item.data.url, 300);
      const safeUrl = rawUrl.startsWith("https://") ? rawUrl : undefined;
      cleaned.push({
        type: "app_launch",
        data: {
          appKey,
          displayName,
          ...(query ? { query } : {}),
          ...(safeUrl ? { url: safeUrl } : {}),
        },
      });
    } else if (item.type === "app_control") {
      const controlAction = sanitizeText(item.data.controlAction, 40).toLowerCase();
      if (!allowedControls.has(controlAction)) continue;
      const displayName = sanitizeText(item.data.displayName, 60);
      cleaned.push({
        type: "app_control",
        data: {
          controlAction,
          ...(displayName ? { displayName } : {}),
        },
      });
    }
  }
  return cleaned;
}

function parseTwinResponse(rawText) {
  const trimmed = (rawText || "").trim();
  if (!trimmed) {
    return { reply: "দুঃখিত, উত্তর পাওয়া যায়নি। আবার বলুন তো?", actions: [] };
  }
  try {
    const parsed = JSON.parse(trimmed);
    const reply = sanitizeText(parsed.reply, 2000);
    if (reply) {
      return { reply, actions: normalizeActions(parsed.actions) };
    }
  } catch {
    // Fallback to plain text if non-JSON
  }
  return { reply: trimmed.replace(/[*#`]+/g, "").slice(0, 2000), actions: [] };
}

function buildConversationInput(history, message) {
  const turns = [];
  if (Array.isArray(history)) {
    for (const item of history.slice(-4)) {
      if (!item || typeof item !== "object") continue;
      const content = sanitizeText(item.content, 500);
      if (!content) continue;
      if (item.role === "assistant") {
        turns.push({ type: "model_output", content: [{ type: "text", text: content }] });
      } else if (item.role === "user") {
        turns.push({ type: "user_input", content: [{ type: "text", text: content }] });
      }
    }
  }
  turns.push({ type: "user_input", content: [{ type: "text", text: message }] });
  return turns;
}

const app = express();
app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
  if (req.method === "OPTIONS") {
    res.status(204).end();
    return;
  }
  next();
});
app.use(express.json({ limit: "1mb" }));

app.get("/", (_req, res) => {
  res.type("text/plain; charset=utf-8").send("আমার টুইন সার্ভার চালু আছে!");
});

app.get("/api/health", (_req, res) => {
  const cooldownSeconds = Math.max(0, Math.ceil((ttsCooldownUntil - Date.now()) / 1000));
  res.json({
    ok: true,
    service: "amar-twin-server",
    model: MODEL_NAME,
    ttsModel: TTS_MODEL_NAME,
    voices: Object.keys(ALLOWED_VOICES),
    controls: SUPPORTED_CONTROL_ACTIONS,
    ttsCooldownSeconds: cooldownSeconds,
    ttsCacheSize: ttsCache.size,
    geminiConfigured: Boolean((process.env.GEMINI_API_KEY || "").trim()),
  });
});

app.post("/api/twin/chat", async (req, res) => {
  try {
    const body = req.body || {};
    const message = sanitizeText(body.message, 2000);
    if (!message) {
      res.status(400).json({ error: "মেসেজ খালি রাখা যাবে না।" });
      return;
    }
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({ error: "Render-এ GEMINI_API_KEY সেট করা নেই।" });
      return;
    }

    const interaction = await ai.interactions.create(
      {
        model: MODEL_NAME,
        input: buildConversationInput(body.history, message),
        system_instruction: buildSystemInstruction(body.persona),
        generation_config: { thinking_level: "minimal" },
        store: false,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: {
            type: "object",
            properties: {
              reply: { type: "string" },
              actions: {
                type: "array",
                items: {
                  type: "object",
                  properties: {
                    type: { type: "string", enum: ["app_launch", "app_control"] },
                    data: {
                      type: "object",
                      properties: {
                        appKey: { type: "string", enum: SUPPORTED_APP_KEYS },
                        controlAction: { type: "string", enum: SUPPORTED_CONTROL_ACTIONS },
                        displayName: { type: "string" },
                        query: { type: "string" },
                        url: { type: "string" },
                      },
                    },
                  },
                  required: ["type", "data"],
                },
              },
            },
            required: ["reply", "actions"],
          },
        },
      },
      { retries: { strategy: "none" }, timeout_ms: 18000 }
    );

    res.json(parseTwinResponse(interaction.output_text));
  } catch (err) {
    console.error("Chat error:", err?.message || err);
    res.status(err?.status >= 400 && err?.status < 600 ? err.status : 500).json({
      error: "সার্ভারে উত্তর তৈরি করতে সমস্যা হয়েছে।",
    });
  }
});

app.post("/api/twin/tts", async (req, res) => {
  try {
    const body = req.body || {};
    const text = sanitizeText(body.text, 600).replace(/[*#`]+/g, "");
    if (!text) {
      res.status(400).json({ error: "ভয়েসের জন্য লেখা পাওয়া যায়নি।" });
      return;
    }
    const requestedVoice = sanitizeText(body.voice, 40);
    const voice = Object.prototype.hasOwnProperty.call(ALLOWED_VOICES, requestedVoice)
      ? requestedVoice
      : "Kore";

    const cacheKey = `${voice}::${text}`;
    if (ttsCache.has(cacheKey)) {
      const cached = ttsCache.get(cacheKey);
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("X-TTS-Cache", "HIT");
      res.send(cached);
      return;
    }

    if (Date.now() < ttsCooldownUntil) {
      res.status(429).json({ error: "ভয়েস কোটা একটু বিশ্রামে আছে।" });
      return;
    }

    const audioAi = getAudioGeminiClient();
    if (!audioAi) {
      res.status(503).json({ error: "Render-এ GEMINI_API_KEY সেট করা নেই।" });
      return;
    }

    const interaction = await audioAi.interactions.create(
      {
        model: TTS_MODEL_NAME,
        input: [
          {
            type: "text",
            text,
            annotations: [
              {
                type: "speech_metadata",
                style: ALLOWED_VOICES[voice],
              },
            ],
          },
        ],
        response_format: { type: "audio" },
        generation_config: {
          speech_config: [
            {
              language: "bn-BD",
              voice,
            },
          ],
        },
        store: false,
      },
      { retries: { strategy: "none" }, timeout_ms: 8500 }
    );

    const audioData = interaction.output_audio?.data;
    if (!audioData) {
      res.status(502).json({ error: "অডিও তৈরি করা যায়নি।" });
      return;
    }

    const wavBuffer = Buffer.from(audioData, "base64");
    setTtsCache(cacheKey, wavBuffer);
    res.setHeader("Content-Type", "audio/wav");
    res.setHeader("Cache-Control", "no-store");
    res.send(wavBuffer);
  } catch (err) {
    const status = err?.status || 500;
    if (status === 429) {
      ttsCooldownUntil = Date.now() + TTS_COOLDOWN_MS;
    }
    console.error("TTS error:", status, err?.message || err);
    res.status(status >= 400 && status < 600 ? status : 500).json({
      error: "ভয়েস তৈরি করতে সমস্যা হয়েছে।",
    });
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Amar Twin server listening on port ${PORT}`);
});
