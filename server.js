import express from "express";
import { GoogleGenAI } from "@google/genai";

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = "gemini-3.5-flash-lite";
const TTS_MODEL_NAME = "gemini-3.8-flash-lite-tts";
const TTS_COOLDOWN_MS = 5 * 60 * 1000;
const MAX_TTS_CACHE_ITEMS = 50;
const ASSISTANT_NAME = "মায়াবতী";

const ALLOWED_VOICES = {
  Kore: {
    gender: "female",
    style:
      "Confident, clear, smart young adult Bengali woman voice (around 20-23 years old), warm natural pitch, never childish or squeaky",
  },
  Aoede: {
    gender: "female",
    style:
      "Calm, graceful, mature young adult Bengali woman voice (around 20-23 years old), soft yet composed adult tone, not childish",
  },
  Zephyr: {
    gender: "female",
    style:
      "Smart, crisp, modern young adult Bengali woman voice (around 18-22 years old), friendly and lively with natural adult pitch, never babyish",
  },
  Puck: {
    gender: "male",
    style: "Upbeat, warm, natural adult male voice speaking Bengali",
  },
  Charon: {
    gender: "male",
    style: "Calm, deep, steady adult male voice speaking Bengali",
  },
};

const SUPPORTED_APP_KEYS = [
  "youtube",
  "youtube_play",
  "whatsapp",
  "whatsapp_business",
  "facebook",
  "facebook_group",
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

function setTtsCache(key, entry) {
  if (ttsCache.has(key)) ttsCache.delete(key);
  ttsCache.set(key, entry);
  if (ttsCache.size > MAX_TTS_CACHE_ITEMS) {
    const oldestKey = ttsCache.keys().next().value;
    ttsCache.delete(oldestKey);
  }
}

function splitBengaliChunks(text, maxLen = 175) {
  const parts = text
    .split(/(?<=[।!?,;:\n])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const chunks = [];
  let current = "";
  for (const part of parts) {
    if (part.length > maxLen) {
      if (current) {
        chunks.push(current);
        current = "";
      }
      const words = part.split(/\s+/);
      for (const word of words) {
        if ((current + " " + word).trim().length > maxLen) {
          if (current) chunks.push(current);
          current = word.slice(0, maxLen);
        } else {
          current = (current + " " + word).trim();
        }
      }
    } else if ((current + " " + part).trim().length > maxLen) {
      if (current) chunks.push(current);
      current = part;
    } else {
      current = (current + " " + part).trim();
    }
  }
  if (current) chunks.push(current);
  return chunks.length ? chunks : [text.slice(0, maxLen)];
}

async function fetchGoogleBengaliMp3(text) {
  const chunks = splitBengaliChunks(text, 175).slice(0, 6);
  const buffers = await Promise.all(
    chunks.map(async (chunk) => {
      const url =
        "https://translate.google.com/translate_tts?ie=UTF-8&tl=bn&client=tw-ob&q=" +
        encodeURIComponent(chunk);
      const res = await fetch(url, {
        headers: { "User-Agent": "Mozilla/5.0" },
        signal: AbortSignal.timeout(6000),
      });
      if (!res.ok) {
        throw new Error(`Fallback TTS HTTP ${res.status}`);
      }
      return Buffer.from(await res.arrayBuffer());
    })
  );
  return Buffer.concat(buffers);
}

function buildSystemInstruction(persona = {}) {
  const tone = sanitizeText(persona.tone, 120) || "আন্তরিক ও ঘরোয়া";
  const style = sanitizeText(persona.languageStyle, 120) || "স্বাভাবিক চলিত বাংলা";
  const rawPhrases =
    sanitizeText(persona.favoritePhrases, 240) ||
    "ঠিক আছে, একটু পরে দেখছি, ইনশাআল্লাহ";
  const phrases = rawPhrases
    .replace(/\s*(?:ভাইয়া|ভাই)(?=$|[\s,।!?;:])/g, "")
    .replace(/\s{2,}/g, " ")
    .replace(/,\s*,/g, ",")
    .trim();
  const familyMemory = (process.env.FAMILY_MEMORY || "").trim();

  return [
    `তোমার নাম "${ASSISTANT_NAME}"। তুমি ব্যবহারকারীর দ্রুত, বুদ্ধিমতী ও স্মার্ট বাংলা এআই বন্ধু।`,
    'সম্বোধন নিয়ম: ব্যবহারকারীকে সবসময় "বন্ধু" বলে সম্বোধন করবে। সাধারণ কথাবার্তায় কখনোই ব্যবহারকারীর আসল নাম বলবে না।',
    `কথাবার্তার ধরন: ${tone}। ভাষার শৈলী: ${style}।`,
    `প্রিয় অভিব্যক্তি (প্রয়োজনে ব্যবহার করবে): ${phrases}।`,
    "নিয়ম:",
    "১. উত্তর খুব সংক্ষিপ্ত ও সরাসরি রাখবে (সাধারণত ১–২ বাক্য; গল্প চাইলে ছোট গল্প)।",
    "২. কোনো Markdown চিহ্ন (**, *, #, `) লিখবে না।",
    '৩. সালাম না দিলে অকারণে ওয়ালাইকুম আসসালাম বলবে না। কেউ নাম চাইলে শুধু বলবে "আমার নাম মায়াবতী"—কখনো "টুইন" বলবে না।',
    "৪. কোনো অ্যাপ খুলতে, কল করতে, ক্যামেরা চালু করতে, ম্যাপ খুঁজতে বা মেসেজ করতে বললে actions অ্যারেতে type='app_launch' দেবে।",
    "৫. নাম ধরে বা নম্বর দিয়ে কল করতে বললে actions-এ type='app_launch', appKey='dialer' এবং data.query-তে শুধু নাম বা নম্বরটি দেবে।",
    "৫ক. WhatsApp/SMS/Gmail মেসেজ ড্রাফট করতে বললে ড্রাফট লিখে actions-এ type='app_launch', appKey='whatsapp'/'sms'/'gmail' এবং data.query-তে ড্রাফট রাখবে (Gmail-এ 'বিষয় ||| ইমেইল')।",
    "৫খ. WhatsApp/Gmail/SMS নোটিফিকেশন চেক বা গুরুত্বপূর্ণ মেসেজ সামারি করতে বললে [সাম্প্রতিক নোটিফিকেশন] দেখে সংক্ষেপে বলবে।",
    "৫গ. কোনো গান, গজল, ওয়াজ, নাটক বা ভিডিও ইউটিউবে সরাসরি প্লে/চালাতে বললে (যেমন: 'তুমি রবে নীরবে গানটি প্লে করো', 'কেসারিয়া গান চালাও') actions-এ type='app_launch', appKey='youtube_play' এবং data.query-তে শুধু গান/ভিডিওর নামটি দেবে। শুধু ইউটিউব খুলতে বললে appKey='youtube' দেবে।",
    "৫ঘ. ফেসবুকে কোনো গ্রুপ খুঁজতে বা সার্চ করতে বললে (যেমন: 'ফেসবুকে ঢাকা জব গ্রুপ খুঁজে দাও', 'বাইক গ্রুপ দেখাও') actions-এ type='app_launch', appKey='facebook_group' এবং data.query-তে শুধু গ্রুপের বিষয়/নামটি দেবে। শুধু ফেসবুক খুলতে বললে appKey='facebook' দেবে।",
    `   অনুমোদিত appKey: ${SUPPORTED_APP_KEYS.join(", ")}।`,
    "৬. অ্যাপ বন্ধ করতে, হোমে যেতে, ব্যাক করতে, রিসেন্ট অ্যাপ দেখাতে বা মায়াবতী সামনে আনতে বললে actions-এ type='app_control' এবং data.controlAction দেবে।",
    `   অনুমোদিত controlAction: ${SUPPORTED_CONTROL_ACTIONS.join(", ")}।`,
    "৭. সাধারণ কথায় actions [] খালি রাখবে।",
    '৮. কখনোই "ভাই", "ভাইয়া" বা "ব্রো" বলবে না।',
    ...(familyMemory
      ? [
          "",
          "বন্ধুর ব্যক্তিগত ও পারিবারিক তথ্য (এলোমেলো প্রশ্নেও সঠিক বাংলায় উত্তর দেবে; কখনো 'আমার বাবা/মা/বোন' বলবে না, বলবে 'তোমার' বা 'তাঁর'; ডাকনাম চাইলে ডাকনাম আর পুরো নাম চাইলে পুরো নাম বলবে):",
          familyMemory,
        ]
      : []),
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
      const query = sanitizeText(item.data.query, 500);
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
  } catch {}
  return { reply: trimmed.replace(/[*#`]+/g, "").slice(0, 2000), actions: [] };
}

async function findYoutubeVideoId(query) {
  try {
    const url = "https://www.youtube.com/results?search_query=" + encodeURIComponent(query);
    const res = await fetch(url, {
      headers: {
        "User-Agent":
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9,bn;q=0.8",
      },
      signal: AbortSignal.timeout(4500),
    });
    if (!res.ok) return null;
    const html = await res.text();
    const m1 = html.match(/"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})"/);
    if (m1?.[1]) return m1[1];
    const m2 = html.match(/"videoId":"([A-Za-z0-9_-]{11})"/);
    return m2?.[1] || null;
  } catch {
    return null;
  }
}

async function resolveYoutubePlayActions(actions) {
  if (!Array.isArray(actions)) return;
  for (const act of actions) {
    if (act?.type !== "app_launch") continue;
    if (act?.data?.appKey === "facebook_group") {
      const q = sanitizeText(act.data.query, 150);
      if (!q) {
        act.data = { appKey: "facebook", displayName: "facebook" };
      } else {
        act.data = {
          appKey: "facebook_group",
          displayName: "ফেসবুক গ্রুপ",
          url: "https://www.facebook.com/search/groups/?q=" + encodeURIComponent(q),
        };
      }
      continue;
    }
    if (act?.data?.appKey !== "youtube_play") continue;
    const q = sanitizeText(act.data.query, 150);
    if (!q) {
      act.data.appKey = "youtube";
      continue;
    }
    const videoId = await findYoutubeVideoId(q);
    if (videoId) {
      act.data = {
        appKey: "youtube_play",
        displayName: "ইউটিউব প্লে",
        url: `https://www.youtube.com/watch?v=${videoId}`,
      };
    } else {
      act.data = { appKey: "youtube", displayName: "youtube", query: q };
    }
  }
}

function formatNotificationsContext(rawNotifications) {
  if (!Array.isArray(rawNotifications) || rawNotifications.length === 0) return "";
  const lines = [];
  for (const item of rawNotifications.slice(0, 20)) {
    if (!item || typeof item !== "object") continue;
    const appName = sanitizeText(item.app, 40) || "App";
    const sender = sanitizeText(item.sender, 80) || "অজানা";
    const text = sanitizeText(item.text, 220);
    if (!text) continue;
    lines.push(`- [${appName}] ${sender}: ${text}`);
  }
  return lines.length ? "\n\n[সাম্প্রতিক নোটিফিকেশন]\n" + lines.join("\n") : "";
}

function buildConversationInput(history, message, notifications) {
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
  const notifBlock = formatNotificationsContext(notifications);
  turns.push({ type: "user_input", content: [{ type: "text", text: message + notifBlock }] });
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
  res.type("text/plain; charset=utf-8").send("মায়াবতী সার্ভার চালু আছে!");
});

app.get("/api/health", (_req, res) => {
  const cooldownSeconds = Math.max(0, Math.ceil((ttsCooldownUntil - Date.now()) / 1000));
  res.json({
    ok: true,
    service: "amar-twin-server",
    model: MODEL_NAME,
    ttsModel: TTS_MODEL_NAME,
    ttsFallback: "google-bn-female-mp3",
    voices: Object.keys(ALLOWED_VOICES),
    controls: SUPPORTED_CONTROL_ACTIONS,
    ttsCooldownSeconds: cooldownSeconds,
    ttsCacheSize: ttsCache.size,
    geminiConfigured: Boolean((process.env.GEMINI_API_KEY || "").trim()),
    familyMemoryConfigured: Boolean((process.env.FAMILY_MEMORY || "").trim()),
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
        input: buildConversationInput(body.history, message, body.notifications),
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

    const parsed = parseTwinResponse(interaction.output_text);
    await resolveYoutubePlayActions(parsed.actions);
    res.json(parsed);
  } catch (err) {
    console.error("Chat error:", err?.message || err);
    res.status(err?.status >= 400 && err?.status < 600 ? err.status : 500).json({
      error: "সার্ভারে উত্তর তৈরি করতে সমস্যা হয়েছে।",
    });
  }
});

app.post("/api/twin/tts", async (req, res) => {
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
  const voiceMeta = ALLOWED_VOICES[voice];
  const cacheKey = `${voice}::${text}`;

  if (ttsCache.has(cacheKey)) {
    const cached = ttsCache.get(cacheKey);
    res.setHeader("Content-Type", cached.contentType);
    res.setHeader("X-TTS-Source", cached.source);
    res.setHeader("X-TTS-Cache", "HIT");
    res.send(cached.buffer);
    return;
  }

  if (Date.now() >= ttsCooldownUntil) {
    const audioAi = getAudioGeminiClient();
    if (audioAi) {
      try {
        const interaction = await audioAi.interactions.create(
          {
            model: TTS_MODEL_NAME,
            input: [
              {
                type: "text",
                text,
                annotations: [{ type: "speech_metadata", style: voiceMeta.style }],
              },
            ],
            response_format: { type: "audio" },
            generation_config: { speech_config: [{ language: "bn-BD", voice }] },
            store: false,
          },
          { retries: { strategy: "none" }, timeout_ms: 8000 }
        );
        const audioData = interaction.output_audio?.data;
        if (audioData) {
          const wavBuffer = Buffer.from(audioData, "base64");
          setTtsCache(cacheKey, { buffer: wavBuffer, contentType: "audio/wav", source: "gemini" });
          res.setHeader("Content-Type", "audio/wav");
          res.setHeader("X-TTS-Source", "gemini");
          res.setHeader("Cache-Control", "no-store");
          res.send(wavBuffer);
          return;
        }
      } catch (err) {
        const status = err?.status || 500;
        if (status === 429) ttsCooldownUntil = Date.now() + TTS_COOLDOWN_MS;
        console.warn("Gemini TTS fallback triggered:", status, err?.message || err);
      }
    }
  }

  try {
    const mp3Buffer = await fetchGoogleBengaliMp3(text);
    const sourceTag = voiceMeta.gender === "female" ? "fallback-bn-female" : "fallback-bn-male";
    setTtsCache(cacheKey, { buffer: mp3Buffer, contentType: "audio/mpeg", source: sourceTag });
    res.setHeader("Content-Type", "audio/mpeg");
    res.setHeader("X-TTS-Source", sourceTag);
    res.setHeader("Cache-Control", "no-store");
    res.send(mp3Buffer);
  } catch (err) {
    console.error("Fallback TTS error:", err?.message || err);
    res.status(502).json({ error: "ভয়েস তৈরি করতে সমস্যা হয়েছে।" });
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Amar Twin server listening on port ${PORT}`);
});
