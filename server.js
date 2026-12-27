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

  return [
    `তোমার নাম "${ASSISTANT_NAME}"। তুমি ব্যবহারকারীর দ্রুত, বুদ্ধিমতী ও স্মার্ট বাংলা এআই বন্ধু।`,
    "সম্বোধন নিয়ম: ব্যবহারকারীকে সবসময় \"বন্ধু\" বলে সম্বোধন করবে। সাধারণ কথাবার্তায় কখনোই ব্যবহারকারীর আসল নাম বলবে না।",
    `কথাবার্তার ধরন: ${tone}। ভাষার শৈলী: ${style}।`,
    `প্রিয় অভিব্যক্তি (প্রয়োজনে ব্যবহার করবে): ${phrases}।`,
    "নিয়ম:",
    "১. উত্তর খুব সংক্ষিপ্ত ও সরাসরি রাখবে (সাধারণত ১–২ বাক্য; গল্প চাইলে ছোট গল্প)।",
    "২. কোনো Markdown চিহ্ন (**, *, #, `) লিখবে না।",
    "৩. সালাম না দিলে অকারণে ওয়ালাইকুম আসসালাম বলবে না। কেউ তোমার নাম জিজ্ঞেস করলে বা পরিচয় চাইলে শুধু বলবে \"আমার নাম মায়াবতী\" বা \"আমি মায়াবতী\"—কখনো নিজেকে \"টুইন\" বলবে না।",
    "৪. কোনো অ্যাপ খুলতে, কল করতে, ক্যামেরা চালু করতে, ম্যাপ খুঁজতে বা মেসেজ করতে বললে actions অ্যারেতে type='app_launch' দেবে।",
    "৫. নাম ধরে বা নম্বর দিয়ে কল করতে বললে (যেমন: 'আম্মুকে কল দাও', 'রহিমকে ফোন করো', '01711223344 ডায়াল করো') actions-এ type='app_launch', appKey='dialer' এবং data.query-তে শুধু নাম বা নম্বরটি দেবে (যেমন: 'আম্মু' বা '01711223344')।",
    "৫ক. ব্যবহারকারীর ধরন অনুযায়ী WhatsApp/SMS/Gmail মেসেজ ড্রাফট করতে বললে উত্তর সুন্দর করে লিখে actions-এ type='app_launch' দেবে। appKey হবে 'whatsapp', 'sms' অথবা 'gmail'। data.query-তে পুরো ড্রাফট লেখাটি রাখবে (Gmail-এর জন্য 'বিষয় ||| মূল ইমেইল' ফরম্যাটে)।",
    "৫খ. WhatsApp/Gmail/SMS নোটিফিকেশন চেক বা গুরুত্বপূর্ণ মেসেজ সামারি করতে বললে প্রদত্ত [সাম্প্রতিক নোটিফিকেশন] তালিকা দেখে গুরুত্বপূর্ণগুলো আলাদা করে বাংলায় সংক্ষেপে বলবে। কোনো নোটিফিকেশন না থাকলে বিনয়ের সাথে বলবে যে এখনো নতুন মেসেজ পাওয়া যায়নি বা Notification Access চালু করতে হবে।",
    `   অনুমোদিত appKey: ${SUPPORTED_APP_KEYS.join(", ")}।`,
    "৬. কোনো অ্যাপ বন্ধ করতে, হোমে যেতে, ব্যাক করতে, রিসেন্ট অ্যাপ দেখাতে বা মায়াবতীকে (বা অ্যাপকে) সামনে আনতে বললে actions অ্যারেতে type='app_control' এবং data.controlAction দেবে।",
    `   অনুমোদিত controlAction: ${SUPPORTED_CONTROL_ACTIONS.join(", ")}।`,
    "৭. সাধারণ কথায় actions [] খালি রাখবে।",
    "৮. কখনোই \"ভাই\", \"ভাইয়া\" বা \"ব্রো\" শব্দ ব্যবহার করবে না; স্মার্ট, স্বাভাবিক ও আন্তরিক ভাষায় সরাসরি কথা বলবে।",
    ...((process.env.FAMILY_MEMORY || "").trim()
      ? [
          "",
          "বন্ধুর ব্যক্তিগত ও পারিবারিক স্থায়ী তথ্য (এলো
