// server.js
import express from "express";
import fetch from "node-fetch";
import multer from "multer";
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import {
  ensureIndexLoaded,
  getStatus as getRagStatus,
  rebuildIndex,
  queryIndex
} from "./rag/index.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json());
app.use(express.static("public"));

const OLLAMA_URL = process.env.OLLAMA_URL || "http://llm:11434";
const IMAGEGEN_URL = process.env.IMAGEGEN_URL || "http://imagegen:8082";
// Default to qwen 0.5B instruct; override with OLLAMA_MODEL env if you want smollm, etc.
const MODEL = process.env.OLLAMA_MODEL || "qwen2.5:0.5b-instruct";
const KNOWLEDGE_DIR = path.join(__dirname, "knowledge");

async function ensureKnowledgeDir() {
  await fs.mkdir(KNOWLEDGE_DIR, { recursive: true });
}

await ensureKnowledgeDir();

const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, KNOWLEDGE_DIR);
  },
  filename: (req, file, cb) => {
    const base = file.originalname || "upload";
    const safe = base.replace(/[^a-zA-Z0-9.\-_]+/g, "_");
    cb(null, safe);
  }
});

const upload = multer({ storage });
console.log("Server booting...");

// A terse, format-focused system prompt to reduce rambling and enforce outputs.
const SYSTEM = `
You are a terse utility model. Follow instructions exactly.
- If asked for one label, output ONE WORD ONLY from the allowed set.
- If asked for JSON, output ONLY minified JSON with the exact requested keys.
- If asked for <=N words, do NOT exceed the limit.
Never add commentary, code fences, backticks, or extra text.
`.trim();

async function llmChat({ messages, jsonMode = false, maxTokens = 96 }) {
  const body = {
    model: MODEL,
    messages,
    stream: false,
    // Safer decoding + short generations
    options: {
      temperature: 0.2,
      top_p: 0.9,
      repeat_penalty: 1.1,
      num_predict: maxTokens
    },
    // Stop if the model starts adding junky markers
    stop: ["```", "</json>", "</end>"]
  };
  if (jsonMode) body.format = "json";

  const r = await fetch(`${OLLAMA_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });

  if (!r.ok) {
    const t = await r.text().catch(() => "");
    throw new Error(`LLM HTTP ${r.status}: ${t}`);
  }
  const data = await r.json();
  return (data?.message?.content ?? "").trim();
}

// --- tiny post-process helpers to harden outputs ---
function clampWords(s, max) {
  const words = String(s).split(/\s+/).filter(Boolean);
  return words.slice(0, max).join(" ");
}
const ONE_LABEL = (allowed) => (s) => {
  const token = (String(s).match(/[A-Za-z]+/g) || [""])[0].toLowerCase();
  return allowed.map(x => x.toLowerCase()).includes(token) ? token : "unknown";
};

// Unified endpoint with small “task” switches.
// Body accepts either { messages: [...] } OR { prompt: "..." }.
// Optional fields: task ("free" | "json" | "one_label" | "short"), allowed (array), maxWords (int)
app.post("/api/chat", async (req, res) => {
  try {
    const {
      messages = [],
      prompt = "",
      task = "free",
      allowed = [],
      maxWords = 12
    } = req.body || {};

    // Build chat with a system message for better instruction-following
    const chat = [{ role: "system", content: SYSTEM }];

    if (messages.length > 0) {
      // take user’s existing chat, but prepend system
      chat.push(...messages);
    } else {
      // simple single-turn prompt
      chat.push({ role: "user", content: String(prompt || "") });
    }

    // Route by task
    if (task === "json") {
      const out = await llmChat({ messages: chat, jsonMode: true, maxTokens: 128 });
      // Try to return parsed JSON; if parse fails, return raw string so caller can see the issue
      try { return res.json({ reply: JSON.parse(out) }); } catch { return res.json({ reply: out }); }
    }

    if (task === "one_label") {
      const out = await llmChat({ messages: chat, maxTokens: 4 });
      return res.json({ reply: ONE_LABEL(allowed)(out) });
    }

    if (task === "short") {
      const out = await llmChat({ messages: chat, maxTokens: Math.max(8, maxWords * 2) });
      return res.json({ reply: clampWords(out, maxWords) });
    }

    // default free text, but still short-ish
    const out = await llmChat({ messages: chat, maxTokens: 96 });
    return res.json({ reply: out });

  } catch (err) {
    console.error("Server error:", err);
    res.status(500).json({ error: err.message || "Internal Server Error" });
  }
});

// --- Realtime Analyzer (JSON-only) ---
const ANALYZER_SYSTEM = `
You are a neutral, domain-agnostic text analyst.
Input: a short free-form text (any topic).
Output: ONLY minified JSON with exactly these keys:
{
 "summary": string (<=12 words),
 "sentiment": "positive"|"neutral"|"negative",
 "urgency": "low"|"normal"|"urgent",
 "keywords": [up to 5 meaningful content words, lowercase, no stopwords]
}
Guidelines:
- Infer sentiment/urgency from semantics and tone only.
- Use "neutral" and "normal" only when cues are genuinely mixed or weak.
- If the text mentions outages, errors, incidents, refunds, fraud, damage, loss, delays, or risk, sentiment should be "negative".
- If the text mentions praise, success, growth, improvements, wins, or positive outcomes, sentiment should be "positive".
- If the text includes immediate actions (rollback, freeze, escalate, urgent, emergency), urgency should be "urgent".
- Keywords must be informative nouns/adjectives/verbs, not function words or numbers-only tokens.
- No extra fields, no explanations, no code fences.
`.trim();

const STOP = new Set(("a,an,the,and,or,of,for,to,in,on,at,by,with,from,as,that,this,these,those," +
  "is,are,was,were,be,been,being,it,its,into,over,under,after,before,about,via,per,than," +
  "not,no,yes,if,then,else,when,while,do,does,did,done,can,could,should,would,may,might," +
  "we,us,our,you,your,they,them,their,he,him,his,she,her,hers,i,me,my").split(","));

const NEGATIVE_HINTS = new Set([
  "outage", "error", "errors", "incident", "incidents", "rollback", "downtime",
  "refund", "refunds", "fraud", "damage", "damaged", "loss", "losses", "delay",
  "delays", "risk", "risky", "failure", "failed", "timeout", "timeouts", "spike"
]);
const POSITIVE_HINTS = new Set([
  "praise", "praised", "success", "successful", "growth", "improve", "improved",
  "win", "wins", "increase", "increased", "boost", "boosted", "positive", "great"
]);
const URGENT_HINTS = new Set([
  "urgent", "emergency", "immediately", "asap", "rollback", "freeze", "escalate",
  "escalation", "paging", "page", "outage"
]);

function tokenize(text) {
  return (String(text || "").toLowerCase().match(/\b[a-z][a-z0-9\-]+\b/g) || []);
}

function detectSentiment(text) {
  const tokens = tokenize(text);
  let neg = 0;
  let pos = 0;
  for (const t of tokens) {
    if (NEGATIVE_HINTS.has(t)) neg += 1;
    if (POSITIVE_HINTS.has(t)) pos += 1;
  }
  if (neg > pos && neg >= 1) return "negative";
  if (pos > neg && pos >= 1) return "positive";
  return "neutral";
}

function detectUrgency(text) {
  const tokens = tokenize(text);
  for (const t of tokens) {
    if (URGENT_HINTS.has(t)) return "urgent";
  }
  return "normal";
}

function cleanKeywords(arr) {
  const out = [];
  for (const w of (Array.isArray(arr) ? arr : [])) {
    const t = String(w).toLowerCase().replace(/[^a-z0-9\-]+/g, "");
    if (!t || t.length < 3 || STOP.has(t)) continue;
    if (!out.includes(t)) out.push(t);
    if (out.length >= 5) break;
  }
  return out;
}

function sanitizeKeywords(candidate, fallback) {
  const pool = cleanKeywords(candidate);
  const fallbackWords = (String(fallback || "")
    .toLowerCase()
    .match(/\b[^\W\d_]{3,}\b/g) || [])
    .filter(word => !STOP.has(word));

  for (const word of fallbackWords) {
    if (pool.length >= 5) break;
    if (!pool.includes(word)) pool.push(word);
  }

  let idx = 0;
  while (pool.length < 3 && idx < fallbackWords.length) {
    const word = fallbackWords[idx++];
    if (!pool.includes(word)) pool.push(word);
  }

  return pool.slice(0, 5);
}

function finalizeAnalysis(raw, text) {
  let parsed;
  try {
    parsed = JSON.parse(String(raw || "").trim());
  } catch {
    parsed = {
      summary: "",
      sentiment: "neutral",
      urgency: "normal",
      keywords: []
    };
  }

  parsed.summary = clampWords(parsed.summary || "", 12);

  const S = ["positive", "neutral", "negative"];
  const U = ["low", "normal", "urgent"];

  const sentiment = String(parsed.sentiment || "").toLowerCase();
  const urgency = String(parsed.urgency || "").toLowerCase();

  parsed.sentiment = S.includes(sentiment) ? sentiment : "neutral";
  parsed.urgency = U.includes(urgency) ? urgency : "normal";

  const hintedSentiment = detectSentiment(text);
  if (parsed.sentiment === "neutral" && hintedSentiment !== "neutral") {
    parsed.sentiment = hintedSentiment;
  }

  const hintedUrgency = detectUrgency(text);
  if (parsed.urgency === "normal" && hintedUrgency === "urgent") {
    parsed.urgency = "urgent";
  }
  parsed.keywords = sanitizeKeywords(parsed.keywords, text);

  return parsed;
}

app.get("/api/analyze", async (req, res) => {
  try {
    const text = String(req.query.text || "");
    if (!text.trim()) {
      res.status(400).json({ error: "text query required" });
      return;
    }

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    if (typeof res.flushHeaders === "function") res.flushHeaders();

    const chat = [
      { role: "system", content: SYSTEM },
      { role: "system", content: ANALYZER_SYSTEM },
      { role: "user", content: `Analyze:\n${text}` }
    ];
    const out = await (async () => {
      const body = {
        model: MODEL,
        messages: chat,
        stream: true,
        options: { temperature: 0.2, top_p: 0.9, repeat_penalty: 1.1, num_predict: 120 },
        stop: ["```", "</json>", "</end>"],
        format: "json"
      };
      const controller = new AbortController();
      req.on("close", () => controller.abort());

      const r = await fetch(`${OLLAMA_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal
      });
      if (!r.ok) throw new Error(`LLM HTTP ${r.status}: ${await r.text()}`);

      if (!r.body) throw new Error("LLM stream missing body");

      const decoder = new TextDecoder();
      let buffer = "";
      let collected = "";

      for await (const chunk of r.body) {
        const piece = decoder.decode(chunk, { stream: true });
        buffer += piece;

        let newline;
        while ((newline = buffer.indexOf("\n")) !== -1) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (!line) continue;
          let payload;
          try {
            payload = JSON.parse(line);
          } catch {
            continue;
          }
          const content = payload?.message?.content;
          if (content) {
            collected += content;
            res.write(`data: ${JSON.stringify({ type: "chunk", content })}\n\n`);
          }
          if (payload?.response) {
            collected = payload.response;
          }
          if (payload?.done) {
            return collected;
          }
        }
      }
      return collected;
    })();

    const parsed = finalizeAnalysis(out, text);
    res.write(`data: ${JSON.stringify({ type: "done", data: parsed })}\n\n`);
    res.write("data: [DONE]\n\n");
    res.end();
  } catch (e) {
    console.error("analyze error:", e);
    try {
      res.write(`data: ${JSON.stringify({ type: "error", message: e.message || "analyze failed" })}\n\n`);
      res.write("data: [DONE]\n\n");
      res.end();
    } catch {
      if (!res.headersSent) {
        res.status(500).json({ error: e.message || "analyze failed" });
      }
    }
  }
});

app.post("/api/image", async (req, res) => {
  try {
    const {
      prompt = "",
      numInferenceSteps = 15,
      guidanceScale = 7.5,
      negativePrompt = ""
    } = req.body || {};

    if (!String(prompt).trim()) {
      res.status(400).json({ error: "prompt is required" });
      return;
    }

    const payload = {
      prompt,
      num_inference_steps: numInferenceSteps,
      guidance_scale: guidanceScale
    };
    if (String(negativePrompt || "").trim()) {
      payload.negative_prompt = negativePrompt;
    }

    const r = await fetch(`${IMAGEGEN_URL}/api/image`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!r.ok) {
      const text = await r.text().catch(() => "");
      throw new Error(`image service ${r.status}: ${text}`);
    }

    const data = await r.json();
    res.json(data);
  } catch (err) {
    console.error("image error:", err);
    res.status(500).json({ error: err.message || "image generation failed" });
  }
});

app.get("/api/rag/status", async (req, res) => {
  try {
    await ensureIndexLoaded();
    res.json(getRagStatus());
  } catch (err) {
    console.error("rag status error:", err);
    res.status(500).json({ error: err.message || "rag status failed" });
  }
});

app.post("/api/rag/rebuild", async (req, res) => {
  try {
    const result = await rebuildIndex();
    res.json({ ok: true, ...result });
  } catch (err) {
    console.error("rag rebuild error:", err);
    res.status(500).json({ error: err.message || "rag rebuild failed" });
  }
});

app.post("/api/rag/query", async (req, res) => {
  try {
    const { question = "", topK = 4 } = req.body || {};
    if (!String(question).trim()) {
      res.status(400).json({ error: "question is required" });
      return;
    }
    const k = Math.min(Math.max(Number(topK) || 4, 1), 10);
    const hits = await queryIndex(question, { topK: k });
    const context = hits.map((hit, idx) => `Source ${idx + 1} (${hit.file}):\n${hit.content}`).join("\n\n");
    const prompt = `
You are a helpful assistant answering questions using the provided context. 
If the answer is not contained within the context, say you do not know.

Context:
${context}

Question: ${question}
Answer in concise paragraphs:
`.trim();

    const chat = [
      { role: "system", content: SYSTEM },
      { role: "user", content: prompt }
    ];

    const answer = await llmChat({ messages: chat, maxTokens: 256 });
    res.json({ answer, sources: hits });
  } catch (err) {
    console.error("rag query error:", err);
    res.status(500).json({ error: err.message || "rag query failed" });
  }
});

app.post("/api/rag/upload", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) {
      res.status(400).json({ error: "file is required" });
      return;
    }
    const autoRebuild = String(req.query.rebuild || "").toLowerCase() === "true";
    let rebuildInfo = null;
    if (autoRebuild) {
      rebuildInfo = await rebuildIndex();
    }
    res.json({
      ok: true,
      file: req.file.filename,
      size: req.file.size,
      ...(rebuildInfo ? { rebuild: rebuildInfo } : {})
    });
  } catch (err) {
    console.error("rag upload error:", err);
    res.status(500).json({ error: err.message || "rag upload failed" });
  }
});

app.get("/api/rag/files", async (req, res) => {
  try {
    await ensureKnowledgeDir();
    const entries = await fs.readdir(KNOWLEDGE_DIR, { withFileTypes: true });
    const files = await Promise.all(entries.filter((ent) => ent.isFile()).map(async (ent) => {
      const full = path.join(KNOWLEDGE_DIR, ent.name);
      const stat = await fs.stat(full);
      return {
        name: ent.name,
        size: stat.size,
        mtime: stat.mtime.toISOString()
      };
    }));
    res.json({ files });
  } catch (err) {
    console.error("rag files error:", err);
    res.status(500).json({ error: err.message || "rag files failed" });
  }
});

app.delete("/api/rag/files", async (req, res) => {
  try {
    const target = String(req.query.name || "").trim();
    if (!target) {
      res.status(400).json({ error: "name query required" });
      return;
    }
    await ensureKnowledgeDir();
    const resolved = path.join(KNOWLEDGE_DIR, target);
    if (!resolved.startsWith(KNOWLEDGE_DIR)) {
      res.status(400).json({ error: "invalid path" });
      return;
    }
    await fs.rm(resolved, { force: true });
    res.json({ ok: true });
  } catch (err) {
    console.error("rag delete error:", err);
    res.status(500).json({ error: err.message || "rag delete failed" });
  }
});

const routes = app._router.stack
  .filter(r => r.route && r.route.path)
  .map(r => `${Object.keys(r.route.methods).join(",").toUpperCase()} ${r.route.path}`);
console.log("Registered routes:", routes);

app.listen(3000, () => console.log("✅ Web server running on :3000 (host maps to your :3004)"));
