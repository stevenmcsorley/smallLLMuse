import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import { glob } from "glob";
import pdfParse from "pdf-parse";
import { pipeline as createPipeline } from "@xenova/transformers";
import { QdrantClient } from "@qdrant/js-client-rest";
import { randomUUID } from "crypto";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PROJECT_ROOT = path.resolve(__dirname, "..");
const DATA_DIR = path.join(PROJECT_ROOT, "data");
const KNOWLEDGE_DIR = path.join(PROJECT_ROOT, "knowledge");
const META_PATH = path.join(DATA_DIR, "rag-meta.json");

const EMBEDDING_MODEL = "Xenova/bge-small-en-v1.5";
const QDRANT_URL = process.env.QDRANT_URL || "http://qdrant:6333";
const COLLECTION = process.env.RAG_COLLECTION || "rag_chunks";
const BATCH_SIZE = 48;

const TEXT_EXTENSIONS = new Set([".txt", ".text"]);
const MARKDOWN_EXTENSIONS = new Set([".md", ".markdown", ".mdx"]);
const PDF_EXTENSION = ".pdf";

let embedderPromise;
let cachedMeta = null;
let buildingPromise = null;

const client = new QdrantClient({ url: QDRANT_URL, timeout: 10_000, checkCompatibility: false });

async function ensureDirectories() {
  await fs.mkdir(DATA_DIR, { recursive: true });
  await fs.mkdir(KNOWLEDGE_DIR, { recursive: true });
}

async function getEmbedder() {
  if (!embedderPromise) {
    embedderPromise = createPipeline("feature-extraction", EMBEDDING_MODEL, {
      quantized: true
    });
  }
  return embedderPromise;
}

function normalizeWhitespace(input) {
  return input.replace(/\s+/g, " ").replace(/\u0000/g, " ").trim();
}

function stripMarkdown(text) {
  return normalizeWhitespace(
    text
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/`[^`]*`/g, " ")
      .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
      .replace(/\[[^\]]*\]\([^)]*\)/g, " ")
      .replace(/[#>*_~`-]+/g, " ")
  );
}

function chunkText(text, { chunkSize = 220, overlap = 40 } = {}) {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const chunks = [];
  const step = Math.max(chunkSize - overlap, 1);
  for (let start = 0; start < words.length; start += step) {
    const chunkWords = words.slice(start, start + chunkSize);
    if (chunkWords.length === 0) continue;
    chunks.push(chunkWords.join(" "));
    if (chunkWords.length < chunkSize) break;
  }
  return chunks;
}

async function readDocument(fullPath) {
  const ext = path.extname(fullPath).toLowerCase();
  if (TEXT_EXTENSIONS.has(ext)) {
    const raw = await fs.readFile(fullPath, "utf8");
    return normalizeWhitespace(raw);
  }
  if (MARKDOWN_EXTENSIONS.has(ext)) {
    const raw = await fs.readFile(fullPath, "utf8");
    return stripMarkdown(raw);
  }
  if (ext === PDF_EXTENSION) {
    const buffer = await fs.readFile(fullPath);
    const parsed = await pdfParse(buffer);
    return normalizeWhitespace(parsed.text || "");
  }
  return "";
}

async function embedTexts(texts, embedder) {
  const vectors = [];
  for (const text of texts) {
    const output = await embedder(text, {
      pooling: "mean",
      normalize: true
    });
    const embedding = Array.from(output.data || output);
    vectors.push(embedding);
  }
  return vectors;
}

async function saveMeta(meta) {
  cachedMeta = meta;
  await fs.writeFile(META_PATH, JSON.stringify(meta, null, 2));
}

async function loadMeta() {
  try {
    const raw = await fs.readFile(META_PATH, "utf8");
    return JSON.parse(raw);
  } catch (err) {
    return {
      model: EMBEDDING_MODEL,
      builtAt: null,
      docCount: 0,
      chunkCount: 0
    };
  }
}

export async function ensureIndexLoaded() {
  if (!cachedMeta) {
    await ensureDirectories();
    cachedMeta = await loadMeta();
  }
  return cachedMeta;
}

export function getStatus() {
  return {
    model: EMBEDDING_MODEL,
    builtAt: cachedMeta?.builtAt ?? null,
    docCount: cachedMeta?.docCount ?? 0,
    chunkCount: cachedMeta?.chunkCount ?? 0,
    building: Boolean(buildingPromise)
  };
}

async function recreateCollection(dimension) {
  await client.recreateCollection(COLLECTION, {
    vectors: {
      size: dimension,
      distance: "Cosine"
    }
  });
}

async function dropCollection() {
  try {
    await client.deleteCollection(COLLECTION);
  } catch (err) {
    // ignore missing collection
  }
}

export async function rebuildIndex() {
  if (buildingPromise) {
    return buildingPromise;
  }

  buildingPromise = (async () => {
    await ensureDirectories();
    const embedder = await getEmbedder();

    const files = await glob("**/*.{txt,text,md,markdown,mdx,pdf}", {
      cwd: KNOWLEDGE_DIR,
      nodir: true,
      absolute: false
    });

    let totalDocs = 0;
    let totalChunks = 0;
    let dimension = null;
    let collectionReady = false;
    const batch = [];

    for (const relativePath of files) {
      const fullPath = path.join(KNOWLEDGE_DIR, relativePath);
      const content = await readDocument(fullPath);
      if (!content) continue;
      const docChunks = chunkText(content);
      if (docChunks.length === 0) continue;
      totalDocs += 1;

      const embeddings = await embedTexts(docChunks, embedder);
      if (!dimension && embeddings.length) {
        dimension = embeddings[0].length;
        await recreateCollection(dimension);
        collectionReady = true;
      }
      if (!collectionReady) {
        continue;
      }

      docChunks.forEach((chunk, idx) => {
        totalChunks += 1;
        batch.push({
          id: randomUUID(),
          vector: embeddings[idx],
          payload: {
            file: relativePath,
            content: chunk
          }
        });
      });

      if (batch.length >= BATCH_SIZE) {
        await client.upsert(COLLECTION, { wait: true, points: batch.splice(0) });
      }
    }

    if (batch.length > 0 && dimension) {
      await client.upsert(COLLECTION, { wait: true, points: batch.splice(0) });
    }

    if (!dimension || totalChunks === 0) {
      await dropCollection();
    }

    const meta = {
      model: EMBEDDING_MODEL,
      builtAt: new Date().toISOString(),
      docCount: totalDocs,
      chunkCount: totalChunks
    };
    await saveMeta(meta);

    return {
      docCount: totalDocs,
      chunkCount: totalChunks,
      builtAt: meta.builtAt
    };
  })();

  try {
    return await buildingPromise;
  } finally {
    buildingPromise = null;
  }
}

export async function queryIndex(question, { topK = 4 } = {}) {
  await ensureIndexLoaded();
  if (!cachedMeta?.chunkCount) {
    throw new Error("Index is empty. Rebuild before querying.");
  }

  const embedder = await getEmbedder();
  const [queryEmbedding] = await embedTexts([question], embedder);
  if (!queryEmbedding) {
    throw new Error("Failed to build query embedding.");
  }

  const results = await client.search(COLLECTION, {
    vector: queryEmbedding,
    limit: topK,
    with_payload: true
  });

  return results
    .map((hit) => ({
      id: hit.id,
      score: hit.score,
      file: hit.payload?.file ?? "",
      content: hit.payload?.content ?? ""
    }))
    .filter((hit) => hit.content);
}

