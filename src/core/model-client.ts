// Unified AI client for OpenAI-compatible chat and embedding endpoints
// FEATURE: Shared model gateway with independent auth and base URLs

interface OpenAIEmbeddingResponse {
  data?: Array<{ embedding?: number[]; index?: number }>;
}

interface OllamaEmbeddingResponse {
  embeddings?: number[][];
}

interface OpenAIChatResponse {
  choices?: Array<{ message?: { content?: string | null } }>;
}

interface OllamaChatResponse {
  message?: { content?: string | null };
}

export interface EmbeddingClientConfig {
  model: string;
  baseUrl: string;
  apiKey: string;
  provider: "openai" | "ollama";
}

export interface ChatClientConfig {
  model: string;
  baseUrl: string;
  apiKey: string;
  provider: "openai" | "ollama";
}

const DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434";

type BaseUrlSource = "contextplus" | "openai" | "ollama" | "default";

interface ResolvedBaseUrl {
  baseUrl: string;
  source: BaseUrlSource;
}

function normalizeBaseUrl(input: string): string {
  return input.replace(/\/+$/, "");
}

function parseProvider(raw: string | undefined): "openai" | "ollama" | "auto" {
  const value = (raw ?? "auto").toLowerCase();
  if (value === "openai") return "openai";
  if (value === "ollama") return "ollama";
  return "auto";
}

function inferProvider(
  baseUrl: string,
  requested: "openai" | "ollama" | "auto",
  source: BaseUrlSource,
): "openai" | "ollama" {
  if (requested === "openai" || requested === "ollama") return requested;
  if (source === "ollama" || source === "default") return "ollama";
  try {
    const parsed = new URL(baseUrl);
    if (parsed.hostname.toLowerCase().includes("ollama")) return "ollama";
    if (parsed.pathname.startsWith("/api")) return "ollama";
    if (parsed.pathname.startsWith("/v1")) return "openai";
  } catch {
    // Ignore malformed URLs and fall back to default provider.
  }
  return "openai";
}

function resolveEmbeddingBaseUrl(): ResolvedBaseUrl {
  if (process.env.CONTEXTPLUS_EMBED_BASE_URL) {
    return { baseUrl: normalizeBaseUrl(process.env.CONTEXTPLUS_EMBED_BASE_URL), source: "contextplus" };
  }
  if (process.env.OPENAI_EMBED_BASE_URL) {
    return { baseUrl: normalizeBaseUrl(process.env.OPENAI_EMBED_BASE_URL), source: "openai" };
  }
  if (process.env.OPENAI_BASE_URL) {
    return { baseUrl: normalizeBaseUrl(process.env.OPENAI_BASE_URL), source: "openai" };
  }
  if (process.env.OLLAMA_HOST) {
    return { baseUrl: normalizeBaseUrl(process.env.OLLAMA_HOST), source: "ollama" };
  }
  return { baseUrl: DEFAULT_OLLAMA_BASE_URL, source: "default" };
}

function resolveChatBaseUrl(): ResolvedBaseUrl {
  if (process.env.CONTEXTPLUS_CHAT_BASE_URL) {
    return { baseUrl: normalizeBaseUrl(process.env.CONTEXTPLUS_CHAT_BASE_URL), source: "contextplus" };
  }
  if (process.env.OPENAI_CHAT_BASE_URL) {
    return { baseUrl: normalizeBaseUrl(process.env.OPENAI_CHAT_BASE_URL), source: "openai" };
  }
  if (process.env.OPENAI_BASE_URL) {
    return { baseUrl: normalizeBaseUrl(process.env.OPENAI_BASE_URL), source: "openai" };
  }
  if (process.env.OLLAMA_HOST) {
    return { baseUrl: normalizeBaseUrl(process.env.OLLAMA_HOST), source: "ollama" };
  }
  return { baseUrl: DEFAULT_OLLAMA_BASE_URL, source: "default" };
}

export function getEmbeddingClientConfig(): EmbeddingClientConfig {
  const { baseUrl, source } = resolveEmbeddingBaseUrl();
  const requestedProvider = parseProvider(process.env.CONTEXTPLUS_EMBED_PROVIDER);
  return {
    model: process.env.CONTEXTPLUS_EMBED_MODEL ?? process.env.OLLAMA_EMBED_MODEL ?? "nomic-embed-text",
    baseUrl,
    apiKey: process.env.CONTEXTPLUS_EMBED_API_KEY ?? process.env.OPENAI_API_KEY ?? process.env.OLLAMA_API_KEY ?? "",
    provider: inferProvider(baseUrl, requestedProvider, source),
  };
}

export function getChatClientConfig(): ChatClientConfig {
  const { baseUrl, source } = resolveChatBaseUrl();
  const requestedProvider = parseProvider(process.env.CONTEXTPLUS_CHAT_PROVIDER);
  return {
    model: process.env.CONTEXTPLUS_CHAT_MODEL ?? process.env.OLLAMA_CHAT_MODEL ?? "llama3.2",
    baseUrl,
    apiKey: process.env.CONTEXTPLUS_CHAT_API_KEY ?? process.env.OPENAI_API_KEY ?? process.env.OLLAMA_API_KEY ?? "",
    provider: inferProvider(baseUrl, requestedProvider, source),
  };
}

function getAuthHeaders(apiKey: string): Record<string, string> {
  if (!apiKey) return {};
  return { Authorization: `Bearer ${apiKey}` };
}

async function postJson<T>(url: string, body: unknown, apiKey: string): Promise<T> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(apiKey),
    },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const message = await response.text();
    throw new Error(`Model endpoint request failed (${response.status}): ${message.slice(0, 500)}`);
  }
  return response.json() as Promise<T>;
}

export async function createEmbeddings(input: string[], config: EmbeddingClientConfig = getEmbeddingClientConfig()): Promise<number[][]> {
  if (config.provider === "ollama") {
    const response = await postJson<OllamaEmbeddingResponse>(`${config.baseUrl}/api/embed`, {
      model: config.model,
      input,
    }, config.apiKey);
    if (!response.embeddings || response.embeddings.length !== input.length) {
      throw new Error("Invalid Ollama embedding response format");
    }
    return response.embeddings;
  }
  const response = await postJson<OpenAIEmbeddingResponse>(`${config.baseUrl}/v1/embeddings`, {
    model: config.model,
    input,
  }, config.apiKey);
  const ordered = (response.data ?? [])
    .map((entry, position) => ({
      embedding: entry.embedding,
      index: Number.isFinite(entry.index) ? Number(entry.index) : position,
    }))
    .filter((entry): entry is { embedding: number[]; index: number } => Array.isArray(entry.embedding))
    .sort((a, b) => a.index - b.index);
  if (ordered.length !== input.length) {
    throw new Error("Invalid OpenAI embedding response format");
  }
  return ordered.map((entry) => entry.embedding);
}

export async function createChatCompletion(prompt: string, config: ChatClientConfig = getChatClientConfig()): Promise<string> {
  if (config.provider === "ollama") {
    const response = await postJson<OllamaChatResponse>(`${config.baseUrl}/api/chat`, {
      model: config.model,
      messages: [{ role: "user", content: prompt }],
      stream: false,
    }, config.apiKey);
    return response.message?.content ?? "";
  }
  const response = await postJson<OpenAIChatResponse>(`${config.baseUrl}/v1/chat/completions`, {
    model: config.model,
    messages: [{ role: "user", content: prompt }],
  }, config.apiKey);
  return response.choices?.[0]?.message?.content ?? "";
}
