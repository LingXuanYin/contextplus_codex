import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  getEmbeddingClientConfig,
  getChatClientConfig,
} from "../../build/core/model-client.js";

const KEYS = [
  "CONTEXTPLUS_EMBED_PROVIDER",
  "CONTEXTPLUS_CHAT_PROVIDER",
  "CONTEXTPLUS_EMBED_BASE_URL",
  "CONTEXTPLUS_CHAT_BASE_URL",
  "OPENAI_EMBED_BASE_URL",
  "OPENAI_CHAT_BASE_URL",
  "OPENAI_BASE_URL",
  "OLLAMA_HOST",
];

function withCleanEnv(run) {
  const snapshot = Object.fromEntries(KEYS.map((key) => [key, process.env[key]]));
  for (const key of KEYS) delete process.env[key];
  try {
    run();
  } finally {
    for (const key of KEYS) {
      const value = snapshot[key];
      if (value === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
    }
  }
}

describe("model-client provider inference", () => {
  it("infers ollama when OLLAMA_HOST is set without provider overrides", () => {
    withCleanEnv(() => {
      process.env.OLLAMA_HOST = "http://localhost:12345";
      assert.equal(getEmbeddingClientConfig().provider, "ollama");
      assert.equal(getChatClientConfig().provider, "ollama");
    });
  });

  it("keeps openai when OPENAI_BASE_URL is set and no ollama host is present", () => {
    withCleanEnv(() => {
      process.env.OPENAI_BASE_URL = "https://api.openai.com";
      assert.equal(getEmbeddingClientConfig().provider, "openai");
      assert.equal(getChatClientConfig().provider, "openai");
    });
  });
});
