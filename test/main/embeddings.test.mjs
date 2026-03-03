import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  SearchIndex,
  fetchEmbedding,
  getEmbeddingBatchSize,
} from "../../build/core/embeddings.js";

describe("embeddings", () => {
  describe("getEmbeddingBatchSize", () => {
    it("returns a GPU-safe value between 5 and 10", () => {
      const value = getEmbeddingBatchSize();
      assert.ok(value >= 5 && value <= 10);
    });
  });

  describe("SearchIndex", () => {
    it("creates an instance", () => {
      const index = new SearchIndex();
      assert.ok(index);
    });

    it("has zero documents initially", () => {
      const index = new SearchIndex();
      assert.equal(index.getDocumentCount(), 0);
    });

    it("index method exists", () => {
      const index = new SearchIndex();
      assert.equal(typeof index.index, "function");
    });

    it("search method exists", () => {
      const index = new SearchIndex();
      assert.equal(typeof index.search, "function");
    });

    it("getDocumentCount method exists", () => {
      const index = new SearchIndex();
      assert.equal(typeof index.getDocumentCount, "function");
    });
  });

  describe("fetchEmbedding", () => {
    it("splits failing batches and preserves embedding order", async () => {
      const originalFetch = globalThis.fetch;
      const calls = [];
      globalThis.fetch = async (_url, options) => {
        const body = JSON.parse(options.body);
        const batch = Array.isArray(body.input) ? body.input : [body.input];
        calls.push(batch.map((value) => value.length));
        if (batch.length > 1) {
          return new Response("input length exceeds context length", { status: 400 });
        }
        return new Response(JSON.stringify({ embeddings: batch.map((value) => [value.length]) }), { status: 200 });
      };

      try {
        process.env.CONTEXTPLUS_EMBED_PROVIDER = "ollama";
        process.env.CONTEXTPLUS_EMBED_BASE_URL = "http://127.0.0.1:11434";
        const inputs = ["alpha", "beta", "gamma", "delta", "epsilon"];
        const vectors = await fetchEmbedding(inputs);
        assert.deepEqual(vectors, [[5], [4], [5], [5], [7]]);
        assert.ok(calls.some((batch) => batch.length > 1));
        assert.ok(calls.some((batch) => batch.length === 1));
      } finally {
        globalThis.fetch = originalFetch;
      }
    });

    it("shrinks oversized single inputs until they fit context", async () => {
      const originalFetch = globalThis.fetch;
      const seenLengths = [];
      globalThis.fetch = async (_url, options) => {
        const body = JSON.parse(options.body);
        const batch = Array.isArray(body.input) ? body.input : [body.input];
        seenLengths.push(batch[0].length);
        if (batch[0].length > 400) {
          return new Response("input length exceeds context length", { status: 400 });
        }
        return new Response(JSON.stringify({ embeddings: [[batch[0].length]] }), { status: 200 });
      };

      try {
        process.env.CONTEXTPLUS_EMBED_PROVIDER = "ollama";
        process.env.CONTEXTPLUS_EMBED_BASE_URL = "http://127.0.0.1:11434";
        const vectors = await fetchEmbedding("x".repeat(2048));
        assert.equal(vectors.length, 1);
        assert.ok(vectors[0][0] <= 400);
        assert.ok(seenLengths.length > 1);
      } finally {
        globalThis.fetch = originalFetch;
      }
    });
  });
});
