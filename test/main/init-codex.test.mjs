import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const execFileAsync = promisify(execFile);

describe("init-codex", () => {
  it("writes valid .codex/config.toml for npx runner", async () => {
    const cwd = await mkdtemp(join(tmpdir(), "contextplus-codex-"));
    try {
      await execFileAsync(
        process.execPath,
        [
          join(process.cwd(), "build", "index.js"),
          "init",
          "codex",
          "--runner=npx",
        ],
        { cwd },
      );
      const raw = await readFile(join(cwd, ".codex", "config.toml"), "utf8");
      assert.match(raw, /\[mcp_servers\.contextplus\]/);
      assert.match(raw, /command = "npx"/);
      assert.match(raw, /CONTEXTPLUS_EMBED_MODEL = "text-embedding-3-large"/);
      assert.match(raw, /CONTEXTPLUS_CHAT_MODEL = "gpt-4\.1-mini"/);
    } finally {
      await rm(cwd, { recursive: true, force: true });
    }
  });
});
