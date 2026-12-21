// Writes a Colab/Kaggle provider from pi.models.json into pi's models.json and scales
// maxTokens + per-launch compaction budgets to the server's context window; other providers and
// settings are kept.
//   node pi-models.mjs <pi.models.json> <server-url> <context> [provider]
// provider defaults to "colab". qpi passes "colab-<shell pid>" with its own launch's URL and exact
// context, so sessions running at the same time don't overwrite each other's settings (pi rereads
// models.json, e.g. for a subagent or /model). Entries of shells that have exited are removed.
// pi.models.json offers Qwen's three thinking levels, low/medium/xhigh; pi's other levels are hidden
// and clamp to the nearest of them (off -> low, high -> xhigh).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [template, url, context, name = "colab"] = process.argv.slice(2);
if (!template || !url || !context) {
  console.error("usage: node pi-models.mjs <pi.models.json> <server-url> <context> [provider]");
  process.exit(2);
}
const ctx = Number(context);
if (!Number.isFinite(ctx) || ctx <= 0) {
  console.error(`invalid context: ${context}`);
  process.exit(2);
}
const dir = process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".pi", "agent");
const file = path.join(dir, "models.json");
const settingsFile = path.join(dir, "settings.json");

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e.code === "EPERM";
  }
}

function activeProvider(key) {
  const m = key.match(/^colab-(\d+)(?:\/|$)/);
  return !m || alive(Number(m[1]));
}

// Uses a directory lock (the same mechanism proper-lockfile uses for settings.json) so concurrent
// qpi launches and running pi processes serialize updates safely.
function withLock(target, fn) {
  const lock = `${target}.lock`;
  for (let i = 0; ; i++) {
    try {
      fs.mkdirSync(lock);
      break;
    } catch (e) {
      if (e.code !== "EEXIST") throw e;
      try {
        if (Date.now() - fs.statSync(lock).mtimeMs > 10000) {
          fs.rmSync(lock, { recursive: true, force: true });   // left by a killed run
        }
      } catch {}
      if (i > 200) throw new Error(`${lock} is held; remove it if no qpi is starting`);
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
  try {
    return fn();
  } finally {
    try { fs.rmSync(lock, { recursive: true, force: true }); } catch {}
  }
}

function writeJsonAtomic(target, data) {
  const tmp = `${target}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n");
  fs.renameSync(tmp, target);   // a pi reading it never sees half a file
}

// Scale output and compaction budgets to the picked server's context window: pi's defaults
// (keepRecentTokens=20000, reserveTokens=16384) assume 128k+ contexts and starve max_tokens
// after compaction on smaller servers (like 49k T4s) when tools+prompt use ~15k-18k tokens.
const maxTokens = Math.min(16384, Math.max(4096, Math.floor(ctx / 4)));
const reserveTokens = Math.min(16384, Math.max(8192, maxTokens + 4096));
const keepRecentTokens = Math.min(20000, Math.max(4000, Math.round((ctx - 32768) * 0.375)));

fs.mkdirSync(dir, { recursive: true });
const provider = JSON.parse(fs.readFileSync(template, "utf8")).providers.colab;
provider.baseUrl = `${url.replace(/\/+$/, "")}/v1`;
for (const model of provider.models) {
  model.contextWindow = ctx;
  model.maxTokens = maxTokens;
}

withLock(file, () => {
  const config = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {};
  const providers = {};
  for (const [key, value] of Object.entries(config.providers || {})) {
    if (activeProvider(key)) providers[key] = value;
  }
  providers[name] = provider;
  config.providers = providers;
  writeJsonAtomic(file, config);
});

withLock(settingsFile, () => {
  const settings = fs.existsSync(settingsFile) ? JSON.parse(fs.readFileSync(settingsFile, "utf8")) : {};
  const compaction = typeof settings.compaction === "object" && settings.compaction !== null ? settings.compaction : {};
  const overrides = {};
  for (const [key, value] of Object.entries(compaction.modelOverrides || {})) {
    if (activeProvider(key)) overrides[key] = value;
  }
  for (const model of provider.models) {
    overrides[`${name}/${model.id}`] = { reserveTokens, keepRecentTokens };
  }
  compaction.modelOverrides = overrides;
  settings.compaction = compaction;
  writeJsonAtomic(settingsFile, settings);
});
