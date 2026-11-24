#!/usr/bin/env node
/**
 * ReefVision → Google Colab GPU launcher (uses the `colab` CLI).
 *
 *   npm run colab            # provision a T4 runtime, upload the repo, start the engine, print the public URL
 *   npm run colab:status     # session state
 *   npm run colab:logs       # tail of the remote server log
 *   npm run colab:stop       # release the Colab runtime (always do this when finished)
 *
 * Flow: pack the project (no weights/venvs/git) → `colab new` → `colab upload` →
 * `colab exec` a bootstrap that unpacks it and starts docs/run_colab_kaggle.py in the
 * background → wait for the "👉 https://..." line the runner prints (ngrok if
 * NGROK_AUTHTOKEN is in .env, otherwise a Cloudflare quick tunnel).
 */
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SESSION = process.env.COLAB_SESSION || "reefvision";
const GPU = process.env.COLAB_GPU || "T4";
const REMOTE_SRC = "/content/reefvision-src.tgz";
const REMOTE_DIR = "/content/ReefVision";
const REMOTE_LOG = "/content/reefvision.log";

const cmd = process.argv[2] || "start";

function colabBin() {
  const local = join(homedir(), ".local", "bin", "colab");
  if (existsSync(local)) return local;
  const probe = spawnSync("colab", ["version"], { encoding: "utf8" });
  if (probe.status === 0) return "colab";
  console.error("❌ `colab` CLI not found. Install it, or put it in ~/.local/bin/colab.");
  process.exit(1);
}
const COLAB = colabBin();

function colab(args, opts = {}) {
  const r = spawnSync(COLAB, args, { encoding: "utf8", stdio: opts.inherit ? "inherit" : "pipe", cwd: ROOT });
  if (r.status !== 0 && !opts.allowFail) {
    console.error(`❌ colab ${args.join(" ")} failed (exit ${r.status})`);
    if (r.stdout) console.error(r.stdout);
    if (r.stderr) console.error(r.stderr);
    process.exit(r.status ?? 1);
  }
  return r;
}

function ngrokTokenFromDotenv() {
  if (process.env.NGROK_AUTHTOKEN) return process.env.NGROK_AUTHTOKEN.trim();
  const p = join(ROOT, ".env");
  if (!existsSync(p)) return "";
  for (const raw of readFileSync(p, "utf8").split("\n")) {
    const line = raw.trim();
    if (line.startsWith("NGROK_AUTHTOKEN=")) return line.slice("NGROK_AUTHTOKEN=".length).trim().replace(/^['"]|['"]$/g, "");
  }
  return "";
}

function packSource() {
  const dir = mkdtempSync(join(tmpdir(), "reefvision-colab-"));
  const out = join(dir, "reefvision-src.tgz");
  // Tracked files only (keeps uploads/weights/venvs out), plus the built frontend bundle.
  const ls = spawnSync("git", ["ls-files", "-z"], { cwd: ROOT, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  if (ls.status !== 0) {
    console.error("❌ git ls-files failed:", ls.stderr);
    process.exit(1);
  }
  const skip = /\.(onnx|pth|pt|bin|dmg|pkg|exe|pdf|mp4|mov)$/i;
  const files = ls.stdout.split("\0").filter((f) => f && !skip.test(f) && !f.startsWith("demo_images/") && existsSync(join(ROOT, f)));
  if (existsSync(join(ROOT, "dist"))) files.push("dist");
  const r = spawnSync("tar", ["-czf", out, "-C", ROOT, "-T", "-"], { input: files.join("\n"), encoding: "utf8" });
  if (r.status !== 0) {
    console.error("❌ Packing the project failed:", r.stderr);
    process.exit(1);
  }
  const mb = (statSync(out).size / 1048576).toFixed(1);
  console.log(`  📦 Package size: ${mb} MB`);
  return out;
}

// Runs on the Colab VM: unpack the source, start the runner detached, wait for the public URL.
const BOOTSTRAP = `
import os, re, subprocess, tarfile, time
os.makedirs("${REMOTE_DIR}", exist_ok=True)
with tarfile.open("${REMOTE_SRC}") as t:
    t.extractall("${REMOTE_DIR}")
log = open("${REMOTE_LOG}", "w")
subprocess.Popen(
    ["python3", "${REMOTE_DIR}/docs/run_colab_kaggle.py"],
    cwd="${REMOTE_DIR}", stdout=log, stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("runner started; waiting for public URL (first run installs torch/onnxruntime, ~5-10 min)", flush=True)
seen = 0
deadline = time.time() + 1800
while time.time() < deadline:
    time.sleep(3)
    txt = open("${REMOTE_LOG}", errors="replace").read()
    if len(txt) > seen:
        print(txt[seen:], end="", flush=True)
        seen = len(txt)
    m = re.search(r"👉 (https://\\S+)", txt)
    if m:
        print("\\nPUBLIC_URL=" + m.group(1), flush=True)
        break
else:
    print("\\nTimed out waiting for the public URL. Run: npm run colab:logs", flush=True)
`;

const LOGS = `
print(open("${REMOTE_LOG}", errors="replace").read()[-6000:])
`;

function writeTemp(name, body) {
  const dir = mkdtempSync(join(tmpdir(), "reefvision-colab-"));
  const p = join(dir, name);
  writeFileSync(p, body);
  return p;
}

function sessionExists() {
  const r = colab(["sessions"], { allowFail: true });
  return new RegExp(`\\b${SESSION}\\b`).test(r.stdout || "");
}

function start() {
  console.log("🪸  ReefVision → Colab (" + GPU + ")");
  const who = colab(["whoami"], { allowFail: true });
  if (who.status !== 0) {
    console.error("❌ Not authenticated. Run `colab auth` in a terminal once, then retry.");
    process.exit(1);
  }

  if (sessionExists()) {
    console.log(`  ♻️  Session "${SESSION}" already exists — stopping it for a fresh deploy.`);
    colab(["stop", "-s", SESSION], { allowFail: true });
  }

  console.log("  📦 Packing project (excluding weights, venvs, git, exports)…");
  const tgz = packSource();

  console.log(`  🖥️  Creating Colab session "${SESSION}" with ${GPU} GPU…`);
  colab(["new", "-s", SESSION, "--gpu", GPU], { inherit: true });

  console.log("  ⬆️  Uploading source…");
  colab(["upload", tgz, REMOTE_SRC, "-s", SESSION], { inherit: true });

  const bootstrap = writeTemp("bootstrap.py", BOOTSTRAP);
  const envArgs = [];
  const token = ngrokTokenFromDotenv();
  if (token) envArgs.push("--env", `NGROK_AUTHTOKEN=${token}`);
  else console.log("  ℹ️  No NGROK_AUTHTOKEN in .env — the runner will use a Cloudflare quick tunnel.");

  console.log("  🚀 Starting engine on the VM (streaming remote output)…\n");
  const child = spawn(COLAB, ["exec", "-s", SESSION, "-f", bootstrap, "--timeout", "0", ...envArgs], {
    cwd: ROOT,
  });
  let urlFound = false;
  const onData = (buf) => {
    const text = buf.toString();
    process.stdout.write(text);
    if (/PUBLIC_URL=https:\/\/\S+/.test(text)) urlFound = true;
  };
  child.stdout.on("data", onData);
  child.stderr.on("data", (b) => process.stderr.write(b));
  child.on("close", (code) => {
    const hint = urlFound ? "" : "\n⚠️  No public URL printed. Check: npm run colab:logs";
    console.log(`\nExec finished (exit ${code}).${hint}`);
    console.log(`Stop the runtime when done:  npm run colab:stop`);
  });
}

function status() {
  colab(["status", "-s", SESSION], { inherit: true, allowFail: true });
}

function logs() {
  const p = writeTemp("logs.py", LOGS);
  colab(["exec", "-s", SESSION, "-f", p, "--timeout", "120"], { inherit: true, allowFail: true });
}

function stop() {
  colab(["stop", "-s", SESSION], { inherit: true, allowFail: true });
}

switch (cmd) {
  case "start": start(); break;
  case "status": status(); break;
  case "logs": logs(); break;
  case "stop": stop(); break;
  default:
    console.error("Usage: node scripts/colab-cloud.mjs [start|status|logs|stop]");
    process.exit(1);
}
