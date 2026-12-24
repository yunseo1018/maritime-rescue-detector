// 웹페이지 조작을 자동으로 녹화한다: 예시 선택 → 슬라이더 이동 → 업로드.
// 서버를 먼저 띄운다.  node scripts/record_web_demo.mjs http://127.0.0.1:8123/
// 헤드리스 Edge 화면을 한 장씩 찍어 portfolio_assets/web_demo.mp4 로 만든다 (ffmpeg 필요).
import { spawn, execFileSync } from "node:child_process";
import { writeFileSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const URL_ = process.argv[2] || "http://127.0.0.1:8000/";
const UPLOAD = join(ROOT, "data", "demo_examples", "example3.jpg");
const work = mkdtempSync(join(tmpdir(), "webdemo-"));
const OUT = join(ROOT, "portfolio_assets");
const sleep = ms => new Promise(r => setTimeout(r, ms));
mkdirSync(OUT, { recursive: true });

const edge = spawn(join(process.env["ProgramFiles(x86)"], "Microsoft/Edge/Application/msedge.exe"),
  ["--headless=new", "--remote-debugging-port=9334", `--user-data-dir=${join(work, "profile")}`,
   "--no-first-run", "about:blank"], { stdio: "ignore" });
const frames = [];  // [파일, 보여 줄 초]

try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    await sleep(300);
    try { target = (await (await fetch("http://127.0.0.1:9334/json")).json()).find(t => t.type === "page"); } catch {}
  }
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  let id = 0; const waiting = new Map();
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) waiting.get(m.id)(m); };
  const send = (method, params = {}) => new Promise(r => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const js = async code => (await send("Runtime.evaluate", { expression: code, returnByValue: true })).result.result.value;
  const until = async code => { for (let i = 0; i < 300; i++) { if (await js(code)) return; await sleep(200); } throw new Error("timeout: " + code); };
  const caption = text => js(`(() => { let c = document.getElementById("caption"); if (!c) { c = document.createElement("div"); c.id = "caption";
      c.style.cssText = "position:fixed;left:50%;bottom:16px;transform:translateX(-50%);background:#000d;color:#fff;font-size:22px;padding:10px 22px;border-radius:8px;z-index:9;white-space:nowrap";
      document.body.append(c); } c.textContent = ${JSON.stringify(text)}; })()`);
  const shot = async seconds => {
    await sleep(120);
    const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 90 });
    const file = join(work, `f${String(frames.length).padStart(4, "0")}.jpg`);
    writeFileSync(file, Buffer.from(r.result.data, "base64"));
    frames.push([file, seconds]);
  };

  for (const d of ["Page", "Runtime", "DOM"]) await send(`${d}.enable`);
  await send("Emulation.setDeviceMetricsOverride", { width: 1200, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url: URL_ });
  await until(`document.querySelectorAll("#examples button").length === 6`);

  await caption("① 예시 사진 2번 선택");
  await shot(2);
  await js(`document.querySelectorAll("#examples button")[1].click()`);
  await until(`note.textContent !== ""`);
  await shot(3.5);

  const start = await js(`+conf.value`);
  const move = async (from, to, steps) => {
    for (let i = 1; i <= steps; i++) {
      await js(`conf.value=${from + (to - from) * i / steps}; conf.dispatchEvent(new Event("input"))`);
      await shot(0.12);
    }
  };
  await caption("② 슬라이더를 '많이 찾기' 쪽으로");
  await move(start, 0, 20); await shot(2);
  await caption("② 슬라이더를 '확실한 것만' 쪽으로 (다시 추론하지 않음)");
  await move(0, 1000, 36); await shot(2);
  await move(1000, start, 14); await shot(1);

  await caption("③ 사진 올리기");
  await shot(1.5);
  const doc = await send("DOM.getDocument");
  const input = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "#file" });
  await js(`summary.textContent = "업로드 중…"`);
  await send("DOM.setFileInputFiles", { files: [UPLOAD], nodeId: input.result.nodeId });
  await until(`summary.textContent.includes("발견")`);
  await shot(4);
  ws.close();
} finally {
  edge.kill();
}

const list = join(work, "list.txt");
writeFileSync(list, frames.map(([f, s]) => `file '${f.replaceAll("\\", "/")}'\nduration ${s}`).join("\n")
  + `\nfile '${frames.at(-1)[0].replaceAll("\\", "/")}'\n`);
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list, "-vf", "fps=30",
  "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", join(OUT, "web_demo.mp4")]);
console.log(`web_demo.mp4: 화면 ${frames.length}장, ${frames.reduce((a, f) => a + f[1], 0).toFixed(1)}초`);
await sleep(1500);
try { rmSync(work, { recursive: true, force: true }); } catch {}
