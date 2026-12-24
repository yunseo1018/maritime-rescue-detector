// 웹페이지 조작을 자동으로 녹화한다 (1440x860):
//   예시 선택 → 수영자 확대 → 사람 맞음 → 다음 → 아님 → 전체 보기 → 슬라이더 → 업로드
// 서버를 먼저 띄운다.  node scripts/record_web_demo.mjs http://127.0.0.1:8123/
// 헤드리스 Edge 화면을 한 장씩 찍어 portfolio_assets/web_demo.mp4 로 만든다 (ffmpeg 필요). GPU 는 쓰지 않는다.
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
  ["--headless=new", "--disable-gpu", "--remote-debugging-port=9334", `--user-data-dir=${join(work, "profile")}`,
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
  // 페이지의 ms(분석 시간)는 새 분석이 시작되면 0 이 되고, 끝나면 값이 생긴다
  const analyzed = title => `typeof ms !== "undefined" && ms > 0 && $("where").textContent.startsWith(${JSON.stringify(title)}) && /분석 [0-9.]+초/.test($("where").textContent)`;

  const shot = async seconds => {
    const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 90 });
    const file = join(work, `f${String(frames.length).padStart(4, "0")}.jpg`);
    writeFileSync(file, Buffer.from(r.result.data, "base64"));
    frames.push([file, seconds]);
  };
  const play = async seconds => {   // 화면이 움직이는 동안 실제 시간대로 찍는다
    const start = Date.now(); let last = start;
    do {
      await shot(0);
      const now = Date.now(); frames.at(-1)[1] = (now - last) / 1000; last = now;
    } while (Date.now() - start < seconds * 1000);
  };
  const caption = text => js(`(() => { let c = document.getElementById("caption"); if (!c) { c = document.createElement("div"); c.id = "caption";
      c.style.cssText = "position:fixed;left:64%;top:26px;transform:translateX(-50%);background:#000d;color:#fff;font-size:19px;padding:8px 20px;border-radius:10px;z-index:9;white-space:nowrap;pointer-events:none";
      document.body.append(c); } c.textContent = ${JSON.stringify(text)}; })()`);
  const pointer = (x, y) => js(`(() => { let p = document.getElementById("pointer"); if (!p) { p = document.createElement("div"); p.id = "pointer";
      p.style.cssText = "position:fixed;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:#ffd23fcc;border:2px solid #000;z-index:10;pointer-events:none";
      document.body.append(p); } p.style.left = "${x}px"; p.style.top = "${y}px"; })()`);
  let at = { x: 720, y: 430 };
  const click = async selector => {   // 눈에 보이는 가짜 커서를 옮긴 뒤 실제 마우스 이벤트로 누른다
    const to = JSON.parse(await js(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); e.scrollIntoView({block: "nearest"});
      const b = e.getBoundingClientRect(); return JSON.stringify({x: b.x + b.width / 2, y: b.y + b.height / 2}); })()`));
    for (let i = 1; i <= 8; i++) { await pointer(at.x + (to.x - at.x) * i / 8, at.y + (to.y - at.y) * i / 8); await shot(0.05); }
    at = to; await shot(0.3);
    for (const type of ["mousePressed", "mouseReleased"])
      await send("Input.dispatchMouseEvent", { type, ...to, button: "left", clickCount: 1 });
  };

  for (const d of ["Page", "Runtime", "DOM"]) await send(`${d}.enable`);
  await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 860, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url: URL_ });
  await sleep(800);
  await until(analyzed("예시 2"));   // 페이지가 열리면서 예시 2 를 스스로 분석한다
  await js(`document.fonts.ready.then(() => 1)`);

  await caption("① 예시 사진 선택");
  await shot(1.5);
  await click("#examples button:nth-child(1)");          // 다른 예시를 골랐다가
  await until(analyzed("예시 1")); await shot(1.8);
  await click("#examples button:nth-child(2)");          // 예시 2 로 돌아온다
  await until(analyzed("예시 2")); await shot(2);
  await caption("② 수영자를 눌러 확대");
  await click("#list li:nth-child(1) .crop"); await play(0.7); await shot(1.8);
  await caption("③ 사람 맞음");
  await click('.ask button[value="yes"]'); await shot(1.5);
  await caption("④ 다음 사람");
  await click("#next"); await play(0.7); await shot(1.5);
  await caption("⑤ 아님");
  await click('.ask button[value="no"]'); await shot(1.8);
  await caption("⑥ 사진 전체 보기");
  await click("#fit"); await play(0.7); await shot(1.5);

  const start = await js(`+$("conf").value`);
  const move = async (from, to, steps) => {
    for (let i = 1; i <= steps; i++) {
      const value = from + (to - from) * i / steps;
      await js(`$("conf").value = ${value}; $("conf").dispatchEvent(new Event("input"))`);
      const b = JSON.parse(await js(`JSON.stringify($("conf").getBoundingClientRect().toJSON())`));
      at = { x: b.x + 9 + (b.width - 18) * value / 1000, y: b.y + b.height / 2 };
      await pointer(at.x, at.y); await shot(0.1);
    }
  };
  await caption("⑦ 기준 낮추기: 많이 찾기 (다시 추론하지 않음)");
  await move(start, 0, 18); await shot(1.8);
  await caption("⑦ 기준 높이기: 확실한 것만");
  await move(0, 1000, 30); await shot(1.8);
  await click("#reset"); await shot(1.2);

  await caption("⑧ 사진 올리기");
  await click(".file span"); await shot(0.8);
  const doc = await send("DOM.getDocument");
  const input = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "#file" });
  await send("DOM.setFileInputFiles", { files: [UPLOAD], nodeId: input.result.nodeId });
  await until(analyzed("올린 사진"));
  await shot(3.5);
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
