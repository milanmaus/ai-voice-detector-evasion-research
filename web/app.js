"use strict";

const $ = selector => document.querySelector(selector);
const params = JSON.parse($("#params").textContent);
const descriptions = {
  A: "Simulate a room, compress to MP3, then attenuate quiet frequencies with a spectral gate.",
  B: "Add synthetic reverb and pass the result through a lossy codec. Lower bitrates sound harsher.",
  C: "Mix in room tone and pink noise, then drop short frames to simulate a patchy connection."
};
const form = $("#settings");
const currentMode = () => form.elements.mode.value;
const seed = $("#seed");
const statusLine = $("#status");
const settings = {};
let file, request, demoRequest, lastSeed;
let decoder;

function message(text, error = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("error", error);
}

function clock(seconds) {
  const ms = Math.floor(seconds * 100);
  return Math.floor(ms / 6000) + ":" + String(Math.floor(ms / 100) % 60).padStart(2, "0")
    + "." + String(ms % 100).padStart(2, "0");
}

function makeTrack(id) {
  const root = $("#" + id);
  const player = root.querySelector("audio");
  const button = root.querySelector("button");
  const time = root.querySelector(".time");
  const seek = root.querySelector("input");
  const canvas = root.querySelector("canvas");
  const context = canvas.getContext("2d");
  let peaks, url, raf;

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const scale = window.devicePixelRatio || 1;
    canvas.width = width * scale;
    canvas.height = height * scale;
    if (!peaks) return;
    context.scale(scale, scale);
    context.fillStyle = getComputedStyle(root).getPropertyValue("--color");
    const bars = Math.floor(width / 3);
    for (let i = 0; i < bars; i++) {
      const start = Math.floor(i * peaks.length / bars);
      const end = Math.ceil((i + 1) * peaks.length / bars);
      const peak = Math.max(...peaks.subarray(start, end));
      const h = Math.min(height, Math.max(2, peak * height * 1.16));
      context.fillRect(i * 3, (height - h) / 2, 2, h);
    }
  }

  function progress() {
    if (!Number.isFinite(player.duration)) return;
    const fraction = player.currentTime / player.duration || 0;
    seek.value = fraction * 1000;
    seek.setAttribute("aria-valuetext", clock(player.currentTime));
    time.textContent = clock(player.currentTime) + " / " + clock(player.duration);
    root.querySelector(".timeline").style.setProperty("--cursor", (fraction * 100) + "%");
  }

  function tick() {
    progress();
    if (!player.paused) raf = requestAnimationFrame(tick);
  }

  function clear() {
    player.pause();
    cancelAnimationFrame(raf);
    player.removeAttribute("src");
    player.load();
    if (url) URL.revokeObjectURL(url);
    url = peaks = null;
    time.textContent = "";
    button.disabled = seek.disabled = true;
    root.classList.remove("ready");
    draw();
  }

  async function load(blob) {
    clear();
    const source = URL.createObjectURL(blob);
    url = source;
    player.src = source;
    try {
      decoder ||= new OfflineAudioContext(1, 1, 24000);
      const buffer = await decoder.decodeAudioData(await blob.arrayBuffer());
      if (source !== url) return;
      const samples = buffer.getChannelData(0);
      peaks = new Float32Array(1800);
      for (let i = 0; i < samples.length; i++) {
        const j = Math.floor(i * peaks.length / samples.length);
        peaks[j] = Math.max(peaks[j], Math.abs(samples[i]));
      }
      draw();
    } catch {
      // The server can process some formats that the browser cannot preview.
      if (source === url) time.textContent = "Waveform unavailable";
    }
  }

  button.addEventListener("click", async () => {
    if (!player.paused) return player.pause();
    for (const other of document.querySelectorAll("audio")) {
      if (other !== player && !other.paused) {
        other.pause();
        player.currentTime = other.currentTime;
      }
    }
    try { await player.play(); }
    catch { message("Playback unavailable. Try a WAV file.", true); }
  });
  player.addEventListener("loadedmetadata", () => {
    button.disabled = seek.disabled = false;
    root.classList.add("ready");
    progress();
  });
  player.addEventListener("play", () => {
    button.classList.add("playing");
    button.setAttribute("aria-label", "Pause " + id);
    tick();
  });
  player.addEventListener("pause", () => {
    button.classList.remove("playing");
    button.setAttribute("aria-label", "Play " + id);
    cancelAnimationFrame(raf);
    progress();
  });
  seek.addEventListener("input", () => {
    player.currentTime = (seek.value / 1000) * player.duration;
    progress();
  });
  new ResizeObserver(draw).observe(canvas);
  return { load, clear, get url() { return url; } };
}

const original = makeTrack("original");
const processed = makeTrack("processed");
const download = $("#downloadLink");

function resetResult() {
  request?.abort();
  request = null;
  processed.clear();
  download.hidden = $("#reuse").hidden = true;
  download.removeAttribute("href");
  $("#empty").hidden = false;
  $("#run").disabled = !file;
  $("#run span").textContent = "Run augmentation";
  message("Ready to process");
  lastSeed = null;
  updateCommand();
}

function outputName(mode, used) {
  return file.name.replace(/\.[^.]+$/, "") + "_mode" + mode + (used ? "_seed" + used : "") + ".wav";
}

function shellPath(name) {
  if (name.startsWith("-")) name = "./" + name;
  return /^[\w./-]+$/.test(name) ? name : "'" + name.replaceAll("'", "'\\''") + "'";
}

function updateCommand() {
  if (!file) return;
  const mode = currentMode();
  const used = seed.value || lastSeed;
  const args = ["python", "augment_speech.py", "--input", shellPath(file.name),
    "--output", shellPath(outputName(mode, used)), "--mode", mode];
  if (used && /^\d+$/.test(used)) args.push("--seed", used);
  for (const p of params[mode]) {
    const value = settings[mode][p.key];
    if (value !== undefined && value !== p.default) args.push(p.flag, value);
  }
  $("#command").textContent = args.join(" ");
  $("#copyCommand span").textContent = "Copy";
}

function renderControls() {
  const mode = currentMode();
  settings[mode] ||= {};
  $("#description").textContent = descriptions[mode];
  $("#sliders").replaceChildren();
  for (const p of params[mode]) {
    const row = document.createElement("div");
    row.className = "param";
    row.innerHTML = '<div class="row"><label></label><output></output></div><input type="range">';
    const [label, output, slider] = row.querySelectorAll("label,output,input");
    label.htmlFor = slider.id = p.key;
    label.textContent = p.label;
    const initial = settings[mode][p.key] ?? p.default;
    slider.min = p.choices ? 0 : p.minimum;
    slider.max = p.choices ? p.choices.length - 1 : p.maximum;
    slider.step = p.choices ? 1 : p.step;
    slider.value = p.choices ? p.choices.indexOf(initial) : initial;
    function refresh() {
      const value = p.choices ? p.choices[slider.value] : Number(slider.value);
      settings[mode][p.key] = value;
      const precision = String(p.step).split(".")[1]?.length || 0;
      output.textContent = value.toFixed(precision) + p.unit;
      slider.setAttribute("aria-valuetext", output.textContent);
      const percent = 100 * (slider.value - slider.min) / (slider.max - slider.min);
      slider.style.setProperty("--progress", percent + "%");
    }
    refresh();
    slider.addEventListener("input", () => { refresh(); resetResult(); });
    $("#sliders").append(row);
  }
  resetResult();
}

function setSource(nextFile, demo = false) {
  demoRequest?.abort();
  file = nextFile;
  $("#filename").textContent = file.name;
  $("#metadata").textContent = (demo ? "Synthetic vowels" : "Local file") + " · " +
    (file.size / 1024).toFixed(0) + " KB";
  $("#demo").hidden = demo;
  $("#saveDemo").hidden = !demo;
  original.load(file);
  resetResult();
}

async function loadDemo() {
  demoRequest?.abort();
  demoRequest = new AbortController();
  try {
    const response = await fetch("/demo.wav", { signal: demoRequest.signal });
    if (!response.ok) throw new Error();
    const blob = await response.blob();
    setSource(new File([blob], "demo.wav", {type: "audio/wav"}), true);
  } catch (error) {
    if (error.name !== "AbortError") {
      if (!file) $("#filename").textContent = "Open a file";
      message("Demo unavailable. Open a file to begin.", true);
    }
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!file || request) return;
  resetResult();
  const mode = currentMode();
  const query = new URLSearchParams({ mode, ...settings[mode] });
  if (seed.value) query.set("seed", seed.value);
  const active = new AbortController();
  request = active;
  $("#run").disabled = true;
  $("#run span").textContent = "Processing…";
  message("Processing mode " + mode + "…");
  try {
    const response = await fetch("/augment?" + query, {
      method: "POST", body: file, signal: active.signal,
      headers: { "X-Filename": encodeURIComponent(file.name) }
    });
    if (!response.ok) throw new Error(await response.text());
    const blob = await response.blob();
    if (request !== active) return;
    lastSeed = response.headers.get("X-Seed-Used");
    processed.load(blob);
    download.href = processed.url;
    download.download = outputName(mode, lastSeed);
    download.hidden = $("#reuse").hidden = false;
    $("#empty").hidden = true;
    message("Mode " + mode + " · Seed " + lastSeed);
    updateCommand();
  } catch (error) {
    if (error.name !== "AbortError") message(error.message, true);
  } finally {
    if (request === active) {
      request = null;
      $("#run").disabled = false;
      $("#run span").textContent = "Run augmentation";
    }
  }
});

$("#browse").onclick = () => $("#file").click();
$("#file").onchange = event => {
  if (event.target.files.length) setSource(event.target.files[0]);
  event.target.value = "";
};
$("#deck").ondragover = event => { event.preventDefault(); $("#deck").classList.add("over"); };
$("#deck").ondragleave = () => $("#deck").classList.remove("over");
$("#deck").ondrop = event => {
  event.preventDefault();
  $("#deck").classList.remove("over");
  if (event.dataTransfer.files.length) setSource(event.dataTransfer.files[0]);
};
for (const radio of form.elements.mode) radio.onchange = renderControls;
$("#defaults").onclick = () => {
  settings[currentMode()] = {};
  seed.value = "";
  renderControls();
};
seed.oninput = resetResult;
$("#reuse").onclick = () => { seed.value = lastSeed; updateCommand(); seed.focus(); };
$("#demo").onclick = loadDemo;
$("#copyCommand").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("#command").textContent);
    $("#copyCommand span").textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren($("#command"));
    $("#copyCommand span").textContent = "Selected";
  }
};
renderControls();
loadDemo();
