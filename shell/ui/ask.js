// Ask on Windows and Linux: one question, evidence first, the answer streamed underneath. The process does no
// multi-turn chat; every question is a fresh retrieval through `digup ask-service`.
"use strict";

const tauri = window.__TAURI__;
const invoke = (command, args) => tauri.core.invoke(command, args);
const $ = (id) => document.getElementById(id);
const $question = $("question"), $send = $("send"), $stop = $("stop"), $status = $("status");
const $answer = $("answer"), $sources = $("sources"), $model = $("model"), $conversation = $("conversation");

const state = {
  id: null,
  answer: "",
  sources: [],
  running: false,
  model: { state: "checking" },
};

function bytes(count) {
  if (!Number.isFinite(count)) return "";
  const units = ["B", "KB", "MB", "GB"];
  let unit = 0;
  while (count >= 1024 && unit < units.length - 1) { count /= 1024; unit += 1; }
  return `${count.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function setStatus(text) {
  $status.textContent = text || "";
}

function setRunning(running) {
  state.running = running;
  $stop.hidden = !running;
  $send.disabled = running || state.model.state !== "ready";
  $question.disabled = state.model.state !== "ready";
}

function showModel(model) {
  state.model = model;
  const ready = model.state === "ready";
  $model.hidden = ready;
  $conversation.hidden = !ready;
  setRunning(state.running && ready);
  const status = $("model-status"), progress = $("progress"), download = $("download");
  progress.hidden = true;
  download.hidden = false;
  download.disabled = false;
  if (model.state === "checking" || model.state === "waiting") {
    status.textContent = "Checking the answer model…";
    download.hidden = true;
  } else if (model.state === "downloading") {
    download.hidden = true;
    if (Number.isFinite(model.bytes) && Number.isFinite(model.total) && model.total > 0) {
      progress.hidden = false;
      progress.max = model.total;
      progress.value = model.bytes;
      status.textContent = `Downloading… ${bytes(model.bytes)} of ${bytes(model.total)}`;
    } else {
      status.textContent = "Downloading…";
    }
  } else if (model.state === "failed") {
    status.textContent = `Download failed: ${model.message || model.problem || "try again"}`;
    download.textContent = "Try again";
  } else if (!ready) {
    status.textContent = "";
  }
}

function citation(number) {
  return state.sources.find((source) => source.number === number);
}

// The small answer model sometimes starts with a citation or repeats the same one. Clean only that noise: citations
// before the answer move to the end, and a passage is shown as cited at most once. Answer text itself is never dropped.
function normalizeCitations(text, count) {
  const trimmed = text.trim(), lower = trimmed.toLowerCase();
  if (trimmed.startsWith("资料中没有相关信息") || lower.startsWith("the files don't say")
      || lower.startsWith("the passages don't contain")) {
    return trimmed.replace(/\[(\d{1,2})\]/g, "").trim();
  }
  const pattern = /\[(\d{1,2})\]/g;
  let out = "", at = 0, match;
  let started = false;
  const seen = new Set(), leading = [];
  while ((match = pattern.exec(text))) {
    const before = text.slice(at, match.index);
    out += before;
    if (/\S/.test(before)) started = true;
    const number = Number(match[1]);
    if (number < 1 || number > count) {
      out += match[0];
    } else if (!started) {
      leading.push(number);
    } else if (!seen.has(number)) {
      seen.add(number);
      out += match[0];
    }
    at = pattern.lastIndex;
  }
  const rest = text.slice(at);
  out += rest;
  out = out.trim();
  for (const number of leading) {
    if (seen.has(number)) continue;
    out += (out ? " " : "") + `[${number}]`;
    seen.add(number);
  }
  return out.trim();
}

function openSource(source) {
  if (!source) return;
  const pdf = source.kind === "pdf" || source.kind === "doc";
  const timed = source.kind === "audio" || source.kind === "video";
  invoke("open_path", {
    path: source.path,
    page: pdf && source.loc ? Math.max(1, Math.round(source.loc)) : null,
    seconds: timed && source.loc ? source.loc : null,
  }).catch((error) => setStatus(String(error)));
}

function renderAnswer() {
  $answer.replaceChildren();
  const text = normalizeCitations(state.answer, state.sources.length);
  const pattern = /\[(\d{1,2})\]/g;
  let at = 0, match;
  while ((match = pattern.exec(text))) {
    if (match.index > at) $answer.append(document.createTextNode(text.slice(at, match.index)));
    const number = Number(match[1]);
    const source = citation(number);
    if (source) {
      const button = document.createElement("button");
      button.className = "citation";
      button.textContent = `[${number}]`;
      button.title = source.path;
      button.onclick = () => openSource(source);
      $answer.append(button);
    } else {
      $answer.append(document.createTextNode(match[0]));
    }
    at = match.index + match[0].length;
  }
  if (at < text.length) $answer.append(document.createTextNode(text.slice(at)));
}

function renderSources() {
  $sources.replaceChildren();
  if (!state.sources.length) return;
  const title = document.createElement("h2");
  title.textContent = "Sources";
  title.style.fontSize = "14px";
  $sources.append(title);
  for (const source of state.sources) {
    const card = document.createElement("div");
    card.className = "source";
    const button = document.createElement("button");
    button.textContent = `[${source.number}] ${source.title || source.path.split(/[\\/]/).pop()}`;
    button.onclick = () => openSource(source);
    const path = document.createElement("div");
    path.className = "path";
    path.textContent = source.path;
    const excerpt = document.createElement("div");
    excerpt.className = "text";
    excerpt.textContent = source.text || "";
    card.append(button, path, excerpt);
    $sources.append(card);
  }
}

async function refreshModel() {
  try {
    showModel(await invoke("answer_model_info"));
  } catch (error) {
    showModel({ state: "failed", message: String(error) });
  }
}

async function ask() {
  const question = $question.value.trim();
  if (!question || state.running) return;
  state.answer = "";
  state.sources = [];
  state.id = null;
  renderAnswer();
  renderSources();
  setStatus("Starting…");
  setRunning(true);
  try {
    state.id = await invoke("ask_question", { question, code: null });
  } catch (error) {
    setRunning(false);
    setStatus(String(error));
  }
}

$send.onclick = ask;
$question.addEventListener("keydown", (event) => {
  if (event.key === "Enter") ask();
});
$stop.onclick = () => invoke("cancel_ask").catch((error) => setStatus(String(error)));
$("download").onclick = async () => {
  $("download").disabled = true;
  $("model-status").textContent = "Starting the download…";
  try {
    await invoke("start_answer_download");
  } catch (error) {
    showModel({ state: "failed", message: String(error) });
  }
};

tauri.event.listen("answer-model", ({ payload }) => showModel(payload));

tauri.event.listen("ask", ({ payload }) => {
  if (payload.event === "exit") {
    if (state.running) {
      setRunning(false);
      setStatus("The answer helper stopped.");
    }
    return;
  }
  if (state.id == null || payload.id !== state.id) return;
  if (payload.event === "retrieving") {
    setStatus("Searching your files…");
    return;
  }
  if (payload.event === "sources") {
    state.sources = payload.sources || [];
    renderSources();
    setStatus(state.sources.length ? "Writing the answer…" : "No matching evidence found.");
    return;
  }
  if (typeof payload.text === "string") {
    state.answer += payload.text;
    renderAnswer();
    return;
  }
  if (payload.ok === false) {
    setRunning(false);
    setStatus(payload.error || "The answer failed.");
    return;
  }
  if (payload.done === true) {
    setRunning(false);
    if (!state.answer.trim()) {
      setStatus(payload.cancelled ? "Stopped." : "No answer could be grounded in the indexed files.");
    } else {
      const seconds = typeof payload.seconds === "number" ? ` in ${payload.seconds.toFixed(1)} s` : "";
      setStatus(`Answered from ${state.sources.length} source${state.sources.length === 1 ? "" : "s"}${seconds}.`);
    }
  }
});

refreshModel();
$question.focus();
