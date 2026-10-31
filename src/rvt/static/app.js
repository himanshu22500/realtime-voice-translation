// Browser client for the /v1/stream protocol (see docs/protocol.md).
'use strict';

const $ = (id) => document.getElementById(id);
const el = {
  src: $('source-lang'), tgt: $('target-lang'), swap: $('swap'),
  start: $('start'), endTurn: $('end-turn'), handover: $('handover'),
  halfDuplex: $('half-duplex'), glossary: $('glossary'), applyGlossary: $('apply-glossary'),
  meter: document.querySelector('.meter'), meterFill: $('meter-fill'),
  dot: $('status-dot'), statusText: $('status-text'), errors: $('errors'),
  summaryPanel: $('summary-panel'), summaryText: $('summary-text'),
  summarySource: $('summary-source'), summarySpinner: $('summary-spinner'),
  log: $('log'), logEmpty: $('log-empty'),
};

const TAIL_S = 0.15;       // keep the mic muted this long after playback ends (room echo)
const FRAME_BYTES = 640;   // 20 ms of 16 kHz PCM16

let ws = null;
let ctx = null;            // one AudioContext for capture and playback
let micStream = null, micSource = null, worklet = null;
let connected = false;     // socket open and `start` sent
let level = 0;             // smoothed mic RMS for the meter
let phase = 'listening';   // 'listening' | 'speech' (between vad start/end)
let pendingTurns = 0;      // turns ended but not yet complete (audio_end / turn_dropped)

// Playback state
let outRate = 22050;       // from audio_start
let audioTurn = null;      // turn whose audio is streaming now
let firstChunkSeen = false;
let nextStartTime = 0;     // AudioContext time at which the next chunk should start
let carry = null;          // odd trailing byte from a previous binary message
const sources = new Set(); // scheduled AudioBufferSourceNodes, so Stop can cancel them

const turns = new Map();   // turn -> { li, speechEndAt, ... }

// ---------- languages ----------

async function loadLanguages() {
  let langs;
  try {
    const r = await fetch('/v1/languages');
    langs = await r.json();
  } catch (e) {
    showError(`Could not load languages: ${e.message}`);
    langs = [{ code: 'en', name: 'English' }, { code: 'es', name: 'Spanish' }];
  }
  for (const sel of [el.src, el.tgt]) {
    sel.innerHTML = '';
    for (const { code, name } of langs) sel.add(new Option(`${name} (${code})`, code));
  }
  el.src.value = 'en';
  el.tgt.value = langs.some((l) => l.code === 'es') ? 'es' : (langs[1] || langs[0]).code;
}

function sendConfig() {
  if (connected) send({ type: 'config', source_lang: el.src.value, target_lang: el.tgt.value });
}
el.src.addEventListener('change', sendConfig);
el.tgt.addEventListener('change', sendConfig);
el.swap.addEventListener('click', () => {
  [el.src.value, el.tgt.value] = [el.tgt.value, el.src.value];
  sendConfig();
});

// ---------- glossary ----------

function parseGlossary() {
  const terms = {};
  for (const line of el.glossary.value.split('\n')) {
    const i = line.indexOf('=');
    if (i < 0) continue;
    const term = line.slice(0, i).trim(), tr = line.slice(i + 1).trim();
    if (term && tr) terms[term] = tr;
  }
  return terms;
}
el.applyGlossary.addEventListener('click', () => send({ type: 'glossary', terms: parseGlossary() }));

// ---------- connection ----------

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

el.start.addEventListener('click', () => (ws ? stop() : start()));
el.endTurn.addEventListener('click', () => send({ type: 'end_turn' }));
el.handover.addEventListener('click', () => {
  el.summaryPanel.hidden = false;
  el.summarySpinner.hidden = false;
  el.summaryText.textContent = '';
  el.summarySource.textContent = '';
  el.handover.disabled = true;
  send({ type: 'handover' });
});

function start() {
  clearErrors();
  // Create the AudioContext inside the click so autoplay policies allow playback.
  ctx = new AudioContext();
  setStatus('connecting');
  el.start.textContent = 'Stop';
  el.start.classList.add('danger');

  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/v1/stream`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = async () => {
    send({ type: 'start', source_lang: el.src.value, target_lang: el.tgt.value, glossary: parseGlossary() });
    connected = true;
    try {
      await startMic();
    } catch (e) {
      if (!ctx) return; // the user pressed Stop while the permission prompt was open
      showError(`Microphone unavailable: ${e.message}`);
      stop();
      return;
    }
    for (const b of [el.endTurn, el.handover, el.applyGlossary]) b.disabled = false;
  };
  ws.onmessage = (ev) => (typeof ev.data === 'string' ? onEvent(JSON.parse(ev.data)) : onAudio(ev.data));
  ws.onerror = () => showError('WebSocket error');
  ws.onclose = (ev) => {
    if (ev.code !== 1000 && ev.code !== 1005) showError(`Connection closed (${ev.code}${ev.reason ? `: ${ev.reason}` : ''})`);
    cleanup();
  };
}

function stop() {
  if (ws) ws.close(1000);
  cleanup();
}

function cleanup() {
  connected = false;
  if (ws) { ws.onclose = ws.onmessage = ws.onopen = ws.onerror = null; ws = null; }
  if (worklet) { worklet.port.onmessage = null; worklet.disconnect(); worklet = null; }
  if (micSource) { micSource.disconnect(); micSource = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
  stopPlayback();
  if (ctx) { ctx.close(); ctx = null; }
  phase = 'listening';
  pendingTurns = 0;
  level = 0;
  el.start.textContent = 'Start';
  el.start.classList.remove('danger');
  for (const b of [el.endTurn, el.handover, el.applyGlossary]) b.disabled = true;
  el.summarySpinner.hidden = true;
  setStatus('disconnected');
}

// ---------- capture ----------

async function startMic() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  if (!ctx) throw new Error('stopped');
  await ctx.audioWorklet.addModule('/static/pcm-capture-worklet.js');
  micSource = ctx.createMediaStreamSource(micStream);
  worklet = new AudioWorkletNode(ctx, 'pcm-capture', { numberOfInputs: 1, numberOfOutputs: 0 });
  worklet.port.onmessage = ({ data }) => {
    level = Math.max(data.rms, level * 0.85);
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    // Half-duplex: while our translation is (or was just) playing, send silence
    // instead of the mic so the server never hears its own output. We keep
    // sending frames so the server's VAD still sees time pass.
    ws.send(isPlaying() && el.halfDuplex.checked ? new ArrayBuffer(FRAME_BYTES) : data.pcm);
  };
  micSource.connect(worklet);
}

// ---------- playback ----------

function isPlaying() {
  return !!ctx && ctx.currentTime < nextStartTime + TAIL_S;
}

function onAudio(buf) {
  if (!ctx) return;
  if (!firstChunkSeen && audioTurn !== null) {
    firstChunkSeen = true;
    const t = turns.get(audioTurn);
    if (t && t.speechEndAt) { t.clientMs = Math.round(performance.now() - t.speechEndAt); renderMetrics(audioTurn); }
  }
  // Glue an odd byte left over from the previous message onto this one.
  let bytes = new Uint8Array(buf);
  if (carry) { const b = new Uint8Array(bytes.length + 1); b[0] = carry[0]; b.set(bytes, 1); bytes = b; carry = null; }
  if (bytes.length % 2) { carry = bytes.slice(-1); bytes = bytes.subarray(0, bytes.length - 1); }
  const n = bytes.length / 2;
  if (!n) return;

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const abuf = ctx.createBuffer(1, n, outRate); // the context resamples outRate -> its own rate
  const ch = abuf.getChannelData(0);
  for (let i = 0; i < n; i++) ch[i] = view.getInt16(i * 2, true) / 32768;

  // Gap-free scheduling: each chunk starts exactly where the previous ended.
  // If we have fallen behind (network jitter), restart slightly in the future
  // rather than scheduling in the past, which would cut the chunk's start.
  const src = ctx.createBufferSource();
  src.buffer = abuf;
  src.connect(ctx.destination);
  const when = Math.max(nextStartTime, ctx.currentTime + 0.03);
  src.start(when);
  nextStartTime = when + abuf.duration;
  sources.add(src);
  src.onended = () => sources.delete(src);
}

function stopPlayback() {
  for (const s of sources) { try { s.stop(); } catch { /* already stopped */ } }
  sources.clear();
  nextStartTime = 0;
  carry = null;
  audioTurn = null;
}

// ---------- server events ----------

function onEvent(m) {
  switch (m.type) {
    case 'ready':
      if (m.source_lang) el.src.value = m.source_lang;
      if (m.target_lang) el.tgt.value = m.target_lang;
      break;
    case 'config':
      el.src.value = m.source_lang;
      el.tgt.value = m.target_lang;
      break;
    case 'vad':
      if (m.event === 'speech_start') { phase = 'speech'; turn(m.turn); }
      if (m.event === 'speech_end') { phase = 'listening'; pendingTurns++; turn(m.turn).speechEndAt = performance.now(); }
      break;
    case 'transcript':
      setText(turn(m.turn), 'src', m.text, m.language);
      break;
    case 'translation': {
      const t = turn(m.turn);
      setText(t, 'tgt', m.text, m.target_lang);
      const g = m.glossary || {};
      const parts = [];
      if (g.applied && g.applied.length) parts.push(`glossary applied: ${g.applied.join(', ')}`);
      if (g.missed && g.missed.length) parts.push(`missed: ${g.missed.join(', ')}`);
      part(t, 'gloss').textContent = parts.join(' · ');
      break;
    }
    case 'audio_start':
      outRate = m.sample_rate || 22050;
      audioTurn = m.turn;
      firstChunkSeen = false;
      carry = null;
      break;
    case 'audio_end':
      completeTurn();
      break;
    case 'turn_dropped':
      part(turn(m.turn), 'note').textContent = `Turn dropped: ${m.reason || 'no reason given'}`;
      turn(m.turn).li.classList.add('dropped');
      completeTurn();
      break;
    case 'turn_metrics':
      turn(m.turn).timings = m.timings_ms || {};
      renderMetrics(m.turn);
      break;
    case 'glossary':
      flash(`Glossary set (${Object.keys(m.terms || {}).length} terms, ${m.source_lang}→${m.target_lang})`);
      break;
    case 'summary':
      el.summarySpinner.hidden = true;
      el.summaryText.textContent = m.text;
      el.summarySource.textContent = m.source || '';
      el.handover.disabled = !connected;
      break;
    case 'error':
      showError(m.message);
      el.summarySpinner.hidden = true;
      el.handover.disabled = !connected;
      break;
  }
}

function completeTurn() {
  pendingTurns = Math.max(0, pendingTurns - 1);
}

// ---------- conversation log ----------

function turn(id) {
  let t = turns.get(id);
  if (t) return t;
  const li = document.createElement('li');
  li.className = 'turn';
  li.innerHTML = `<div class="turn-head">Turn ${Number(id)}</div>
    <p class="src"></p><p class="tgt"></p>
    <p class="gloss"></p><p class="note"></p><p class="metrics"></p>`;
  el.log.prepend(li);
  el.logEmpty.hidden = true;
  t = { li };
  turns.set(id, t);
  return t;
}

const part = (t, cls) => t.li.querySelector(`.${cls}`);

function setText(t, cls, text, lang) {
  const p = part(t, cls);
  p.textContent = text;
  if (lang) { p.lang = lang; p.dataset.lang = lang; }
}

function renderMetrics(id) {
  const t = turns.get(id);
  if (!t) return;
  const ms = t.timings || {};
  const bits = [];
  const fmt = (k, label) => { if (ms[k] != null) bits.push(`${label} ${Math.round(ms[k])}`); };
  fmt('stt', 'stt'); fmt('mt', 'mt'); fmt('tts_first', 'tts');
  const p = part(t, 'metrics');
  p.innerHTML = '';
  if (ms.eos_to_first_audio != null) {
    const b = document.createElement('strong');
    b.textContent = `first audio ${Math.round(ms.eos_to_first_audio)} ms`;
    p.append(b);
  }
  const rest = [...bits];
  if (t.clientMs != null) rest.push(`client: ${t.clientMs} ms`);
  if (rest.length) p.append(`${p.childNodes.length ? ' · ' : ''}${rest.join(' · ')}`);
}

// ---------- status, meter, errors ----------

function setStatus(s) {
  if (el.dot.dataset.state === s) return;
  el.dot.dataset.state = s;
  el.statusText.textContent = s;
}

function tick() {
  if (ws) {
    if (!connected) setStatus('connecting');
    else if (isPlaying()) setStatus('speaking');
    else if (phase === 'speech') setStatus('speech detected');
    else if (pendingTurns > 0) setStatus('translating');
    else setStatus('listening');
  }
  level *= 0.92;
  // RMS of speech is ~0.02–0.3; a sqrt curve makes quiet input visible.
  const pct = Math.min(100, Math.round(Math.sqrt(level) * 180));
  el.meterFill.style.width = `${pct}%`;
  el.meter.setAttribute('aria-valuenow', String(pct));
  requestAnimationFrame(tick);
}

function showError(msg) {
  const div = document.createElement('div');
  div.className = 'error';
  div.textContent = msg;
  const close = document.createElement('button');
  close.type = 'button';
  close.textContent = '×';
  close.setAttribute('aria-label', 'Dismiss error');
  close.onclick = () => div.remove();
  div.append(close);
  el.errors.append(div);
}

function clearErrors() { el.errors.innerHTML = ''; }

function flash(msg) {
  const div = document.createElement('div');
  div.className = 'info';
  div.textContent = msg;
  el.errors.append(div);
  setTimeout(() => div.remove(), 3000);
}

loadLanguages();
requestAnimationFrame(tick);
