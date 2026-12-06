/* SoundPulse AI — iPhone 12 PWA with On-Device MusicAudioNetV2 (ONNX Runtime Web) */

const SAMPLE_RATE = 16000;
const N_FFT = 1024;
const HOP_LENGTH = 512;
const N_MELS = 128;
const CHUNK_SEC = 10.0;
const CHUNK_SAMPLES = 160000;
const TARGET_FRAMES = 313;

const VIBE_COLORS = [
  "#e5566f", // 0: Драйв / Энергия
  "#f59e0b", // 1: Вечеринка / Танцы
  "#10b981", // 2: Чилл / Отдых
  "#c084fc", // 3: Лирика / Грусть
  "#38bdf8"  // 4: Фокус / Концентрация
];

const GENRE_NAMES = {
  blues: "Blues",
  classical: "Classical",
  country: "Country",
  disco: "Disco",
  electronic: "Electronic",
  folk: "Folk",
  hiphop: "Hip-Hop",
  jazz: "Jazz",
  lofi_ambient: "Lo-Fi",
  metal: "Metal",
  pop: "Pop",
  reggae: "Reggae",
  rock: "Rock"
};

let ortSession = null;
let modelLabels = {
  genres: ["blues", "classical", "country", "electronic", "folk", "hiphop", "jazz", "lofi_ambient", "metal", "pop", "reggae", "rock"],
  vibes: ["Драйв / Энергия", "Вечеринка / Танцы", "Чилл / Отдых", "Лирика / Грусть", "Фокус / Концентрация"]
};

let tracks = [];
let activeFilter = "all";
let currentTrackId = null;
let inspectedTrackId = null;
let currentObjectUrl = null;
let isUserSeeking = false;

// Precomputed DSP tables for MelSpectrogram
const hannWindow = new Float32Array(N_FFT);
const bitReverse = new Int32Array(N_FFT);
const cosTable = new Float32Array(N_FFT / 2);
const sinTable = new Float32Array(N_FFT / 2);
let melBands = [];

function initDspTables() {
  for (let i = 0; i < N_FFT; i++) {
    hannWindow[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / N_FFT));
  }
  const bits = Math.log2(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let rev = 0, x = i;
    for (let b = 0; b < bits; b++) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    bitReverse[i] = rev;
  }
  for (let i = 0; i < N_FFT / 2; i++) {
    const angle = (-2.0 * Math.PI * i) / N_FFT;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }

  // HTK Mel filterbank (matches torchaudio.transforms.MelSpectrogram)
  const nFreqs = N_FFT / 2 + 1;
  const fMax = SAMPLE_RATE / 2.0;
  const hzToMel = (hz) => 2595.0 * Math.log10(1.0 + hz / 700.0);
  const melToHz = (mel) => 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);

  const melMin = hzToMel(0);
  const melMax = hzToMel(fMax);
  const fPts = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    fPts[i] = melToHz(melMin + ((melMax - melMin) * i) / (N_MELS + 1));
  }

  const allFreqs = new Float64Array(nFreqs);
  for (let b = 0; b < nFreqs; b++) {
    allFreqs[b] = (fMax * b) / (nFreqs - 1);
  }

  melBands = new Array(N_MELS);
  for (let m = 0; m < N_MELS; m++) {
    const fL = fPts[m], fC = fPts[m + 1], fR = fPts[m + 2];
    const lSpan = fC - fL, rSpan = fR - fC;
    let first = -1, last = -1;
    const dense = new Float32Array(nFreqs);
    for (let b = 0; b < nFreqs; b++) {
      const f = allFreqs[b];
      const down = lSpan > 0 ? (f - fL) / lSpan : 0;
      const up = rSpan > 0 ? (fR - f) / rSpan : 0;
      const w = Math.max(0, Math.min(down, up));
      if (w > 0) {
        if (first === -1) first = b;
        last = b;
        dense[b] = w;
      }
    }
    if (first === -1) {
      melBands[m] = { start: 0, weights: new Float32Array(0) };
    } else {
      melBands[m] = { start: first, weights: dense.slice(first, last + 1) };
    }
  }
}

function computeMelSpectrogram(pcm16k) {
  const pad = N_FFT / 2;
  const len = pcm16k.length;
  const paddedLen = len + 2 * pad;
  const padded = new Float32Array(paddedLen);
  padded.set(pcm16k, pad);

  if (len > 1) {
    for (let i = 0; i < pad; i++) {
      padded[i] = pcm16k[Math.min(pad - i, len - 1)];
      padded[pad + len + i] = pcm16k[Math.max(len - 2 - i, 0)];
    }
  }

  const numFrames = Math.min(TARGET_FRAMES, Math.floor((paddedLen - N_FFT) / HOP_LENGTH) + 1);
  const nBins = N_FFT / 2 + 1;
  const real = new Float32Array(N_FFT);
  const imag = new Float32Array(N_FFT);
  const power = new Float32Array(nBins);
  const out = new Float32Array(N_MELS * TARGET_FRAMES);
  out.fill(-100.0);

  for (let t = 0; t < numFrames; t++) {
    const offset = t * HOP_LENGTH;
    for (let i = 0; i < N_FFT; i++) {
      const rev = bitReverse[i];
      real[rev] = padded[offset + i] * hannWindow[i];
      imag[rev] = 0;
    }

    // Radix-2 FFT
    for (let size = 2; size <= N_FFT; size <<= 1) {
      const half = size >> 1;
      const step = N_FFT / size;
      for (let i = 0; i < N_FFT; i += size) {
        let k = 0;
        for (let j = i; j < i + half; j++) {
          const p = j + half;
          const c = cosTable[k], s = sinTable[k];
          const tr = real[p] * c - imag[p] * s;
          const ti = real[p] * s + imag[p] * c;
          real[p] = real[j] - tr;
          imag[p] = imag[j] - ti;
          real[j] += tr;
          imag[j] += ti;
          k += step;
        }
      }
    }

    for (let b = 0; b < nBins; b++) {
      power[b] = real[b] * real[b] + imag[b] * imag[b];
    }

    for (let m = 0; m < N_MELS; m++) {
      const band = melBands[m];
      const w = band.weights;
      const st = band.start;
      let energy = 0.0;
      for (let k = 0; k < w.length; k++) {
        energy += power[st + k] * w[k];
      }
      out[m * TARGET_FRAMES + t] = 10.0 * Math.log10(Math.max(energy, 1e-10));
    }
  }

  let sum = 0.0;
  for (let i = 0; i < out.length; i++) sum += out[i];
  const mean = sum / out.length;

  let sq = 0.0;
  for (let i = 0; i < out.length; i++) {
    const d = out[i] - mean;
    sq += d * d;
  }
  const std = Math.sqrt(sq / Math.max(1, out.length - 1)) + 1e-6;
  for (let i = 0; i < out.length; i++) {
    out[i] = (out[i] - mean) / std;
  }
  return out;
}

function estimateBpmAndEnergy(pcm16k) {
  const numFrames = Math.max(1, Math.floor((pcm16k.length - N_FFT) / HOP_LENGTH) + 1);
  const rms = new Float32Array(numFrames);
  const onset = new Float32Array(numFrames);
  let totalSq = 0;

  for (let t = 0; t < numFrames; t++) {
    const st = t * HOP_LENGTH;
    let sq = 0;
    for (let i = st; i < st + N_FFT && i < pcm16k.length; i++) {
      sq += pcm16k[i] * pcm16k[i];
    }
    rms[t] = Math.sqrt(sq / N_FFT);
    totalSq += sq;
    if (t > 0) onset[t] = Math.max(0, rms[t] - rms[t - 1]);
  }

  const overallRms = Math.sqrt(totalSq / Math.max(1, pcm16k.length));
  const rmsDb = 20 * Math.log10(Math.max(overallRms, 1e-5));
  const loudScore = Math.max(0, Math.min(1, (rmsDb + 32) / 24));

  // Autocorrelation for BPM
  let meanOnset = 0;
  for (let i = 0; i < numFrames; i++) meanOnset += onset[i];
  meanOnset /= numFrames;

  const centered = new Float32Array(numFrames);
  let e0 = 0;
  for (let i = 0; i < numFrames; i++) {
    centered[i] = onset[i] - meanOnset;
    e0 += centered[i] * centered[i];
  }

  const fps = SAMPLE_RATE / HOP_LENGTH;
  let bestLag = 16, bestScore = -1;
  if (e0 > 1e-8) {
    for (let lag = 10; lag <= 32 && lag < numFrames - 4; lag++) {
      let dot = 0;
      for (let i = 0; i < numFrames - lag; i++) dot += centered[i] * centered[i + lag];
      const acf = dot / e0;
      const candBpm = (60 * fps) / lag;
      const prior = Math.exp(-0.5 * Math.pow(Math.log2(candBpm / 112), 2) / (0.65 * 0.65));
      if (acf * prior > bestScore) {
        bestScore = acf * prior;
        bestLag = lag;
      }
    }
  }

  const bpm = Math.max(60, Math.min(185, Math.round((60 * fps) / bestLag)));
  const tempoFactor = Math.max(0, Math.min(1, (bpm - 66) / 68));
  const energy = Math.max(0.05, Math.min(0.99, loudScore * 0.65 + tempoFactor * 0.35));
  return { bpm, energy };
}

function softmax(arr) {
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
  let sum = 0;
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    out[i] = Math.exp(arr[i] - max);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum || 1;
  return out;
}

// ==================== IndexedDB Offline Storage ====================
const DB_NAME = "SoundPulsePWA_DB";
const DB_VERSION = 1;

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (e) => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains("tracks")) {
        db.createObjectStore("tracks", { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbGetAllTracks() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("tracks", "readonly");
    const req = tx.objectStore("tracks").getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

async function dbGetTrack(id) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("tracks", "readonly");
    const req = tx.objectStore("tracks").get(id);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

async function dbSaveTrack(track) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("tracks", "readwrite");
    tx.objectStore("tracks").put(track);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function dbDeleteTrack(id) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("tracks", "readwrite");
    tx.objectStore("tracks").delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function dbClearAll() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("tracks", "readwrite");
    tx.objectStore("tracks").clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

// ==================== Audio Decoding & ONNX Inference ====================
async function decodeAudioBlobTo16kChunks(blob) {
  const arrayBuf = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const tempCtx = new AudioCtx();
  let audioBuffer;
  try {
    audioBuffer = await tempCtx.decodeAudioData(arrayBuf);
  } finally {
    if (tempCtx.close) await tempCtx.close();
  }

  const durationSec = audioBuffer.duration;
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;

  let starts = [0];
  if (durationSec >= CHUNK_SEC * 2.2) {
    const maxSt = Math.max(0, durationSec - CHUNK_SEC);
    starts = [
      Math.max(0, Math.min(durationSec * 0.25 - CHUNK_SEC * 0.5, maxSt)),
      Math.max(0, Math.min(durationSec * 0.50 - CHUNK_SEC * 0.5, maxSt)),
      Math.max(0, Math.min(durationSec * 0.75 - CHUNK_SEC * 0.5, maxSt))
    ];
  } else if (durationSec > CHUNK_SEC) {
    starts = [(durationSec - CHUNK_SEC) * 0.5];
  }

  const chunks = [];
  for (const st of starts) {
    const offline = new OfflineCtx(1, CHUNK_SAMPLES, SAMPLE_RATE);
    const src = offline.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(offline.destination);
    src.start(0, st, Math.min(CHUNK_SEC, durationSec - st));
    const rendered = await offline.startRendering();
    const pcm = new Float32Array(CHUNK_SAMPLES);
    const chData = rendered.getChannelData(0);
    pcm.set(chData.subarray(0, Math.min(CHUNK_SAMPLES, chData.length)));
    chunks.push(pcm);
  }

  return { chunks, durationSec };
}

async function analyzeTrackBlob(blob) {
  const { chunks, durationSec } = await decodeAudioBlobTo16kChunks(blob);
  const dsp = estimateBpmAndEnergy(chunks[Math.floor(chunks.length / 2)]);

  const numGenres = modelLabels.genres.length;
  const numVibes = modelLabels.vibes.length;
  const sumGenre = new Float64Array(numGenres);
  const sumVibe = new Float64Array(numVibes);

  for (const pcm of chunks) {
    const mel = computeMelSpectrogram(pcm);
    const tensor = new ort.Tensor("float32", mel, [1, 1, N_MELS, TARGET_FRAMES]);
    const out = await ortSession.run({ mel_spectrogram: tensor });
    const gData = out.genre_logits.data;
    const vData = out.vibe_logits.data;
    for (let i = 0; i < numGenres; i++) sumGenre[i] += gData[i] || 0;
    for (let i = 0; i < numVibes; i++) sumVibe[i] += vData[i] || 0;
  }

  const gProbs = softmax(Array.from(sumGenre, (v) => v / chunks.length));
  const vProbs = softmax(Array.from(sumVibe, (v) => v / chunks.length));

  const genreScores = modelLabels.genres.map((key, idx) => ({
    key,
    name: GENRE_NAMES[key] || key,
    prob: gProbs[idx] || 0
  })).sort((a, b) => b.prob - a.prob);

  const vibeScores = modelLabels.vibes.map((name, idx) => ({
    index: idx,
    name,
    prob: vProbs[idx] || 0,
    color: VIBE_COLORS[idx % VIBE_COLORS.length]
  }));

  let bestVibe = vibeScores[0];
  for (const v of vibeScores) {
    if (v.prob > bestVibe.prob) bestVibe = v;
  }

  return {
    durationSec,
    genre: genreScores[0].key,
    genreDisplay: genreScores[0].name,
    genreConfidence: genreScores[0].prob,
    vibe: bestVibe.name,
    vibeShort: bestVibe.name.split("/")[0].trim(),
    vibeIndex: bestVibe.index,
    vibeConfidence: bestVibe.prob,
    vibeColor: bestVibe.color,
    topGenres: genreScores.slice(0, 5),
    vibeScores,
    bpm: dsp.bpm,
    energy: dsp.energy
  };
}

// ==================== UI & Player State ====================
// IMPORTANT: audioEl plays natively without createMediaElementSource routing.
// Routing HTML5 audio through Web Audio AudioContext causes iOS WebKit to immediately
// mute the audio whenever the screen locks or app goes to background.
// Leaving audioEl unhijacked allows continuous, non-muted background & lock screen playback!
const audioEl = document.getElementById("audioEl");
let vizRafId = null;

// Background / Lock Screen auto-advance state
let isTransitioning = false;
let transitionTimer = null;
let userPaused = false;
let lastObservedTime = 0;
let lastManualSeekAt = 0;
let lastAdvanceAt = 0;
let lastPosSyncAt = 0;
let errorRecoveredTrackId = null;
let playGeneration = 0;
let playbackStartedWallMs = 0;
let playbackStartAudioPos = 0;

function isLoopWrapDetected(cur, dur) {
  if (!Number.isFinite(dur) || dur <= 2.0) return false;
  if ((Date.now() - lastManualSeekAt) < 1500) return false;
  if (cur >= Math.min(5.0, dur * 0.4)) return false;
  const observedPassedHalf = lastObservedTime > Math.min(dur * 0.5, dur - 1.5) && (lastObservedTime - cur) > 1.5;
  const elapsedSec = playbackStartedWallMs > 0
    ? ((Date.now() - playbackStartedWallMs) / 1000) * (audioEl.playbackRate || 1)
    : 0;
  const wallClockPassedEof = (playbackStartAudioPos + elapsedSec) >= (dur - 1.5);
  return observedPassedHalf || wallClockPassedEof;
}

function setAudioSessionPlayback() {
  try {
    if ("audioSession" in navigator && navigator.audioSession) {
      navigator.audioSession.type = "playback";
    }
  } catch (_) {}
}

function ensureTypedAudioBlob(blob, title = "") {
  if (!blob) return blob;
  if (blob.type && blob.type.startsWith("audio/")) return blob;
  const lower = (title || "").toLowerCase();
  let mime = "audio/mpeg";
  if (lower.endsWith(".m4a") || lower.endsWith(".mp4")) mime = "audio/mp4";
  else if (lower.endsWith(".wav")) mime = "audio/wav";
  else if (lower.endsWith(".ogg") || lower.endsWith(".opus")) mime = "audio/ogg";
  else if (lower.endsWith(".flac")) mime = "audio/flac";
  else if (lower.endsWith(".aac")) mime = "audio/aac";
  return blob.slice(0, blob.size, mime);
}

function updateActiveTrackRowHighlight() {
  document.querySelectorAll("#trackList .track-row").forEach((row) => {
    row.classList.toggle("playing", row.dataset.id === currentTrackId);
  });
}

function formatTime(sec) {
  if (!sec || !isFinite(sec) || sec < 0) return "00:00";
  const s = Math.floor(sec);
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function parseFileName(fileName) {
  const base = fileName.replace(/\.[^/.]+$/, "");
  const parts = base.split(/\s+[-–—]\s+/);
  if (parts.length >= 2) {
    return { artist: parts[0].trim(), title: parts.slice(1).join(" - ").trim() };
  }
  return { artist: "Неизвестный исполнитель", title: base.trim() || "Трек" };
}

// ==================== Native Zero-Dep ID3v2 & M4A Tag / Cover Parser ====================
function detectImageMime(bytes, fallback = "image/jpeg") {
  if (!bytes || bytes.length < 4) return fallback;
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return "image/jpeg";
  if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return "image/png";
  if (bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) return "image/gif";
  if (bytes.length >= 12 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
      bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50) return "image/webp";
  return fallback;
}

function bytesToBase64(bytes) {
  let binary = "";
  const chunk = 8192;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function encodeCoverDataUrl(bytes, mimeHint) {
  if (!bytes || bytes.length < 32) return Promise.resolve(null);
  const mime = detectImageMime(bytes, mimeHint || "image/jpeg");
  const rawUrl = `data:${mime};base64,${bytesToBase64(bytes)}`;

  if (bytes.length <= 95 * 1024 || typeof Image === "undefined" || typeof document === "undefined") {
    return Promise.resolve(rawUrl);
  }

  return new Promise((resolve) => {
    try {
      const img = new Image();
      const timer = setTimeout(() => resolve(rawUrl), 2500);
      img.onload = () => {
        clearTimeout(timer);
        try {
          const maxDim = 512;
          const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
          const w = Math.max(1, Math.round(img.width * scale));
          const h = Math.max(1, Math.round(img.height * scale));
          const canvas = document.createElement("canvas");
          canvas.width = w;
          canvas.height = h;
          const ctx = canvas.getContext("2d");
          if (!ctx) return resolve(rawUrl);
          ctx.drawImage(img, 0, 0, w, h);
          const out = canvas.toDataURL("image/jpeg", 0.84);
          resolve(out && out.length < rawUrl.length ? out : rawUrl);
        } catch (_) {
          resolve(rawUrl);
        }
      };
      img.onerror = () => {
        clearTimeout(timer);
        resolve(rawUrl);
      };
      img.src = rawUrl;
    } catch (_) {
      resolve(rawUrl);
    }
  });
}

function undoUnsync(bytes) {
  const out = [];
  for (let i = 0; i < bytes.length; i++) {
    out.push(bytes[i]);
    if (bytes[i] === 0xff && i + 1 < bytes.length && bytes[i + 1] === 0x00) {
      i++;
    }
  }
  return new Uint8Array(out);
}

function decodeId3Text(bytes, encoding) {
  if (!bytes || !bytes.length) return "";
  try {
    let text = "";
    if (encoding === 0) {
      let hasHigh = false;
      for (let i = 0; i < bytes.length; i++) {
        if (bytes[i] >= 0xc0) { hasHigh = true; break; }
      }
      if (hasHigh) {
        try {
          text = new TextDecoder("windows-1251").decode(bytes);
        } catch (_) {
          text = new TextDecoder("iso-8859-1").decode(bytes);
        }
      } else {
        text = new TextDecoder("iso-8859-1").decode(bytes);
      }
    } else if (encoding === 1) {
      if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
        text = new TextDecoder("utf-16le").decode(bytes.subarray(2));
      } else if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
        text = new TextDecoder("utf-16be").decode(bytes.subarray(2));
      } else {
        text = new TextDecoder("utf-16le").decode(bytes);
      }
    } else if (encoding === 2) {
      text = new TextDecoder("utf-16be").decode(bytes);
    } else {
      text = new TextDecoder("utf-8").decode(bytes);
    }
    return text.replace(/\0+$/g, "").replace(/\0/g, " ").trim();
  } catch (_) {
    return "";
  }
}

function readAscii(bytes, offset, len) {
  let s = "";
  for (let i = 0; i < len && offset + i < bytes.length; i++) {
    s += String.fromCharCode(bytes[offset + i]);
  }
  return s;
}

function parseId3v2Bytes(u8) {
  if (!u8 || u8.length < 10 || u8[0] !== 0x49 || u8[1] !== 0x44 || u8[2] !== 0x33) return null;
  const verMajor = u8[3];
  if (verMajor < 2 || verMajor > 4) return null;
  const flags = u8[5];
  const tagSize = ((u8[6] & 0x7f) << 21) | ((u8[7] & 0x7f) << 14) | ((u8[8] & 0x7f) << 7) | (u8[9] & 0x7f);
  const tagEnd = Math.min(u8.length, 10 + tagSize);

  let body = u8.subarray(10, tagEnd);
  if ((flags & 0x80) && verMajor < 4) {
    body = undoUnsync(body);
  }

  let pos = 0;
  if ((flags & 0x40) && body.length >= 4) {
    if (verMajor === 3) {
      const extSize = ((body[0] << 24) >>> 0) | (body[1] << 16) | (body[2] << 8) | body[3];
      pos += 4 + extSize;
    } else if (verMajor === 4) {
      const extSize = ((body[0] & 0x7f) << 21) | ((body[1] & 0x7f) << 14) | ((body[2] & 0x7f) << 7) | (body[3] & 0x7f);
      pos += extSize;
    }
  }

  let title = "";
  let artist = "";
  let coverBytes = null;
  let coverMime = "image/jpeg";

  while (pos < body.length) {
    if (body[pos] === 0x00) break;
    let frameId = "";
    let frameSize = 0;
    let frameFlags = 0;

    if (verMajor === 2) {
      if (pos + 6 > body.length) break;
      frameId = readAscii(body, pos, 3);
      frameSize = (body[pos + 3] << 16) | (body[pos + 4] << 8) | body[pos + 5];
      pos += 6;
    } else {
      if (pos + 10 > body.length) break;
      frameId = readAscii(body, pos, 4);
      if (verMajor === 4 && (body[pos + 4] & 0x80) === 0 && (body[pos + 5] & 0x80) === 0 &&
          (body[pos + 6] & 0x80) === 0 && (body[pos + 7] & 0x80) === 0) {
        frameSize = ((body[pos + 4] & 0x7f) << 21) | ((body[pos + 5] & 0x7f) << 14) |
                    ((body[pos + 6] & 0x7f) << 7) | (body[pos + 7] & 0x7f);
      } else {
        frameSize = ((body[pos + 4] << 24) >>> 0) | (body[pos + 5] << 16) | (body[pos + 6] << 8) | body[pos + 7];
      }
      frameFlags = (body[pos + 8] << 8) | body[pos + 9];
      pos += 10;
    }

    if (frameSize <= 0 || pos + frameSize > body.length) break;
    let payload = body.subarray(pos, pos + frameSize);
    pos += frameSize;

    if (verMajor === 4) {
      if (frameFlags & 0x0002) payload = undoUnsync(payload);
      if ((frameFlags & 0x0001) && payload.length > 4) payload = payload.subarray(4);
    }

    if ((frameId === "TIT2" || frameId === "TT2") && payload.length > 1 && !title) {
      title = decodeId3Text(payload.subarray(1), payload[0]);
    } else if ((frameId === "TPE1" || frameId === "TP1") && payload.length > 1 && !artist) {
      artist = decodeId3Text(payload.subarray(1), payload[0]);
    } else if (frameId === "APIC" && payload.length > 16 && !coverBytes) {
      const enc = payload[0];
      let i = 1;
      while (i < payload.length && payload[i] !== 0) i++;
      const mimeStr = readAscii(payload, 1, i - 1).toLowerCase();
      i += 2; // skip NUL + picture type byte
      if (enc === 1 || enc === 2) {
        while (i + 1 < payload.length && !(payload[i] === 0 && payload[i + 1] === 0)) i += 2;
        i += 2;
      } else {
        while (i < payload.length && payload[i] !== 0) i++;
        i += 1;
      }
      if (i < payload.length) {
        coverBytes = payload.subarray(i);
        coverMime = mimeStr.includes("/") ? mimeStr : "image/jpeg";
      }
    } else if (frameId === "PIC" && payload.length > 16 && !coverBytes) {
      const enc = payload[0];
      const fmt = readAscii(payload, 1, 3).toUpperCase();
      let i = 5; // enc(1) + fmt(3) + picType(1)
      if (enc === 1 || enc === 2) {
        while (i + 1 < payload.length && !(payload[i] === 0 && payload[i + 1] === 0)) i += 2;
        i += 2;
      } else {
        while (i < payload.length && payload[i] !== 0) i++;
        i += 1;
      }
      if (i < payload.length) {
        coverBytes = payload.subarray(i);
        coverMime = fmt === "PNG" ? "image/png" : "image/jpeg";
      }
    }
  }

  return { title, artist, coverBytes, coverMime };
}

function findMp4Box(u8, start, end, targetType) {
  let pos = start;
  while (pos + 8 <= end) {
    let size = ((u8[pos] << 24) >>> 0) | (u8[pos + 1] << 16) | (u8[pos + 2] << 8) | u8[pos + 3];
    const type = readAscii(u8, pos + 4, 4);
    let hdr = 8;
    if (size === 1 && pos + 16 <= end) {
      const hi = ((u8[pos + 8] << 24) >>> 0) | (u8[pos + 9] << 16) | (u8[pos + 10] << 8) | u8[pos + 11];
      const lo = ((u8[pos + 12] << 24) >>> 0) | (u8[pos + 13] << 16) | (u8[pos + 14] << 8) | u8[pos + 15];
      size = hi * 4294967296 + lo;
      hdr = 16;
    } else if (size === 0) {
      size = end - pos;
    }
    if (size < hdr || pos + size > end) break;
    if (type === targetType) {
      return { start: pos + hdr, end: pos + size };
    }
    pos += size;
  }
  return null;
}

async function parseMp4Metadata(blob) {
  let offset = 0;
  const total = blob.size || 0;
  let moovBuf = null;
  let guard = 0;

  while (offset + 8 <= total && guard++ < 64) {
    const hdrBuf = await blob.slice(offset, Math.min(total, offset + 16)).arrayBuffer();
    const h = new Uint8Array(hdrBuf);
    if (h.length < 8) break;
    let size = ((h[0] << 24) >>> 0) | (h[1] << 16) | (h[2] << 8) | h[3];
    const type = readAscii(h, 4, 4);
    if (size === 1 && h.length >= 16) {
      const hi = ((h[8] << 24) >>> 0) | (h[9] << 16) | (h[10] << 8) | h[11];
      const lo = ((h[12] << 24) >>> 0) | (h[13] << 16) | (h[14] << 8) | h[15];
      size = hi * 4294967296 + lo;
    } else if (size === 0) {
      size = total - offset;
    }
    if (size < 8) break;
    if (type === "moov" && size <= 8 * 1024 * 1024) {
      moovBuf = new Uint8Array(await blob.slice(offset, Math.min(total, offset + size)).arrayBuffer());
      break;
    }
    offset += size;
  }

  if (!moovBuf) return null;
  const moov = findMp4Box(moovBuf, 0, moovBuf.length, "moov");
  if (!moov) return null;
  const udta = findMp4Box(moovBuf, moov.start, moov.end, "udta");
  if (!udta) return null;
  const meta = findMp4Box(moovBuf, udta.start, udta.end, "meta");
  if (!meta || meta.start + 4 >= meta.end) return null;
  const ilst = findMp4Box(moovBuf, meta.start + 4, meta.end, "ilst");
  if (!ilst) return null;

  let title = "";
  let artist = "";
  let coverBytes = null;
  let pos = ilst.start;

  while (pos + 8 <= ilst.end) {
    const size = ((moovBuf[pos] << 24) >>> 0) | (moovBuf[pos + 1] << 16) | (moovBuf[pos + 2] << 8) | moovBuf[pos + 3];
    if (size < 8 || pos + size > ilst.end) break;
    const isNam = moovBuf[pos + 4] === 0xa9 && moovBuf[pos + 5] === 0x6e && moovBuf[pos + 6] === 0x61 && moovBuf[pos + 7] === 0x6d;
    const isArt = moovBuf[pos + 4] === 0xa9 && moovBuf[pos + 5] === 0x41 && moovBuf[pos + 6] === 0x52 && moovBuf[pos + 7] === 0x54;
    const isCovr = readAscii(moovBuf, pos + 4, 4) === "covr";

    if (isNam || isArt || isCovr) {
      const dataBox = findMp4Box(moovBuf, pos + 8, pos + size, "data");
      if (dataBox && dataBox.start + 8 < dataBox.end) {
        const val = moovBuf.subarray(dataBox.start + 8, dataBox.end);
        if (isNam && !title) title = new TextDecoder("utf-8").decode(val).trim();
        else if (isArt && !artist) artist = new TextDecoder("utf-8").decode(val).trim();
        else if (isCovr && !coverBytes) coverBytes = val;
      }
    }
    pos += size;
  }

  return { title, artist, coverBytes, coverMime: detectImageMime(coverBytes) };
}

async function extractAudioMetadata(blob) {
  if (!blob || typeof blob.slice !== "function" || !blob.size) {
    return { title: "", artist: "", coverDataUrl: null };
  }
  try {
    const headLen = Math.min(blob.size, 256 * 1024);
    const headArr = new Uint8Array(await blob.slice(0, headLen).arrayBuffer());
    let parsed = null;

    if (headArr.length >= 10 && headArr[0] === 0x49 && headArr[1] === 0x44 && headArr[2] === 0x33) {
      const tagSize = ((headArr[6] & 0x7f) << 21) | ((headArr[7] & 0x7f) << 14) | ((headArr[8] & 0x7f) << 7) | (headArr[9] & 0x7f);
      let fullHead = headArr;
      const needed = Math.min(blob.size, 10 + tagSize, 6 * 1024 * 1024);
      if (needed > headArr.length) {
        fullHead = new Uint8Array(await blob.slice(0, needed).arrayBuffer());
      }
      parsed = parseId3v2Bytes(fullHead);
    } else if (headArr.length >= 8 && readAscii(headArr, 4, 4) === "ftyp") {
      parsed = await parseMp4Metadata(blob);
    }

    if (!parsed) return { title: "", artist: "", coverDataUrl: null };
    const coverDataUrl = parsed.coverBytes
      ? await encodeCoverDataUrl(parsed.coverBytes, parsed.coverMime)
      : null;
    return {
      title: parsed.title || "",
      artist: parsed.artist || "",
      coverDataUrl
    };
  } catch (err) {
    console.warn("Metadata extraction skipped:", err);
    return { title: "", artist: "", coverDataUrl: null };
  }
}

async function backfillMissingCovers() {
  let updatedAny = false;
  for (let i = 0; i < tracks.length; i++) {
    const t = tracks[i];
    if (!t || t.metadataParsed || !t.blob) continue;
    try {
      const meta = await extractAudioMetadata(t.blob);
      t.metadataParsed = true;
      if (meta.coverDataUrl && !t.coverDataUrl) {
        t.coverDataUrl = meta.coverDataUrl;
        updatedAny = true;
      }
      if (meta.title && (!t.title || t.title.includes("_"))) {
        t.title = meta.title;
        updatedAny = true;
      }
      if (meta.artist && (!t.artist || t.artist === "Неизвестный исполнитель")) {
        t.artist = meta.artist;
        updatedAny = true;
      }
      await dbSaveTrack(t);
    } catch (_) {
      t.metadataParsed = true;
    }
  }
  if (updatedAny) {
    renderTrackList();
    const cur = tracks.find((x) => x.id === currentTrackId);
    if (cur) {
      updateMiniPlayer(cur);
      setupMediaSession(cur);
      if (document.getElementById("playerSheet").classList.contains("open")) {
        populateSheet(cur);
      }
    }
  }
}

function renderFilterChips() {
  const row = document.getElementById("filterChipsRow");
  const favCount = tracks.filter((t) => Boolean(t.isFavorite)).length;
  const chips = [
    { key: "all", label: "Все", count: tracks.length, color: null, isFavChip: false }
  ];

  if (favCount > 0 || activeFilter === "favorites") {
    chips.push({
      key: "favorites",
      label: "Любимые",
      count: favCount,
      color: null,
      isFavChip: true
    });
  }

  modelLabels.vibes.forEach((vName, idx) => {
    const shortName = vName.split("/")[0].trim();
    const count = tracks.filter((t) => t.vibeIndex === idx).length;
    chips.push({
      key: `vibe:${idx}`,
      label: shortName,
      count,
      color: VIBE_COLORS[idx % VIBE_COLORS.length],
      isFavChip: false
    });
  });

  modelLabels.genres.forEach((gKey) => {
    const count = tracks.filter((t) => t.genre === gKey).length;
    if (count > 0 || activeFilter === `genre:${gKey}`) {
      chips.push({
        key: `genre:${gKey}`,
        label: GENRE_NAMES[gKey] || gKey,
        count,
        color: null,
        isFavChip: false
      });
    }
  });

  row.innerHTML = chips.map((c) => `
    <button class="filter-chip ${activeFilter === c.key ? "active" : ""}" data-filter="${c.key}" type="button">
      ${c.isFavChip ? `<span class="chip-heart" aria-hidden="true">♥</span>` : ""}
      ${c.color ? `<span class="chip-dot" style="background:${c.color}"></span>` : ""}
      <span>${c.label}</span>
      <span class="chip-count">${c.count}</span>
    </button>
  `).join("");

  row.querySelectorAll(".filter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFilter = btn.dataset.filter;
      renderFilterChips();
      renderTrackList();
    });
  });
}

function getFilteredTracks() {
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  return tracks.filter((t) => {
    if (activeFilter === "favorites") {
      if (!t.isFavorite) return false;
    } else if (activeFilter.startsWith("vibe:")) {
      const vIdx = parseInt(activeFilter.split(":")[1], 10);
      if (t.vibeIndex !== vIdx) return false;
    } else if (activeFilter.startsWith("genre:")) {
      const gKey = activeFilter.split(":")[1];
      if (t.genre !== gKey) return false;
    }
    if (!q) return true;
    return (
      t.title.toLowerCase().includes(q) ||
      t.artist.toLowerCase().includes(q) ||
      (t.genreDisplay || "").toLowerCase().includes(q) ||
      (t.vibe || "").toLowerCase().includes(q)
    );
  });
}

function syncSheetFavButton(track) {
  const btn = document.getElementById("btnSheetFav");
  if (!btn) return;
  const fav = Boolean(track && track.isFavorite);
  btn.classList.toggle("is-fav", fav);
  btn.setAttribute("aria-pressed", fav ? "true" : "false");
  btn.setAttribute("aria-label", fav ? "Убрать из избранного" : "В избранное");
}

async function toggleFavorite(trackId) {
  const track = tracks.find((t) => t.id === trackId);
  if (!track) return;
  track.isFavorite = !track.isFavorite;
  try {
    await dbSaveTrack(track);
  } catch (err) {
    console.warn("Failed to persist favorite:", err);
  }
  if ((inspectedTrackId || currentTrackId) === track.id) {
    syncSheetFavButton(track);
  }
  renderFilterChips();
  renderTrackList();
}

function formatTrackCount(n) {
  const mod100 = n % 100;
  const mod10 = n % 10;
  if (mod100 >= 11 && mod100 <= 14) return `${n} треков`;
  if (mod10 === 1) return `${n} трек`;
  if (mod10 >= 2 && mod10 <= 4) return `${n} трека`;
  return `${n} треков`;
}

function applyActiveVibeColor(color) {
  if (color && document.documentElement && document.documentElement.style) {
    document.documentElement.style.setProperty("--active-vibe", color);
  }
}

function getCoverGlyph(title) {
  const m = String(title || "").match(/[A-Za-zА-Яа-яЁё0-9]/);
  return m ? m[0].toUpperCase() : "♪";
}

function setSheetTab(tabName) {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.sheetTab === tabName);
  });
  const playerPane = document.getElementById("sheetPanePlayer");
  const aiPane = document.getElementById("sheetPaneAi");
  if (playerPane) playerPane.classList.toggle("active", tabName === "player");
  if (aiPane) aiPane.classList.toggle("active", tabName === "ai");
}

function renderTrackList() {
  const listEl = document.getElementById("trackList");
  const emptyBox = document.getElementById("emptyLibraryBox");
  const heroActions = document.getElementById("libraryHeroActions");
  const countSub = document.getElementById("libraryCountSub");
  const filtered = getFilteredTracks();

  if (countSub) {
    countSub.textContent = activeFilter === "all"
      ? `${formatTrackCount(tracks.length)} · офлайн`
      : `${formatTrackCount(filtered.length)} из ${tracks.length}`;
  }
  if (heroActions) {
    heroActions.style.display = filtered.length > 0 ? "grid" : "none";
  }

  if (filtered.length === 0) {
    listEl.innerHTML = "";
    emptyBox.style.display = "block";
    return;
  }

  emptyBox.style.display = "none";
  listEl.innerHTML = filtered.map((t) => {
    const color = t.vibeColor || "#10b981";
    const pct = t.genreConfidence ? `${Math.round(t.genreConfidence * 100)}%` : "";
    const glyph = getCoverGlyph(t.title);
    const hasCover = Boolean(t.coverDataUrl);
    const isFav = Boolean(t.isFavorite);
    return `
      <div class="track-row ${t.id === currentTrackId ? "playing" : ""}" data-id="${t.id}" style="--row-vibe:${color};">
        <div class="track-cover ${hasCover ? "has-cover" : ""}" aria-hidden="true">
          ${hasCover ? `<img class="track-cover-img" src="${t.coverDataUrl}" alt="" loading="lazy" />` : ""}
          <span class="track-cover-glyph">${escapeHtml(glyph)}</span>
          <span class="eq-mini"><i></i><i></i><i></i></span>
        </div>
        <div class="track-main">
          <div class="track-line1">
            <span class="track-title">${escapeHtml(t.title)}</span>
            <span class="track-dur">${formatTime(t.durationSec)}</span>
          </div>
          <div class="track-line2">
            <span class="vibe-pill" style="background:${color}1f; color:${color};">
              <span class="chip-dot" style="background:${color}; width:5px; height:5px;"></span>
              ${escapeHtml(t.vibeShort || "Анализ…")}
            </span>
            <span class="genre-tag">${escapeHtml(t.genreDisplay || "—")} ${pct}</span>
            <span class="track-artist-inline">· ${escapeHtml(t.artist)}</span>
          </div>
        </div>
        <div class="row-actions">
          <button class="btn-row-fav ${isFav ? "is-fav" : ""}" data-fav="${t.id}" type="button" aria-label="${isFav ? "Убрать из избранного" : "В избранное"}">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 20.4l-1.35-1.23C5.8 14.78 2.6 11.88 2.6 8.32 2.6 5.42 4.88 3.2 7.75 3.2c1.64 0 3.22.77 4.25 1.98C13.03 3.97 14.61 3.2 16.25 3.2c2.87 0 5.15 2.22 5.15 5.12 0 3.56-3.2 6.46-8.05 10.86L12 20.4z" />
            </svg>
          </button>
          <button class="btn-row-info" data-inspect="${t.id}" type="button" aria-label="AI анализ">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5">
              <circle cx="8" cy="8" r="6" />
              <path d="M8 7v4M8 5h.01" stroke-linecap="round" />
            </svg>
          </button>
        </div>
      </div>
    `;
  }).join("");

  listEl.querySelectorAll(".track-row").forEach((row) => {
    row.addEventListener("click", (e) => {
      const favBtn = e.target.closest("[data-fav]");
      if (favBtn) {
        e.stopPropagation();
        toggleFavorite(favBtn.dataset.fav);
        return;
      }
      const inspectBtn = e.target.closest("[data-inspect]");
      if (inspectBtn) {
        e.stopPropagation();
        openInspectorSheet(inspectBtn.dataset.inspect, "ai");
        return;
      }
      playTrackById(row.dataset.id);
    });
  });
}

function updateStatsView() {
  document.getElementById("statTotalTracks").textContent = String(tracks.length);
  const domTitle = document.getElementById("statDominantVibe");
  const domPct = document.getElementById("statDominantPct");
  const domSub = document.getElementById("statDominantSub");

  if (tracks.length === 0) {
    document.getElementById("statAvgBpm").textContent = "—";
    document.getElementById("statAvgEnergy").textContent = "—";
    document.getElementById("statStorageMb").textContent = "0 МБ";
    document.getElementById("statVibeBars").innerHTML = "";
    if (domTitle) domTitle.textContent = "Добавьте треки";
    if (domPct) domPct.textContent = "—";
    if (domSub) domSub.textContent = "Нейросеть покажет баланс настроений после анализа библиотеки";
    return;
  }

  let sumBpm = 0, sumEnergy = 0, totalBytes = 0;
  tracks.forEach((t) => {
    sumBpm += t.bpm || 100;
    sumEnergy += t.energy || 0.5;
    if (t.blob && t.blob.size) totalBytes += t.blob.size;
  });

  document.getElementById("statAvgBpm").textContent = `${Math.round(sumBpm / tracks.length)} BPM`;
  document.getElementById("statAvgEnergy").textContent = `${Math.round((sumEnergy / tracks.length) * 100)}%`;
  document.getElementById("statStorageMb").textContent = `${(totalBytes / (1024 * 1024)).toFixed(1)} МБ`;

  let bestIdx = 0;
  let bestCnt = -1;
  const counts = modelLabels.vibes.map((vName, idx) => {
    const cnt = tracks.filter((t) => t.vibeIndex === idx).length;
    if (cnt > bestCnt) { bestCnt = cnt; bestIdx = idx; }
    return { vName, idx, cnt, pct: Math.round((cnt / tracks.length) * 100), color: VIBE_COLORS[idx % VIBE_COLORS.length] };
  });

  const leader = counts[bestIdx];
  if (leader && domTitle && domPct && domSub) {
    domTitle.textContent = leader.vName;
    domTitle.style.color = leader.color;
    domPct.textContent = `${leader.pct}%`;
    domPct.style.color = leader.color;
    domSub.textContent = `${formatTrackCount(leader.cnt)} из ${tracks.length} относятся к этому настроению`;
  }

  const barsEl = document.getElementById("statVibeBars");
  barsEl.innerHTML = counts.map((c) => `
      <div class="bar-list-row clickable" data-stat-vibe="${c.idx}">
        <div class="bar-list-head">
          <span>${escapeHtml(c.vName)}</span>
          <span class="num" style="color:var(--muted)">${c.cnt} (${c.pct}%)</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${c.pct}%; background:${c.color};"></div>
        </div>
      </div>
    `).join("");

  barsEl.querySelectorAll("[data-stat-vibe]").forEach((row) => {
    row.addEventListener("click", () => {
      activeFilter = `vibe:${row.dataset.statVibe}`;
      renderFilterChips();
      renderTrackList();
      const libTab = document.querySelector('[data-target="viewLibrary"]');
      if (libTab) libTab.click();
    });
  });
}

async function addAudioBlobs(fileEntries) {
  if (!fileEntries.length) return;
  const banner = document.getElementById("queueBanner");
  const queueText = document.getElementById("queueText");
  const queueFill = document.getElementById("queueBarFill");

  banner.classList.add("visible");
  let done = 0;

  for (const entry of fileEntries) {
    queueText.textContent = `AI-анализ (${done + 1}/${fileEntries.length}): ${entry.title}`;
    queueFill.style.width = `${Math.round((done / fileEntries.length) * 100)}%`;

    try {
      const [res, meta] = await Promise.all([
        analyzeTrackBlob(entry.blob),
        extractAudioMetadata(entry.blob)
      ]);
      const finalTitle = meta.title || entry.title;
      const finalArtist = (entry.artist === "Неизвестный исполнитель" && meta.artist)
        ? meta.artist
        : (meta.artist || entry.artist);
      const trackRecord = {
        id: `tr_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        title: finalTitle,
        artist: finalArtist,
        coverDataUrl: meta.coverDataUrl || null,
        metadataParsed: true,
        isFavorite: false,
        blob: entry.blob,
        ...res
      };
      await dbSaveTrack(trackRecord);
      tracks.unshift(trackRecord);
      renderFilterChips();
      renderTrackList();
      updateStatsView();
    } catch (err) {
      console.error("Analysis failed:", err);
    }

    done++;
    queueFill.style.width = `${Math.round((done / fileEntries.length) * 100)}%`;
  }

  setTimeout(() => banner.classList.remove("visible"), 800);
}

// ==================== Playback & Lock Screen MediaSession ====================
function getNextTrackInPool(dir = 1) {
  const list = getFilteredTracks();
  const pool = list.length ? list : tracks;
  if (!pool.length) return null;
  const idx = pool.findIndex((t) => t.id === currentTrackId);
  if (idx === -1) return dir >= 0 ? pool[0] : pool[pool.length - 1];
  const nextIdx = (idx + dir + pool.length) % pool.length;
  return pool[nextIdx] || null;
}

function getEffectiveDuration() {
  const track = tracks.find((t) => t.id === currentTrackId);
  const decodedDur = track && Number.isFinite(track.durationSec) && track.durationSec > 0
    ? track.durationSec
    : 0;
  if (decodedDur > 0) return decodedDur;
  return Number.isFinite(audioEl.duration) && audioEl.duration > 0 ? audioEl.duration : 0;
}

function updateMediaSessionPosition() {
  if (!("mediaSession" in navigator) || typeof navigator.mediaSession.setPositionState !== "function") return;
  const dur = getEffectiveDuration();
  if (!Number.isFinite(dur) || dur <= 0) return;
  const cur = Math.max(0, Math.min(audioEl.currentTime || 0, dur));
  try {
    navigator.mediaSession.setPositionState({
      duration: dur,
      playbackRate: audioEl.playbackRate || 1,
      position: cur
    });
    lastPosSyncAt = Date.now();
  } catch (_) {}
}

function attemptPlay(expectedTrackId, expectedGen, attempt = 0) {
  if (expectedGen !== playGeneration || currentTrackId !== expectedTrackId || userPaused) return;
  setAudioSessionPlayback();
  const p = audioEl.play();
  if (p && typeof p.then === "function") {
    p.then(() => {
      if (expectedGen !== playGeneration || currentTrackId !== expectedTrackId || userPaused) return;
      isTransitioning = false;
      clearTimeout(transitionTimer);
      if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "playing";
      updateMediaSessionPosition();
    }).catch((err) => {
      if (expectedGen !== playGeneration || currentTrackId !== expectedTrackId || userPaused) return;
      console.warn(`Play attempt ${attempt + 1} failed:`, err);
      if (attempt < 3) {
        let retried = false;
        const doRetry = () => {
          if (retried || expectedGen !== playGeneration || currentTrackId !== expectedTrackId || userPaused) return;
          retried = true;
          attemptPlay(expectedTrackId, expectedGen, attempt + 1);
        };
        if (audioEl.readyState < 2) {
          audioEl.addEventListener("canplay", doRetry, { once: true });
        }
        setTimeout(doRetry, (attempt + 1) * 350);
      } else {
        isTransitioning = false;
        clearTimeout(transitionTimer);
      }
    });
  } else {
    isTransitioning = false;
    clearTimeout(transitionTimer);
  }
}

function playTrackById(id) {
  const track = tracks.find((t) => t.id === id);
  if (!track || !track.blob) return;

  setAudioSessionPlayback();
  const gen = ++playGeneration;
  isTransitioning = true;
  userPaused = false;
  lastObservedTime = 0;
  lastAdvanceAt = Date.now();
  playbackStartedWallMs = lastAdvanceAt;
  playbackStartAudioPos = 0;
  errorRecoveredTrackId = null;

  clearTimeout(transitionTimer);
  transitionTimer = setTimeout(() => {
    isTransitioning = false;
  }, 5000);

  const prevUrl = currentObjectUrl;
  currentObjectUrl = URL.createObjectURL(ensureTypedAudioBlob(track.blob, track.title));
  currentTrackId = track.id;
  inspectedTrackId = track.id;

  audioEl.loop = true;
  audioEl.src = currentObjectUrl;
  attemptPlay(track.id, gen, 0);

  if (prevUrl) {
    setTimeout(() => {
      try { URL.revokeObjectURL(prevUrl); } catch (_) {}
    }, 3000);
  }

  setupMediaSession(track);
  updateMediaSessionPosition();
  updateMiniPlayer(track);
  updateActiveTrackRowHighlight();
  if (!document.hidden) {
    populateSheet(track);
    const dur = getEffectiveDuration();
    if (dur > 0) document.getElementById("seekDurText").textContent = formatTime(dur);
  }
}

function advanceToNextTrack(reason) {
  if (isTransitioning || userPaused) return;
  const now = Date.now();
  if (now - lastAdvanceAt < 1200) return;

  const nextTrack = getNextTrackInPool(1);
  if (!nextTrack) return;

  if (nextTrack.id === currentTrackId) {
    // Only 1 track in pool: let native loop repeat seamlessly without clipping or reloading
    playbackStartedWallMs = now;
    playbackStartAudioPos = 0;
    if (reason === "ended") {
      lastManualSeekAt = now;
      lastObservedTime = 0;
      audioEl.currentTime = 0;
      attemptPlay(currentTrackId, ++playGeneration, 0);
    } else {
      lastAdvanceAt = now;
      lastObservedTime = 0;
      updateMediaSessionPosition();
    }
    return;
  }

  playTrackById(nextTrack.id);
}

function updateMiniPlayer(track) {
  const mini = document.getElementById("miniPlayer");
  if (!track) {
    mini.classList.remove("visible");
    return;
  }
  const color = track.vibeColor || "#10b981";
  applyActiveVibeColor(color);
  mini.classList.add("visible");
  document.getElementById("miniTitle").textContent = track.title;
  document.getElementById("miniSub").textContent = `${track.artist} · ${track.vibeShort || ""}`;
  document.getElementById("miniProgressFill").style.background = color;

  const miniArt = document.getElementById("miniArt");
  const miniCover = document.getElementById("miniCoverImg");
  if (miniArt && miniCover) {
    if (track.coverDataUrl) {
      miniCover.src = track.coverDataUrl;
      miniCover.style.display = "block";
      miniArt.classList.add("has-cover");
    } else {
      miniCover.removeAttribute("src");
      miniCover.style.display = "none";
      miniArt.classList.remove("has-cover");
    }
  }
}

function setupMediaSession(track) {
  if (!("mediaSession" in navigator)) return;
  const art180 = new URL("./apple-touch-icon.png", window.location.href).href;
  const art512 = new URL("./icon-512.png", window.location.href).href;
  const artwork = [];
  if (track.coverDataUrl) {
    const mimeMatch = track.coverDataUrl.match(/^data:([^;]+);/);
    artwork.push({
      src: track.coverDataUrl,
      sizes: "512x512",
      type: mimeMatch ? mimeMatch[1] : "image/jpeg"
    });
  }
  artwork.push(
    { src: art180, sizes: "180x180", type: "image/png" },
    { src: art512, sizes: "512x512", type: "image/png" }
  );

  navigator.mediaSession.metadata = new MediaMetadata({
    title: track.title,
    artist: `${track.artist} · ${track.vibeShort || ""}`,
    album: `SoundPulse AI (${track.genreDisplay || "Музыка"})`,
    artwork
  });
  navigator.mediaSession.playbackState = "playing";

  const safeHandler = (action, fn) => {
    try {
      navigator.mediaSession.setActionHandler(action, fn);
    } catch (_) {}
  };

  safeHandler("play", () => {
    userPaused = false;
    setAudioSessionPlayback();
    if (currentTrackId) attemptPlay(currentTrackId, ++playGeneration, 0);
    else audioEl.play().catch(() => {});
  });
  safeHandler("pause", () => {
    playGeneration++;
    userPaused = true;
    audioEl.pause();
  });
  safeHandler("previoustrack", () => {
    if (audioEl.currentTime > 3) {
      const now = Date.now();
      lastManualSeekAt = now;
      lastObservedTime = 0;
      playbackStartedWallMs = now;
      playbackStartAudioPos = 0;
      audioEl.currentTime = 0;
      updateMediaSessionPosition();
    } else {
      playAdjacent(-1);
    }
  });
  safeHandler("nexttrack", () => playAdjacent(1));
  safeHandler("seekto", (details) => {
    if (details.seekTime != null && Number.isFinite(details.seekTime)) {
      const dur = getEffectiveDuration();
      const target = dur > 0 ? Math.max(0, Math.min(details.seekTime, dur)) : Math.max(0, details.seekTime);
      const now = Date.now();
      lastManualSeekAt = now;
      lastObservedTime = target;
      playbackStartedWallMs = now;
      playbackStartAudioPos = target;
      audioEl.currentTime = target;
      updateMediaSessionPosition();
    }
  });
}

function playAdjacent(dir) {
  const nextTrack = getNextTrackInPool(dir);
  if (!nextTrack) return;
  playTrackById(nextTrack.id);
}

function playRandomTrack() {
  const list = getFilteredTracks();
  const pool = list.length ? list : tracks;
  if (!pool.length) return;
  if (pool.length === 1) {
    playTrackById(pool[0].id);
    return;
  }
  const candidates = pool.filter((t) => t.id !== currentTrackId);
  const pick = candidates[Math.floor(Math.random() * candidates.length)] || pool[0];
  playTrackById(pick.id);
}

function openInspectorSheet(id, initialTab = "player") {
  const track = tracks.find((t) => t.id === id) || tracks.find((t) => t.id === currentTrackId);
  if (!track) return;
  inspectedTrackId = track.id;
  populateSheet(track);
  setSheetTab(initialTab);
  document.getElementById("playerSheet").classList.add("open");
  startVisualizerLoop();
}

function populateSheet(track) {
  if (!track) return;
  const color = track.vibeColor || "#10b981";
  applyActiveVibeColor(color);
  syncSheetFavButton(track);

  const vizCard = document.getElementById("sheetVizCard");
  const coverFrame = document.getElementById("sheetCoverFrame");
  const coverImg = document.getElementById("sheetCoverImg");
  const coverBg = document.getElementById("sheetCoverBg");
  if (vizCard && coverFrame && coverImg && coverBg) {
    if (track.coverDataUrl) {
      coverImg.src = track.coverDataUrl;
      coverBg.src = track.coverDataUrl;
      coverFrame.style.display = "block";
      coverBg.style.display = "block";
      vizCard.classList.add("has-cover");
    } else {
      coverImg.removeAttribute("src");
      coverBg.removeAttribute("src");
      coverFrame.style.display = "none";
      coverBg.style.display = "none";
      vizCard.classList.remove("has-cover");
    }
  }

  document.getElementById("sheetVibeTitle").textContent = track.vibe || "—";
  document.getElementById("sheetVibeTitle").style.color = color;
  document.getElementById("sheetVibePct").textContent = track.vibeConfidence
    ? `${Math.round(track.vibeConfidence * 100)}%`
    : "—";
  document.getElementById("sheetVibePct").style.color = color;

  document.getElementById("sheetTrackTitle").textContent = track.title;
  document.getElementById("sheetTrackArtist").textContent = track.artist;
  document.getElementById("sheetTrackDsp").textContent =
    `${track.genreDisplay || "—"} · ${track.bpm || "—"} BPM · Энергия ${Math.round((track.energy || 0.5) * 100)}%`;

  // Render 5 Vibes bars
  const vibesHtml = (track.vibeScores || []).map((v) => {
    const pct = (v.prob * 100).toFixed(1);
    return `
      <div class="bar-list-row">
        <div class="bar-list-head">
          <span>${escapeHtml(v.name)}</span>
          <span class="num" style="color:var(--muted)">${pct}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${pct}%; background:${v.color};"></div>
        </div>
      </div>
    `;
  }).join("");
  document.getElementById("sheetVibesList").innerHTML = vibesHtml;

  // Render Top-5 Genres bars
  const genresHtml = (track.topGenres || []).map((g) => {
    const pct = (g.prob * 100).toFixed(1);
    return `
      <div class="bar-list-row">
        <div class="bar-list-head">
          <span>${escapeHtml(g.name)}</span>
          <span class="num" style="color:var(--muted)">${pct}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${pct}%; background:${color};"></div>
        </div>
      </div>
    `;
  }).join("");
  document.getElementById("sheetGenresList").innerHTML = genresHtml;
}

// ==================== 20-Bar GPU-Safe Visualizer ====================
function initVizBars() {
  const container = document.getElementById("sheetVizBars");
  container.innerHTML = Array.from({ length: 20 }, () => `<div class="viz-bar"></div>`).join("");
}

function startVisualizerLoop() {
  if (vizRafId) {
    cancelAnimationFrame(vizRafId);
    vizRafId = null;
  }
  const bars = document.querySelectorAll("#sheetVizBars .viz-bar");

  function tick() {
    const sheetOpen = document.getElementById("playerSheet").classList.contains("open");
    const track = tracks.find((t) => t.id === currentTrackId);
    const color = track?.vibeColor || "#10b981";

    if (!sheetOpen || document.hidden || audioEl.paused) {
      bars.forEach((bar, i) => {
        const rest = 0.08 + Math.sin(i * 0.55) * 0.03;
        bar.style.transform = `scaleY(${rest.toFixed(3)})`;
        bar.style.background = color;
      });
      vizRafId = null;
      return;
    }

    if (isSwipeInteracting) {
      vizRafId = requestAnimationFrame(tick);
      return;
    }

    const time = audioEl.currentTime || 0;
    const bpm = track?.bpm || 110;
    const energy = track?.energy || 0.75;
    const beatSec = 60 / Math.max(40, bpm);
    const phase = (time % beatSec) / beatSec;
    const beatPulse = Math.sin(phase * Math.PI);

    bars.forEach((bar, i) => {
      const centerBias = 1 - Math.abs((i - 9.5) / 11) * 0.32;
      const harmonic = Math.sin(time * 5.4 + i * 0.65) * 0.5 + 0.5;
      const sub = Math.cos(time * 3.1 + i * 1.15) * 0.3 + 0.3;
      const weight = (beatPulse * 0.52 + harmonic * 0.33 + sub * 0.15) * energy * centerBias;
      const scale = Math.max(0.08, Math.min(1, weight * 1.08));
      bar.style.transform = `scaleY(${scale.toFixed(3)})`;
      bar.style.background = color;
    });

    vizRafId = requestAnimationFrame(tick);
  }
  vizRafId = requestAnimationFrame(tick);
}

// ==================== Deterministic Pointer-Captured Seek Bar ====================
function initSeekEvents() {
  const area = document.getElementById("seekTouchArea");
  const fill = document.getElementById("seekFill");
  const knob = document.getElementById("seekKnob");
  const curText = document.getElementById("seekCurText");

  function getRatioFromEvent(e) {
    const rect = area.getBoundingClientRect();
    const x = (e.clientX ?? (e.touches?.[0]?.clientX || 0)) - rect.left;
    return Math.max(0, Math.min(1, x / Math.max(1, rect.width)));
  }

  function previewRatio(ratio) {
    const pct = `${(ratio * 100).toFixed(2)}%`;
    fill.style.width = pct;
    knob.style.left = pct;
    const dur = getEffectiveDuration();
    if (dur > 0) {
      curText.textContent = formatTime(ratio * dur);
    }
  }

  area.addEventListener("pointerdown", (e) => {
    if (getEffectiveDuration() <= 0) return;
    isUserSeeking = true;
    area.setPointerCapture(e.pointerId);
    previewRatio(getRatioFromEvent(e));
  });

  area.addEventListener("pointermove", (e) => {
    if (!isUserSeeking) return;
    previewRatio(getRatioFromEvent(e));
  });

  function commitPointerSeek(e) {
    if (!isUserSeeking) return;
    const ratio = getRatioFromEvent(e);
    isUserSeeking = false;
    const dur = getEffectiveDuration();
    if (dur > 0) {
      const target = ratio * dur;
      if (target >= dur - 0.35) {
        playAdjacent(1);
      } else {
        lastManualSeekAt = Date.now();
        lastObservedTime = target;
        playbackStartedWallMs = lastManualSeekAt;
        playbackStartAudioPos = target;
        audioEl.currentTime = target;
        updateMediaSessionPosition();
      }
    }
  }

  area.addEventListener("pointerup", commitPointerSeek);
  area.addEventListener("pointercancel", () => { isUserSeeking = false; });
}

// ==================== Tactile 60 FPS iOS Swipe Gestures ====================
let lastMiniSwipeAt = 0;
let isSwipeInteracting = false;

function initSwipeGestures() {
  const sheet = document.getElementById("playerSheet");
  const sheetBody = sheet ? sheet.querySelector(".sheet-body") : null;
  const stageShell = document.getElementById("sheetStageShell");
  const panePlayer = document.getElementById("sheetPanePlayer");
  const mini = document.getElementById("miniPlayer");
  const miniInner = mini ? mini.querySelector(".mini-inner") : null;

  if (sheet) {
    let startX = 0;
    let startY = 0;
    let startTime = 0;
    let mode = null; // "close" | "track" | "ignore"
    let lastDx = 0;
    let lastDy = 0;
    let moveRaf = 0;
    let isTrackAnimating = false;
    let isClosingAnimating = false;

    const cancelMoveRaf = () => {
      if (moveRaf) {
        cancelAnimationFrame(moveRaf);
        moveRaf = 0;
      }
    };

    const resetSheetDrag = () => {
      cancelMoveRaf();
      isSwipeInteracting = false;
      sheet.classList.remove("dragging");
      if (!isClosingAnimating) {
        sheet.style.transform = "";
        sheet.style.opacity = "";
      }
      if (stageShell && !isTrackAnimating) {
        stageShell.classList.remove("swiping", "swipe-exit");
        stageShell.style.transform = "";
        stageShell.style.opacity = "";
      }
      mode = null;
      lastDx = 0;
      lastDy = 0;
    };

    const animateStageTrackSwitch = (dir) => {
      // dir: 1 = next (swipe left, exits left -> enters from right), -1 = prev (swipe right, exits right -> enters from left)
      if (!stageShell) {
        playAdjacent(dir);
        return;
      }
      isTrackAnimating = true;
      const exitSign = dir > 0 ? -1 : 1;
      const enterSign = -exitSign;

      stageShell.classList.remove("swiping");
      stageShell.classList.add("swipe-exit");
      stageShell.style.transform = `translate3d(${exitSign * 115}%, 0, 0) scale(0.94)`;
      stageShell.style.opacity = "0";

      setTimeout(() => {
        playAdjacent(dir);

        // Place card on opposite side without transition, then spring cleanly to center
        stageShell.classList.remove("swipe-exit");
        stageShell.classList.add("swiping");
        stageShell.style.transform = `translate3d(${enterSign * 78}%, 0, 0) scale(0.95)`;
        stageShell.style.opacity = "0";

        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            stageShell.classList.remove("swiping");
            stageShell.style.transform = "translate3d(0, 0, 0) scale(1)";
            stageShell.style.opacity = "1";
            setTimeout(() => {
              stageShell.style.transform = "";
              stageShell.style.opacity = "";
              isTrackAnimating = false;
            }, 330);
          });
        });
      }, 190);
    };

    const animateSheetSwipeClose = () => {
      isClosingAnimating = true;
      sheet.classList.remove("dragging");
      sheet.classList.add("closing-swipe");
      sheet.style.transform = "translate3d(0, 100%, 0)";
      sheet.style.opacity = "0";

      setTimeout(() => {
        sheet.classList.remove("open", "closing-swipe");
        sheet.style.transform = "";
        sheet.style.opacity = "";
        isClosingAnimating = false;
      }, 280);
    };

    sheet.addEventListener("touchstart", (e) => {
      if (!sheet.classList.contains("open") || isTrackAnimating || isClosingAnimating || !e.touches || e.touches.length !== 1) return;
      if (e.target && typeof e.target.closest === "function" && e.target.closest("#seekTouchArea, button")) {
        mode = "ignore";
        return;
      }
      const touch = e.touches[0];
      startX = touch.clientX;
      startY = touch.clientY;
      startTime = Date.now();
      lastDx = 0;
      lastDy = 0;
      mode = null;
    }, { passive: true });

    sheet.addEventListener("touchmove", (e) => {
      if (mode === "ignore" || isTrackAnimating || isClosingAnimating || !e.touches || e.touches.length !== 1) return;
      const touch = e.touches[0];
      const dx = touch.clientX - startX;
      const dy = touch.clientY - startY;

      if (!mode) {
        if (Math.abs(dx) < 8 && Math.abs(dy) < 8) return;
        const canCloseDown = dy > 0 && dy > Math.abs(dx) * 1.15 && (!sheetBody || sheetBody.scrollTop <= 2);
        const canSwipeTrack = Math.abs(dx) > Math.abs(dy) * 1.1 && panePlayer && panePlayer.classList.contains("active");
        if (canSwipeTrack && stageShell) {
          mode = "track";
          isSwipeInteracting = true;
          stageShell.classList.add("swiping");
        } else if (canCloseDown) {
          mode = "close";
          isSwipeInteracting = true;
          sheet.classList.add("dragging");
        } else {
          mode = "ignore";
          return;
        }
      }

      if (mode === "close") {
        lastDy = Math.max(0, dy);
        if (e.cancelable) e.preventDefault();
        if (!moveRaf) {
          moveRaf = requestAnimationFrame(() => {
            moveRaf = 0;
            if (mode !== "close") return;
            sheet.style.transform = `translate3d(0, ${lastDy.toFixed(1)}px, 0)`;
          });
        }
      } else if (mode === "track" && stageShell) {
        lastDx = dx;
        if (e.cancelable) e.preventDefault();
        if (!moveRaf) {
          moveRaf = requestAnimationFrame(() => {
            moveRaf = 0;
            if (mode !== "track") return;
            const shift = lastDx * 0.92;
            const rot = Math.max(-7, Math.min(7, lastDx * 0.022));
            const fade = Math.max(0.45, 1 - Math.abs(lastDx) / 360);
            stageShell.style.transform = `translate3d(${shift.toFixed(1)}px, 0, 0) rotate(${rot.toFixed(2)}deg)`;
            stageShell.style.opacity = fade.toFixed(2);
          });
        }
      }
    }, { passive: false });

    const finishSheetTouch = () => {
      cancelMoveRaf();
      isSwipeInteracting = false;
      if (!mode || mode === "ignore") {
        mode = null;
        return;
      }
      const elapsed = Math.max(1, Date.now() - startTime);
      const curMode = mode;
      const dx = lastDx;
      const dy = lastDy;
      mode = null;
      lastDx = 0;
      lastDy = 0;

      if (curMode === "close") {
        const velocity = dy / elapsed;
        if (dy > 90 || (dy > 34 && velocity > 0.38)) {
          animateSheetSwipeClose();
        } else {
          sheet.classList.remove("dragging");
          sheet.style.transform = "";
        }
      } else if (curMode === "track") {
        const velocity = Math.abs(dx) / elapsed;
        if (Math.abs(dx) > 56 || (Math.abs(dx) > 24 && velocity > 0.32)) {
          animateStageTrackSwitch(dx < 0 ? 1 : -1);
        } else if (stageShell) {
          stageShell.classList.remove("swiping");
          stageShell.style.transform = "";
          stageShell.style.opacity = "";
        }
      }
    };

    sheet.addEventListener("touchend", finishSheetTouch, { passive: true });
    sheet.addEventListener("touchcancel", resetSheetDrag, { passive: true });
  }

  if (mini) {
    const targetEl = miniInner || mini;
    let mStartX = 0;
    let mStartY = 0;
    let mStartTime = 0;
    let mMode = null;
    let mDx = 0;
    let mRaf = 0;
    let mAnimating = false;

    const resetMiniDrag = () => {
      if (mRaf) {
        cancelAnimationFrame(mRaf);
        mRaf = 0;
      }
      targetEl.classList.remove("swiping");
      if (!mAnimating) {
        targetEl.style.transform = "";
        targetEl.style.opacity = "";
      }
      mMode = null;
      mDx = 0;
    };

    const animateMiniSwitch = (dir) => {
      mAnimating = true;
      const exitSign = dir > 0 ? -1 : 1;
      targetEl.classList.remove("swiping");
      targetEl.style.transform = `translate3d(${exitSign * 70}px, 0, 0)`;
      targetEl.style.opacity = "0";

      setTimeout(() => {
        playAdjacent(dir);
        targetEl.classList.add("swiping");
        targetEl.style.transform = `translate3d(${-exitSign * 50}px, 0, 0)`;
        targetEl.style.opacity = "0";

        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            targetEl.classList.remove("swiping");
            targetEl.style.transform = "translate3d(0, 0, 0)";
            targetEl.style.opacity = "1";
            setTimeout(() => {
              targetEl.style.transform = "";
              targetEl.style.opacity = "";
              mAnimating = false;
            }, 260);
          });
        });
      }, 140);
    };

    mini.addEventListener("touchstart", (e) => {
      if (mAnimating || !e.touches || e.touches.length !== 1) return;
      if (e.target && typeof e.target.closest === "function" && e.target.closest("button")) {
        mMode = "ignore";
        return;
      }
      mStartX = e.touches[0].clientX;
      mStartY = e.touches[0].clientY;
      mStartTime = Date.now();
      mMode = null;
      mDx = 0;
    }, { passive: true });

    mini.addEventListener("touchmove", (e) => {
      if (mMode === "ignore" || mAnimating || !e.touches || e.touches.length !== 1) return;
      const dx = e.touches[0].clientX - mStartX;
      const dy = e.touches[0].clientY - mStartY;
      if (!mMode) {
        if (Math.abs(dx) < 10 && Math.abs(dy) < 10) return;
        if (Math.abs(dx) > Math.abs(dy) * 1.2) {
          mMode = "track";
          targetEl.classList.add("swiping");
        } else {
          mMode = "ignore";
          return;
        }
      }
      if (mMode === "track") {
        mDx = dx;
        if (e.cancelable) e.preventDefault();
        if (!mRaf) {
          mRaf = requestAnimationFrame(() => {
            mRaf = 0;
            if (mMode !== "track") return;
            targetEl.style.transform = `translate3d(${(mDx * 0.72).toFixed(1)}px, 0, 0)`;
            targetEl.style.opacity = Math.max(0.45, 1 - Math.abs(mDx) / 220).toFixed(2);
          });
        }
      }
    }, { passive: false });

    mini.addEventListener("touchend", () => {
      if (mRaf) {
        cancelAnimationFrame(mRaf);
        mRaf = 0;
      }
      if (mMode !== "track") {
        mMode = null;
        return;
      }
      const dx = mDx;
      const elapsed = Math.max(1, Date.now() - mStartTime);
      mMode = null;
      mDx = 0;
      lastMiniSwipeAt = Date.now();
      const velocity = Math.abs(dx) / elapsed;
      if (Math.abs(dx) > 46 || (Math.abs(dx) > 22 && velocity > 0.34)) {
        animateMiniSwitch(dx < 0 ? 1 : -1);
      } else {
        targetEl.classList.remove("swiping");
        targetEl.style.transform = "";
        targetEl.style.opacity = "";
      }
    }, { passive: true });

    mini.addEventListener("touchcancel", resetMiniDrag, { passive: true });
  }
}

// ==================== Audius Search & Direct Download ====================
async function searchAudiusApi(q) {
  try {
    const url = `https://api.audius.co/v1/tracks/search?query=${encodeURIComponent(q)}&app_name=SoundPulsePWA`;
    const resp = await fetch(url);
    if (!resp.ok) return [];
    const json = await resp.json();
    return (json.data || []).filter((item) => item.is_streamable !== false);
  } catch (e) {
    console.warn("Audius query error:", e);
    return [];
  }
}

async function executeAudiusSearch(query, resultsEl, statusText) {
  statusText.innerHTML = `Поиск «<b>${escapeHtml(query)}</b>» в каталоге…`;

  // 1. Try full cleaned query
  let items = await searchAudiusApi(query);

  // 2. If 0 results, try query without hyphens/dashes
  if (!items.length && /[-–—]/.test(query)) {
    const simplified = query.replace(/[-–—]+/g, " ").replace(/\s+/g, " ").trim();
    items = await searchAudiusApi(simplified);
  }

  // 3. If still 0 results, try track title (after dash) or artist (before dash)
  if (!items.length && /[-–—]/.test(query)) {
    const parts = query.split(/[-–—]/).map((s) => s.trim()).filter(Boolean);
    if (parts.length >= 2) {
      items = await searchAudiusApi(parts[1]); // e.g. "Bailando"
      if (!items.length) {
        items = await searchAudiusApi(parts[0]); // e.g. "Enrique Iglesias"
      }
    }
  }

  // 4. Fallback: try first 2 words
  if (!items.length) {
    const words = query.split(/\s+/).slice(0, 2).join(" ");
    if (words && words !== query) {
      items = await searchAudiusApi(words);
    }
  }

  if (!items.length) {
    statusText.innerHTML = `По запросу «<b>${escapeHtml(query)}</b>» ничего не найдено.<br><span style="font-size:12px;opacity:0.85">Попробуйте ввести только название песни или имя исполнителя (например, <i>Bailando</i>).</span>`;
    resultsEl.innerHTML = "";
    return;
  }

  statusText.innerHTML = `Найдено треков: <b>${items.length}</b>. Нажмите «Скачать» для сохранения в память iPhone:`;
  resultsEl.innerHTML = items.slice(0, 15).map((item) => {
    const title = item.title || "Без названия";
    const artist = item.user?.name || "Audius Artist";
    const thumb = item.artwork?.["150x150"] || "";
    const dur = formatTime(item.duration || 0);
    return `
      <div class="dl-result-row">
        ${thumb ? `<img class="dl-thumb" src="${escapeHtml(thumb)}" alt="" loading="lazy" />` : `<div class="dl-thumb"></div>`}
        <div class="dl-meta">
          <div class="track-title">${escapeHtml(title)}</div>
          <div class="track-line2">${escapeHtml(artist)} · <span class="num">${dur}</span></div>
        </div>
        <button class="btn-dl-item" data-id="${escapeHtml(item.id)}" data-title="${escapeHtml(title)}" data-artist="${escapeHtml(artist)}" type="button">Скачать</button>
      </div>
    `;
  }).join("");

  resultsEl.querySelectorAll(".btn-dl-item").forEach((btn) => {
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.textContent = "Загрузка…";
      try {
        const streamUrl = `https://api.audius.co/v1/tracks/${encodeURIComponent(btn.dataset.id)}/stream?app_name=SoundPulsePWA`;
        const r = await fetch(streamUrl);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const blob = await r.blob();
        btn.textContent = "AI-анализ…";
        await addAudioBlobs([{
          title: btn.dataset.title,
          artist: btn.dataset.artist,
          blob
        }]);
        btn.textContent = "В памяти ✓";
        btn.style.background = "rgba(16, 185, 129, 0.2)";
        btn.style.borderColor = "var(--accent-emerald)";
        btn.style.color = "var(--accent-emerald)";
      } catch (e) {
        btn.textContent = "Ошибка";
        btn.disabled = false;
        console.error("Download track error:", e);
      }
    });
  });
}

async function handleDownloadSearch() {
  const input = document.getElementById("dlQueryInput").value.trim();
  if (!input) return;

  const banner = document.getElementById("dlStatusBanner");
  const statusText = document.getElementById("dlStatusText");
  const resultsEl = document.getElementById("dlResultsList");

  banner.classList.add("visible");
  resultsEl.innerHTML = "";

  // 1. YouTube link detection -> resolve song title via oEmbed and search Audius
  const isYouTube = /(?:youtu\.be\/|youtube\.com\/(?:watch\?v=|embed\/|shorts\/))([\w-]{11})/i.test(input);
  if (isYouTube) {
    statusText.textContent = "Распознаём название трека по ссылке YouTube…";
    try {
      const oembedUrl = `https://noembed.com/embed?url=${encodeURIComponent(input)}`;
      const oembedResp = await fetch(oembedUrl);
      if (oembedResp.ok) {
        const oembedData = await oembedResp.json();
        let rawTitle = oembedData.title || "";
        // 1. Strip bracketed / parenthesized metadata: (Lyrics), [Official Video], etc.
        let cleanTitle = rawTitle
          .replace(/\s*[\(\[][^\)\]]*(?:Official|Music|Video|Lyrics|Audio|HD|4K|Visualizer|Clip|Remix|Edit|ft\.|feat\.)[^\)\]]*[\)\]]/gi, "")
          .replace(/\s*\|\s*.*$/, "")
          .replace(/\s*\/\/\s*.*$/, "")
          .trim();

        // 2. Strip trailing "feat. ...", "ft. ...", "featuring ..."
        cleanTitle = cleanTitle.replace(/\s+\b(?:feat\.?|ft\.?|featuring)\b.*$/i, "").trim();

        if (cleanTitle) {
          statusText.innerHTML = `🎵 Распознано: <b>${escapeHtml(cleanTitle)}</b><br><span style="font-size:12px;opacity:0.85">Ищем для скачивания в память iPhone…</span>`;
          await executeAudiusSearch(cleanTitle, resultsEl, statusText);
          return;
        }
      }
    } catch (e) {
      console.warn("YouTube oEmbed lookup failed:", e);
    }

    statusText.innerHTML = `⚠️ YouTube блокирует прямое скачивание через браузер на iPhone (CORS).<br>💡 Введите <b>название песни или исполнителя текстом</b> в строку поиска, либо используйте SoundPulse.exe на ПК (где встроен yt-dlp).`;
    return;
  }

  // 2. Direct Audio URL download (.mp3, .m4a, .wav, .flac, .ogg)
  if (/^https?:\/\//i.test(input)) {
    statusText.textContent = "Скачивание аудио по прямой ссылке…";
    try {
      const resp = await fetch(input);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const name = decodeURIComponent(input.split("/").pop().split("?")[0]) || "Track.mp3";
      const meta = parseFileName(name);
      statusText.textContent = "Запущен AI-анализ…";
      await addAudioBlobs([{ title: meta.title, artist: meta.artist, blob }]);
      statusText.textContent = "✅ Трек успешно добавлен в память iPhone!";
      document.getElementById("dlQueryInput").value = "";
    } catch (err) {
      statusText.textContent = `Ошибка скачивания: ${err.message}. Убедитесь, что ссылка ведёт напрямую на .mp3/.m4a файл с поддержкой CORS.`;
    }
    return;
  }

  // 3. Normal text query search
  await executeAudiusSearch(input, resultsEl, statusText);
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ==================== Bootstrap ====================
async function initApp() {
  initDspTables();
  initVizBars();
  initSeekEvents();
  initSwipeGestures();
  setAudioSessionPlayback();
  audioEl.loop = true;

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").then((reg) => {
      reg.update();
    }).catch(() => {});

    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (!window.__swReloaded) {
        window.__swReloaded = true;
        window.location.reload();
      }
    });
  }

  // Load saved tracks from IndexedDB
  try {
    tracks = await dbGetAllTracks();
  } catch (_) {
    tracks = [];
  }
  renderFilterChips();
  renderTrackList();
  updateStatsView();
  backfillMissingCovers().catch(() => {});

  // Load labels.json + MusicAudioNetV2 ONNX model
  const statusDot = document.getElementById("aiStatusDot");
  const statusText = document.getElementById("aiStatusText");
  let lastAiError = null;

  document.getElementById("aiStatusPill").addEventListener("click", () => {
    if (ortSession) {
      alert("🟢 SoundPulse AI (MusicAudioNetV2)\nМодель загружена в память iPhone.\n12 жанров + 5 вайбов работают локально офлайн.");
    } else {
      alert("⚠️ Статус AI: " + (lastAiError || "Инициализация нейросети..."));
    }
  });

  try {
    const lblResp = await fetch("./models/labels.json");
    if (lblResp.ok) {
      modelLabels = await lblResp.json();
      renderFilterChips();
      updateStatsView();
    }

    statusText.textContent = "Загрузка AI…";

    // Configure single-threaded WebAssembly execution provider for iOS Safari / Mobile WebKit
    if (window.ort && ort.env && ort.env.wasm) {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
    }

    const modelResp = await fetch("./models/music_classifier.onnx");
    if (!modelResp.ok) throw new Error(`HTTP ${modelResp.status} загрузки модели`);
    const modelBuf = await modelResp.arrayBuffer();

    try {
      ortSession = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
        executionProviders: ["wasm"]
      });
    } catch (simdErr) {
      console.warn("WASM SIMD failed on this device, trying fallback...", simdErr);
      if (window.ort && ort.env && ort.env.wasm) {
        ort.env.wasm.simd = false;
      }
      ortSession = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
        executionProviders: ["wasm"]
      });
    }

    statusDot.className = "status-dot ready";
    statusText.textContent = "AI";
  } catch (err) {
    statusDot.className = "status-dot error";
    statusText.textContent = "Офлайн";
    lastAiError = err.message || String(err);
    console.error("ONNX init error:", err);
  }

  // Wire UI events
  const fileInput = document.getElementById("fileInput");
  document.getElementById("btnAddFiles").addEventListener("click", () => fileInput.click());
  document.getElementById("btnEmptyAdd").addEventListener("click", () => fileInput.click());
  const btnImportHero = document.getElementById("btnImportHero");
  if (btnImportHero) btnImportHero.addEventListener("click", () => fileInput.click());
  document.getElementById("btnEmptyGoDownload").addEventListener("click", () => {
    document.querySelector('[data-target="viewDownload"]').click();
  });

  const btnPlayAll = document.getElementById("btnPlayAll");
  if (btnPlayAll) {
    btnPlayAll.addEventListener("click", () => {
      const list = getFilteredTracks();
      const pool = list.length ? list : tracks;
      if (pool.length) playTrackById(pool[0].id);
    });
  }
  const btnShuffleAll = document.getElementById("btnShuffleAll");
  if (btnShuffleAll) btnShuffleAll.addEventListener("click", playRandomTrack);
  const btnSheetShuffle = document.getElementById("btnSheetShuffle");
  if (btnSheetShuffle) btnSheetShuffle.addEventListener("click", playRandomTrack);
  const btnOpenAiTab = document.getElementById("btnOpenAiTab");
  if (btnOpenAiTab) btnOpenAiTab.addEventListener("click", () => setSheetTab("ai"));
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setSheetTab(btn.dataset.sheetTab || "player"));
  });

  fileInput.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    const entries = files.map((f) => {
      const meta = parseFileName(f.name);
      return { title: meta.title, artist: meta.artist, blob: f };
    });
    fileInput.value = "";
    await addAudioBlobs(entries);
  });

  document.getElementById("searchInput").addEventListener("input", renderTrackList);

  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".view-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(tab.dataset.target).classList.add("active");
    });
  });

  document.getElementById("btnDlSearch").addEventListener("click", handleDownloadSearch);
  document.getElementById("dlQueryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") handleDownloadSearch();
  });

  // Player controls
  const togglePlay = () => {
    if (!currentTrackId && tracks.length) {
      playTrackById(tracks[0].id);
      return;
    }
    if (!currentTrackId) return;
    if (audioEl.paused) {
      userPaused = false;
      setAudioSessionPlayback();
      attemptPlay(currentTrackId, ++playGeneration, 0);
    } else {
      playGeneration++;
      userPaused = true;
      audioEl.pause();
    }
  };

  document.getElementById("btnMiniPlay").addEventListener("click", togglePlay);
  document.getElementById("btnSheetPlay").addEventListener("click", togglePlay);
  document.getElementById("btnMiniNext").addEventListener("click", () => playAdjacent(1));
  document.getElementById("btnSheetNext").addEventListener("click", () => playAdjacent(1));
  document.getElementById("btnSheetPrev").addEventListener("click", () => {
    if (audioEl.currentTime > 3) {
      const now = Date.now();
      lastManualSeekAt = now;
      lastObservedTime = 0;
      playbackStartedWallMs = now;
      playbackStartAudioPos = 0;
      audioEl.currentTime = 0;
      updateMediaSessionPosition();
    } else {
      playAdjacent(-1);
    }
  });

  const btnSheetFav = document.getElementById("btnSheetFav");
  if (btnSheetFav) {
    btnSheetFav.addEventListener("click", () => {
      const id = inspectedTrackId || currentTrackId;
      if (id) toggleFavorite(id);
    });
  }

  document.getElementById("miniOpenSheet").addEventListener("click", () => {
    if (Date.now() - lastMiniSwipeAt < 280) return;
    openInspectorSheet(currentTrackId, "player");
  });
  const miniArt = document.getElementById("miniArt");
  if (miniArt) {
    miniArt.addEventListener("click", () => {
      if (Date.now() - lastMiniSwipeAt < 280) return;
      openInspectorSheet(currentTrackId, "player");
    });
  }
  document.getElementById("btnCloseSheet").addEventListener("click", () => {
    document.getElementById("playerSheet").classList.remove("open");
  });

  document.getElementById("btnDeleteTrack").addEventListener("click", async () => {
    const id = inspectedTrackId || currentTrackId;
    if (!id) return;
    await dbDeleteTrack(id);
    tracks = tracks.filter((t) => t.id !== id);
    if (currentTrackId === id) {
      playGeneration++;
      userPaused = true;
      isTransitioning = false;
      clearTimeout(transitionTimer);
      audioEl.pause();
      audioEl.removeAttribute("src");
      currentTrackId = null;
      updateMiniPlayer(null);
    }
    document.getElementById("playerSheet").classList.remove("open");
    renderFilterChips();
    renderTrackList();
    updateStatsView();
  });

  document.getElementById("btnClearAll").addEventListener("click", async () => {
    if (!tracks.length) return;
    if (!confirm("Очистить все сохранённые треки из памяти устройства?")) return;
    await dbClearAll();
    tracks = [];
    playGeneration++;
    userPaused = true;
    isTransitioning = false;
    clearTimeout(transitionTimer);
    audioEl.pause();
    currentTrackId = null;
    updateMiniPlayer(null);
    renderFilterChips();
    renderTrackList();
    updateStatsView();
  });

  audioEl.addEventListener("playing", () => {
    isTransitioning = false;
    clearTimeout(transitionTimer);
    errorRecoveredTrackId = null;
    playbackStartedWallMs = Date.now();
    playbackStartAudioPos = audioEl.currentTime || 0;
    syncPlayButtons();
    if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "playing";
    updateMediaSessionPosition();
    if (!document.hidden && document.getElementById("playerSheet").classList.contains("open")) {
      startVisualizerLoop();
    }
  });

  audioEl.addEventListener("play", () => {
    userPaused = false;
    setAudioSessionPlayback();
    syncPlayButtons();
    if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "playing";
  });

  audioEl.addEventListener("pause", () => {
    const dur = getEffectiveDuration();
    const cur = audioEl.currentTime || 0;
    const nearEnd = Number.isFinite(dur) && dur > 1.5 && (audioEl.ended || (dur - cur) <= 0.7);
    if (isTransitioning || (!userPaused && nearEnd)) {
      if (!isTransitioning && nearEnd) advanceToNextTrack("pause-near-end");
      return;
    }
    syncPlayButtons();
    if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "paused";
  });

  const syncEffectiveDuration = () => {
    const dur = getEffectiveDuration();
    if (!document.hidden && dur > 0) {
      document.getElementById("seekDurText").textContent = formatTime(dur);
    }
    updateMediaSessionPosition();
  };
  audioEl.addEventListener("loadedmetadata", syncEffectiveDuration);
  audioEl.addEventListener("durationchange", syncEffectiveDuration);

  audioEl.addEventListener("ended", () => {
    advanceToNextTrack("ended");
  });

  audioEl.addEventListener("seeked", () => {
    const dur = getEffectiveDuration();
    const cur = audioEl.currentTime || 0;
    if (!isTransitioning && !isUserSeeking && !audioEl.paused && !userPaused && isLoopWrapDetected(cur, dur)) {
      advanceToNextTrack("seeked-loop-wrap");
      return;
    }
    lastObservedTime = cur;
    updateMediaSessionPosition();
  });

  audioEl.addEventListener("timeupdate", () => {
    const dur = getEffectiveDuration();
    const cur = audioEl.currentTime || 0;

    if (!document.hidden && dur > 0) {
      const clampedCur = Math.min(cur, dur);
      const pct = `${Math.min(100, (clampedCur / dur) * 100).toFixed(2)}%`;
      document.getElementById("miniProgressFill").style.width = pct;
      if (!isUserSeeking) {
        document.getElementById("seekFill").style.width = pct;
        document.getElementById("seekKnob").style.left = pct;
        document.getElementById("seekCurText").textContent = formatTime(clampedCur);
      }
      document.getElementById("seekDurText").textContent = formatTime(dur);
    }

    if (Number.isFinite(dur) && dur > 0 && !isTransitioning && !isUserSeeking && !audioEl.paused && !userPaused) {
      // Layer 1: proactive handoff right before EOF while iOS audio session is still active
      if (dur > 1.5 && (dur - cur) <= 0.45) {
        const next = getNextTrackInPool(1);
        if (next && next.id !== currentTrackId) {
          advanceToNextTrack("timeupdate-near-end");
          return;
        }
      }

      // Layer 2: loop-wrap rescue if iOS throttled timeupdate past EOF and native loop wrapped to 0
      if (isLoopWrapDetected(cur, dur)) {
        advanceToNextTrack("timeupdate-loop-wrap");
        return;
      }

      lastObservedTime = cur;
      const now = Date.now();
      if (now - lastPosSyncAt >= 2000) {
        updateMediaSessionPosition();
      }
    }
  });

  audioEl.addEventListener("error", async () => {
    if (!currentTrackId || userPaused || errorRecoveredTrackId === currentTrackId) return;
    errorRecoveredTrackId = currentTrackId;
    const failedTrackId = currentTrackId;
    const gen = ++playGeneration;
    try {
      const fresh = await dbGetTrack(failedTrackId);
      if (!fresh || !fresh.blob || currentTrackId !== failedTrackId || userPaused || gen !== playGeneration) return;
      const idx = tracks.findIndex((t) => t.id === failedTrackId);
      if (idx >= 0) tracks[idx].blob = fresh.blob;
      const prevUrl = currentObjectUrl;
      currentObjectUrl = URL.createObjectURL(ensureTypedAudioBlob(fresh.blob, fresh.title));
      audioEl.loop = true;
      audioEl.src = currentObjectUrl;
      attemptPlay(failedTrackId, gen, 0);
      if (prevUrl) {
        setTimeout(() => {
          try { URL.revokeObjectURL(prevUrl); } catch (_) {}
        }, 3000);
      }
    } catch (recoverErr) {
      console.warn("Audio error recovery failed:", recoverErr);
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    const track = tracks.find((t) => t.id === currentTrackId);
    if (track) {
      updateMiniPlayer(track);
      populateSheet(track);
    }
    updateActiveTrackRowHighlight();
    syncPlayButtons();

    const dur = getEffectiveDuration();
    const cur = audioEl.currentTime || 0;
    if (dur > 0) {
      const clampedCur = Math.min(cur, dur);
      const pct = `${Math.min(100, (clampedCur / dur) * 100).toFixed(2)}%`;
      document.getElementById("miniProgressFill").style.width = pct;
      if (!isUserSeeking) {
        document.getElementById("seekFill").style.width = pct;
        document.getElementById("seekKnob").style.left = pct;
        document.getElementById("seekCurText").textContent = formatTime(clampedCur);
      }
      document.getElementById("seekDurText").textContent = formatTime(dur);
    }

    if (document.getElementById("playerSheet").classList.contains("open") && !audioEl.paused) {
      startVisualizerLoop();
    }
  });
}

function syncPlayButtons() {
  const playing = !audioEl.paused;
  const shell = document.getElementById("appShell");
  if (shell) shell.classList.toggle("is-playing", playing);
  document.getElementById("miniPlaySvg").style.display = playing ? "none" : "block";
  document.getElementById("miniPauseSvg").style.display = playing ? "block" : "none";
  document.getElementById("sheetPlaySvg").style.display = playing ? "none" : "block";
  document.getElementById("sheetPauseSvg").style.display = playing ? "block" : "none";
  updateActiveTrackRowHighlight();
}

document.addEventListener("DOMContentLoaded", initApp);
