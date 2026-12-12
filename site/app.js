import { buildClasses, classEmbeddings, scoreImage, decide, NOT_A_PLANT } from "./classify.js";
import { schedule, formatDay, intervalDays, SPOT_FACTOR, seasonFactor } from "./shelf.js";
import { initExplain } from "./explain.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODELS = { b16: "Xenova/clip-vit-base-patch16", b32: "Xenova/clip-vit-base-patch32" };
const DTYPES = new Set(["fp32", "fp16", "q8"]);
const SHELF_KEY = "plantpal.shelf.v1";

// Hidden knobs for comparing setups: ?model=b32&vision=q8&text=q8
const params = new URLSearchParams(location.search);
const MODEL_KEY = MODELS[params.get("model")] ? params.get("model") : "b16";
const MODEL = MODELS[MODEL_KEY];
const WANT_VISION = DTYPES.has(params.get("vision")) ? params.get("vision") : "fp16";
const TEXT_DTYPE = DTYPES.has(params.get("text")) ? params.get("text") : "fp32";

const $ = (id) => document.getElementById(id);
const plants = await (await fetch("plants.json")).json();
const plantsById = new Map(plants.map((p) => [p.id, p]));
const classes = buildClasses(plants);
const southern = new Date().getTimezoneOffset() < 0 && /Australia|Pacific\/Auckland|America\/(Sao_Paulo|Buenos_Aires|Santiago)|Africa\/Johannesburg/.test(Intl.DateTimeFormat().resolvedOptions().timeZone);

initExplain();

// ---------- progress ----------
function progress(text, pct = null) {
  const box = $("progress");
  box.hidden = false;
  box.classList.toggle("indeterminate", pct === null);
  $("progressText").textContent = text;
  $("progressPct").textContent = pct === null ? "" : `${Math.round(pct)}%`;
  if (pct !== null) $("progressFill").style.width = `${pct}%`;
}
const hideProgress = () => ($("progress").hidden = true);
function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

// ---------- model ----------
function hashText(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0).toString(36);
}
const CACHE_KEY = `plantpal.classvecs.${MODEL_KEY}.${TEXT_DTYPE}.${hashText(JSON.stringify(classes.map((c) => c.texts)))}`;

function decodeVecs(raw) {
  const bytes = Uint8Array.from(atob(raw.data), (c) => c.charCodeAt(0));
  const flat = new Float32Array(bytes.buffer);
  return classes.map((_, i) => flat.slice(i * raw.dim, (i + 1) * raw.dim));
}

// Shipped vectors are stored as one signed byte per number plus a scale per class (23 KB instead
// of 92 KB). That rounding moves cosine scores by well under 1%; the model itself stays full precision.
function decodeShipped(raw) {
  const bytes = Uint8Array.from(atob(raw.q), (c) => c.charCodeAt(0));
  const q = new Int8Array(bytes.buffer);
  return classes.map((_, i) => {
    const v = new Float32Array(raw.dim);
    let norm = 0;
    for (let j = 0; j < raw.dim; j++) { v[j] = q[i * raw.dim + j] * raw.scales[i]; norm += v[j] * v[j]; }
    norm = Math.sqrt(norm) || 1;
    for (let j = 0; j < raw.dim; j++) v[j] /= norm;
    return v;
  });
}

function exportShipped(vecs) {
  const dim = vecs[0].length;
  const q = new Int8Array(vecs.length * dim);
  const scales = vecs.map((v, i) => {
    const scale = Number((Math.max(...v.map(Math.abs)) / 127).toPrecision(6));
    for (let j = 0; j < dim; j++) q[i * dim + j] = Math.max(-127, Math.min(127, Math.round(v[j] / scale)));
    return scale;
  });
  const bytes = new Uint8Array(q.buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return JSON.stringify({ key: CACHE_KEY, dim, n: vecs.length, scales, q: btoa(bin) });
}

// Class vectors computed once with the full-precision text encoder and shipped with the page,
// so visitors only download the vision model.
async function readShippedClasses() {
  if (params.has("text")) return null;
  try {
    const raw = await (await fetch("classvecs.json?v=4")).json();
    if (raw.key !== CACHE_KEY || raw.n !== classes.length) return null;
    return decodeShipped(raw);
  } catch {
    return null;
  }
}

function readCachedClasses() {
  try {
    const raw = JSON.parse(localStorage.getItem(CACHE_KEY));
    if (!raw) return null;
    return decodeVecs(raw);
  } catch {
    return null;
  }
}
function writeCachedClasses(vecs) {
  try {
    const dim = vecs[0].length;
    const flat = new Float32Array(vecs.length * dim);
    vecs.forEach((v, i) => flat.set(v, i * dim));
    const bytes = new Uint8Array(flat.buffer);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    for (const k of Object.keys(localStorage)) if (k.startsWith("plantpal.classvecs.")) localStorage.removeItem(k);
    localStorage.setItem(CACHE_KEY, JSON.stringify({ dim, data: btoa(bin) }));
  } catch { /* storage full or private mode: we'll just recompute next time */ }
}

// fp16 tensors may come back as raw half-precision bits; turn anything into Float32Array.
function toF32(tensor) {
  const d = tensor.data;
  if (d instanceof Float32Array) return d;
  if (typeof Float16Array !== "undefined" && d instanceof Float16Array) return Float32Array.from(d);
  if (d instanceof Uint16Array) {
    const out = new Float32Array(d.length);
    for (let i = 0; i < d.length; i++) {
      const h = d[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
      out[i] = e === 0 ? s * 2 ** -14 * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + m / 1024);
    }
    return out;
  }
  return Float32Array.from(d);
}

const engine = { visionDtype: null, device: "wasm", textSource: null };
let enginePromise = null;
function loadEngine() {
  if (enginePromise) return enginePromise;
  enginePromise = (async () => {
    progress("Getting the vision model ready", null);
    const T = await import(TRANSFORMERS);
    T.env.allowLocalModels = false;
    const files = {};
    const onProgress = (e) => {
      if (e.status !== "progress" || !e.total) return;
      files[e.file] = [e.loaded, e.total];
      const [loaded, total] = Object.values(files).reduce((a, [l, t]) => [a[0] + l, a[1] + t], [0, 0]);
      progress(`Downloading the vision model, ${(total / 1e6).toFixed(0)} MB the first time`, (100 * loaded) / total);
    };
    let device = "wasm";
    try {
      if (navigator.gpu && (await navigator.gpu.requestAdapter())) device = "webgpu";
    } catch { /* no WebGPU */ }
    engine.device = device;

    const loadVision = async () => {
      const order = [WANT_VISION, ...(WANT_VISION === "q8" ? [] : ["q8"])];
      let lastErr;
      for (const dtype of order) {
        try {
          const model = await T.CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype, device, progress_callback: onProgress });
          engine.visionDtype = dtype;
          return model;
        } catch (err) {
          console.warn(`Vision model with ${dtype} failed`, err);
          lastErr = err;
        }
      }
      throw lastErr;
    };

    const visionP = Promise.all([T.AutoProcessor.from_pretrained(MODEL), loadVision()]);
    let classVecs = await readShippedClasses();
    engine.textSource = classVecs ? "shipped" : null;
    if (!classVecs) {
      classVecs = readCachedClasses();
      if (classVecs) engine.textSource = "cache";
    }
    if (!classVecs) {
      const [tok, textModel] = await Promise.all([
        T.AutoTokenizer.from_pretrained(MODEL),
        T.CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: TEXT_DTYPE, device: "wasm", progress_callback: onProgress }),
      ]);
      const texts = classes.flatMap((c) => c.texts);
      const parts = [];
      let dim = 0;
      for (let i = 0; i < texts.length; i += 64) {
        const inputs = tok(texts.slice(i, i + 64), { padding: true, truncation: true });
        const { text_embeds } = await textModel(inputs);
        dim = text_embeds.dims.at(-1);
        parts.push(toF32(text_embeds));
      }
      const flat = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
      let off = 0;
      for (const p of parts) { flat.set(p, off); off += p.length; }
      classVecs = classEmbeddings(flat, dim, classes);
      writeCachedClasses(classVecs);
      engine.textSource = "computed";
      textModel.dispose?.();
    }
    const [processor, vision] = await visionP;
    return { T, processor, vision, classVecs };
  })();
  enginePromise.catch(() => (enginePromise = null));
  return enginePromise;
}

// ---------- photo in ----------
const drop = $("drop");
$("snap").addEventListener("click", () => $("camera").click());
$("pick").addEventListener("click", () => $("file").click());
for (const id of ["camera", "file"]) {
  $(id).addEventListener("change", (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f) identify(f);
  });
}
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/"));
  if (f) identify(f);
});

function showPhoto(url) {
  $("preview").src = url;
  $("dropEmpty").hidden = true;
  $("dropPhoto").hidden = false;
  if (!$("photoBar")) {
    const bar = document.createElement("div");
    bar.className = "photo-bar";
    bar.id = "photoBar";
    const again = document.createElement("button");
    again.className = "secondary";
    again.type = "button";
    again.textContent = "Try another photo";
    again.addEventListener("click", () => $("file").click());
    const snap = document.createElement("button");
    snap.className = "secondary";
    snap.type = "button";
    snap.textContent = "Take a new one";
    snap.addEventListener("click", () => $("camera").click());
    bar.append(snap, again);
    drop.append(bar);
  }
}

let lastUrl = null;
let busy = false;
async function identify(file) {
  if (busy) return;
  busy = true;
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = URL.createObjectURL(file);
  showPhoto(lastUrl);
  $("result").hidden = true;
  $("scan").hidden = false;
  status("");
  try {
    const { T, processor, vision, classVecs } = await loadEngine();
    progress("Looking at your plant", null);
    const t0 = performance.now();
    const image = await T.RawImage.read(lastUrl);
    const inputs = await processor(image);
    const { image_embeds } = await vision(inputs);
    const scores = scoreImage(toF32(image_embeds), classVecs, classes);
    const ms = performance.now() - t0;
    hideProgress();
    status(`Done in ${(ms / 1000).toFixed(1)} s, right here on your device.`);
    showAnswer(decide(scores), scores, ms);
  } catch (err) {
    console.error(err);
    hideProgress();
    status("Sorry, the model couldn't load or run in this browser. Try again, or use a recent Chrome, Edge, Firefox or Safari.", true);
  } finally {
    $("scan").hidden = true;
    busy = false;
  }
}

// ---------- answer ----------
const pct = (p) => `${Math.round(p * 100)}%`;

function scoresPanel(scores, ms) {
  const panel = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = "What the model saw";
  const bars = document.createElement("div");
  bars.className = "xp-bars";
  const rows = scores.ranked.slice(0, 5).map((r) => ({ label: plantsById.get(r.plantId).name, prob: r.prob, sim: r.sim }));
  if (scores.bestNotPlant) rows.push({ label: `Not a plant (${pct(scores.notPlant)} in all)`, prob: scores.bestNotPlant.prob, sim: scores.bestNotPlant.sim, other: true });
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "xp-bar";
    const name = document.createElement("span");
    name.textContent = r.label;
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    fill.style.width = `${Math.max(1, r.prob * 100)}%`;
    if (r.other) fill.style.opacity = ".45";
    track.append(fill);
    const num = document.createElement("span");
    num.className = "num";
    num.textContent = pct(r.prob);
    num.title = `cosine similarity ${r.sim.toFixed(3)}`;
    row.append(name, track, num);
    bars.append(row);
  }
  const p = document.createElement("p");
  p.textContent =
    `CLIP ${MODEL_KEY === "b16" ? "ViT-B/16" : "ViT-B/32"} on ${engine.device === "webgpu" ? "your GPU (WebGPU)" : "your CPU (WebAssembly)"}, ` +
    `vision weights ${engine.visionDtype}, plant vectors ${{ shipped: "precomputed with the full-precision text encoder", cache: "from this browser's cache", computed: `computed just now (${TEXT_DTYPE} text encoder)` }[engine.textSource]}. ` +
    `${(ms / 1000).toFixed(2)} s for this photo. Hover a percentage for the raw cosine similarity.`;
  panel.append(h, bars, p);
  return panel;
}

function showAnswer(answer, scores, ms) {
  const box = $("result");
  box.replaceChildren();
  box.hidden = false;
  if (answer.kind === "no_plant") {
    const card = document.createElement("article");
    card.className = "card no-plant";
    card.innerHTML = `<p class="big" aria-hidden="true">🤔</p><h3 class="name">That doesn't look like a houseplant</h3>
      <p class="sub">Try again with the plant filling most of the frame and its leaves in focus. If it is a plant, it may not be one of the 38 I know yet.</p>`;
    const panel = scoresPanel(scores, ms);
    panel.className = "xp-only xp-panel scores";
    panel.style.textAlign = "left";
    const why = document.createElement("p");
    why.textContent = `The ${NOT_A_PLANT.length} "not a plant" classes together got ${pct(scores.notPlant)}, more than the best plant (${pct(scores.ranked[0].prob)}), so the app declines to name one.`;
    panel.append(why);
    card.append(panel);
    box.append(card);
    return;
  }
  const { top, alternatives } = answer;
  const verdict = answer.kind === "sure" ? "Looks like" : "My best guess";
  box.append(plantCard(plantsById.get(top.plantId), { verdict, answer, scores, ms }));
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function plantCard(plant, { verdict, answer = null, scores = null, ms = 0 }) {
  const card = $("resultTpl").content.firstElementChild.cloneNode(true);
  const thumb = card.querySelector(".thumb");
  if (lastUrl) thumb.src = lastUrl;
  else thumb.hidden = true;
  card.querySelector(".verdict").textContent = verdict;
  card.querySelector(".name").textContent = plant.name;
  card.querySelector(".latin").textContent = plant.latin;

  const conf = card.querySelector(".confidence");
  if (answer) {
    const p = answer.top.prob;
    conf.classList.toggle("unsure", answer.kind !== "sure");
    card.querySelector(".conf-label").textContent = answer.kind === "sure" ? `${pct(p)} confident` : `${pct(p)}, not sure`;
    requestAnimationFrame(() => (card.querySelector(".conf-fill").style.width = `${p * 100}%`));
    conf.setAttribute("data-explain",
      `**This is a probability, not a promise.** The photo's CLIP vector is compared with every plant's vector by cosine similarity; a softmax (temperature 100) turns the ${classes.length} similarities into probabilities that add up to 100%.

It says "Looks like" only when the top plant has at least 45% and leads the runner-up by 20 points. Otherwise it calls it a best guess and offers the next two.`);
  } else conf.remove();

  const pet = card.querySelector(".pet");
  pet.classList.add(plant.pet_safe ? "safe" : "toxic");
  card.querySelector(".pet-v").textContent = plant.pet_safe ? "Safe for cats and dogs" : "Toxic to cats and dogs";
  card.querySelector(".light").textContent = plant.light;
  card.querySelector(".humidity").textContent = plant.humidity;

  const water = card.querySelector(".water");
  const spotSel = card.querySelector(".spot");
  const waterFact = water.closest(".fact");
  const updateWater = () => {
    const days = intervalDays(plant, spotSel.value, new Date(), southern);
    water.textContent = `Check every ${days} days`;
    const sf = seasonFactor(new Date(), southern);
    waterFact.setAttribute("data-explain",
      `**${plant.water_days} days** is this plant's typical gap between checks. It's multiplied by **${SPOT_FACTOR[spotSel.value]}** for a ${spotSel.value === "low" ? "dim" : spotSel.value} spot${sf !== 1 ? ` and **${sf}** for winter` : ""}, then rounded: ${days} days.

Change the spot below and this updates.`);
  };
  updateWater();
  spotSel.addEventListener("change", updateWater);

  card.querySelector(".tip").textContent = plant.tip;
  card.querySelector(".add").addEventListener("click", (e) => {
    addToShelf(plant.id, spotSel.value);
    e.target.textContent = "On your shelf ✓";
    e.target.disabled = true;
    toast(`${plant.name} added to your shelf`);
  });

  const alts = card.querySelector(".alts");
  if (answer?.alternatives?.length) {
    alts.append(answer.kind === "sure" ? "Not it? It could also be" : "It could also be");
    const list = document.createElement("div");
    list.className = "alt-list";
    for (const a of answer.alternatives) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "alt";
      const name = document.createElement("span");
      name.textContent = plantsById.get(a.plantId).name;
      const small = document.createElement("small");
      small.textContent = pct(a.prob);
      b.append(name, small);
      b.addEventListener("click", () => {
        $("result").replaceChildren(plantCard(plantsById.get(a.plantId), { verdict: "You picked" }));
      });
      list.append(b);
    }
    alts.append(list);
  }

  const panel = card.querySelector(".scores");
  if (scores) panel.replaceChildren(...scoresPanel(scores, ms).childNodes);
  else panel.remove();
  return card;
}

function toast(text) {
  document.querySelector(".toast")?.remove();
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = text;
  document.body.append(t);
  setTimeout(() => t.remove(), 2200);
}

// ---------- shelf ----------
const readShelf = () => { try { return JSON.parse(localStorage.getItem(SHELF_KEY)) ?? []; } catch { return []; } };
const writeShelf = (items) => localStorage.setItem(SHELF_KEY, JSON.stringify(items));
const today = () => formatDay(new Date());

function addToShelf(plantId, spot) {
  const items = readShelf();
  items.push({ key: crypto.randomUUID?.() ?? String(Date.now()), plantId, spot, lastWatered: today() });
  writeShelf(items);
  renderShelf();
}

function renderShelf() {
  const box = $("shelf");
  box.replaceChildren();
  const rows = schedule(readShelf(), plantsById, new Date(), southern);
  $("shelfCount").textContent = rows.length ? String(rows.length) : "";
  if (!rows.length) {
    box.innerHTML = `<div class="empty-shelf"><p class="big" aria-hidden="true">🪴</p>Your shelf is empty. Identify a plant and add it, and I'll tell you when to check its soil.</div>`;
    return;
  }
  for (const r of rows) {
    const p = plantsById.get(r.plantId);
    const interval = intervalDays(p, r.spot, new Date(), southern);
    const el = document.createElement("div");
    el.className = "item" + (r.inDays <= 0 ? " due" : "");
    const ring = document.createElement("div");
    ring.className = "ring";
    ring.style.setProperty("--p", String(Math.round(100 * Math.min(1, Math.max(0, (interval - r.inDays) / interval)))));
    ring.title = r.inDays <= 0 ? "Due" : `${r.inDays} of ${interval} days left`;
    const ringNum = document.createElement("span");
    ringNum.textContent = r.inDays <= 0 ? "💧" : `${r.inDays}d`;
    ring.append(ringNum);

    const what = document.createElement("div");
    what.className = "what";
    const name = document.createElement("strong");
    name.textContent = p.name;
    const when = document.createElement("div");
    when.className = "when";
    const whenText = r.inDays < 0 ? `Check now, ${-r.inDays} day${r.inDays === -1 ? "" : "s"} late` : r.inDays === 0 ? "Check today" :
      r.inDays === 1 ? "Check tomorrow" : `Check in ${r.inDays} days`;
    when.textContent = `${whenText} · ${r.spot === "low" ? "dim" : r.spot} spot`;
    what.append(name, when);
    if (!p.pet_safe) {
      const warn = document.createElement("div");
      warn.className = "warn";
      warn.textContent = "Keep away from pets";
      what.append(warn);
    }

    const actions = document.createElement("div");
    actions.className = "item-actions";
    const water = document.createElement("button");
    water.className = "water";
    water.type = "button";
    water.textContent = "Watered";
    water.addEventListener("click", () => {
      writeShelf(readShelf().map((it) => (it.key === r.key ? { ...it, lastWatered: today() } : it)));
      renderShelf();
      toast(`Noted. Next check for ${p.name} in ${interval} days`);
    });
    const remove = document.createElement("button");
    remove.className = "icon";
    remove.type = "button";
    remove.textContent = "✕";
    remove.title = "Remove";
    remove.setAttribute("aria-label", `Remove ${p.name}`);
    remove.addEventListener("click", () => {
      writeShelf(readShelf().filter((it) => it.key !== r.key));
      renderShelf();
    });
    actions.append(water, remove);
    el.append(ring, what, actions);
    box.append(el);
  }
}

const manual = $("manualPlant");
for (const p of [...plants].sort((a, b) => a.name.localeCompare(b.name))) manual.append(new Option(p.name, p.id));
$("manualAdd").addEventListener("click", () => {
  addToShelf(manual.value, $("manualSpot").value);
  toast(`${plantsById.get(manual.value).name} added to your shelf`);
});
renderShelf();

// Maintenance: ?export=1 prints this browser's computed plant vectors so they can be shipped.
if (params.get("export") === "1") {
  const pre = document.createElement("pre");
  pre.id = "export";
  pre.style.cssText = "white-space:pre-wrap;word-break:break-all;font-size:11px";
  const vecs = readCachedClasses();
  if (vecs) {
    const json = exportShipped(vecs);
    pre.textContent = `fnv ${hashText(json)} len ${json.length}\n` + json.match(/.{1,100}/g).join("\n");
  } else pre.textContent = "No computed vectors in this browser yet. Identify a photo first.";
  document.body.append(pre);
}
