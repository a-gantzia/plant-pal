import { buildCandidates, aggregate, decide } from "./classify.js";
import { schedule, formatDay } from "./shelf.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL = "Xenova/clip-vit-base-patch32";
const TEMPLATE = "a photo of {}";
const SHELF_KEY = "plantpal.shelf.v1";

const $ = (id) => document.getElementById(id);
const plants = await (await fetch("plants.json")).json();
const plantsById = new Map(plants.map((p) => [p.id, p]));
const candidates = buildCandidates(plants);

// ---------- model ----------
let classifierPromise = null;
function loadClassifier() {
  if (classifierPromise) return classifierPromise;
  classifierPromise = (async () => {
    status("Loading the vision model (about 150 MB the first time, then cached)…");
    const { pipeline, env } = await import(TRANSFORMERS);
    env.allowLocalModels = false;
    const files = {};
    return pipeline("zero-shot-image-classification", MODEL, {
      progress_callback: (e) => {
        if (e.status !== "progress" || !e.total) return;
        files[e.file] = [e.loaded, e.total];
        const [loaded, total] = Object.values(files).reduce((a, [l, t]) => [a[0] + l, a[1] + t], [0, 0]);
        status(`Loading the vision model… ${Math.round((100 * loaded) / total)}% of ${(total / 1e6).toFixed(0)} MB`);
      },
    });
  })();
  classifierPromise.catch(() => (classifierPromise = null));
  return classifierPromise;
}

// ---------- photo in ----------
const drop = $("drop");
$("pick").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => e.target.files[0] && identify(e.target.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/"));
  if (f) identify(f);
});

let lastUrl = null;
async function identify(file) {
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = URL.createObjectURL(file);
  const img = $("preview");
  img.src = lastUrl;
  img.hidden = false;
  drop.classList.add("has-image");
  $("pick").textContent = "Try another photo";
  $("result").hidden = true;
  try {
    const classify = await loadClassifier();
    status("Looking at your plant…");
    const t0 = performance.now();
    const scores = await classify(lastUrl, candidates.map((c) => c.text), { hypothesis_template: TEMPLATE });
    const answer = decide(aggregate(scores, candidates));
    status(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s, on your device.`);
    showAnswer(answer);
  } catch (err) {
    console.error(err);
    status("Sorry, the model couldn't load or run in this browser. Try again, or use a recent Chrome, Edge, Firefox or Safari.");
  }
}

// ---------- answer ----------
function showAnswer(answer) {
  const box = $("result");
  box.replaceChildren();
  box.hidden = false;
  if (answer.kind === "no_plant") {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<p class="verdict">Hmm.</p><h3 class="name">That doesn't look like a houseplant</h3>
      <p class="tip">Try a photo with the plant filling most of the frame and its leaves in focus. If it is a plant, it may not be one of the 38 I know yet.</p>`;
    box.append(card);
    return;
  }
  const { top, alternatives } = answer;
  const verdict = answer.kind === "sure"
    ? `Looks like this (${pct(top.prob)} sure)`
    : `My best guess (${pct(top.prob)}), but it could be one of the others below`;
  box.append(plantCard(plantsById.get(top.plantId), verdict, alternatives));
}

function plantCard(plant, verdict, alternatives = []) {
  const card = $("resultTpl").content.firstElementChild.cloneNode(true);
  card.querySelector(".verdict").textContent = verdict;
  card.querySelector(".name").textContent = plant.name;
  card.querySelector(".latin").textContent = plant.latin;
  const pet = card.querySelector(".pet");
  pet.textContent = plant.pet_safe ? "Pet safe" : "Not pet safe";
  pet.classList.add(plant.pet_safe ? "safe" : "toxic");
  card.querySelector(".light").textContent = plant.light;
  card.querySelector(".water").textContent = `Check about every ${plant.water_days} days`;
  card.querySelector(".humidity").textContent = plant.humidity;
  card.querySelector(".tip").textContent = plant.tip;
  card.querySelector(".add").addEventListener("click", (e) => {
    addToShelf(plant.id, card.querySelector(".spot").value);
    e.target.textContent = "Added ✓";
    e.target.disabled = true;
  });
  if (alternatives.length) {
    const alts = card.querySelector(".alts");
    alts.append("Not it? It might be ");
    for (const a of alternatives) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = `${plantsById.get(a.plantId).name} (${pct(a.prob)})`;
      b.addEventListener("click", () => {
        $("result").replaceChildren(plantCard(plantsById.get(a.plantId), "You picked"));
      });
      alts.append(b);
    }
  }
  return card;
}

const pct = (p) => `${Math.round(p * 100)}%`;
function status(text) { $("status").textContent = text; }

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
  const rows = schedule(readShelf(), plantsById, new Date());
  if (!rows.length) {
    box.innerHTML = `<p class="empty">Nothing here yet. Identify a plant and add it.</p>`;
    return;
  }
  for (const r of rows) {
    const p = plantsById.get(r.plantId);
    const el = document.createElement("div");
    el.className = "item" + (r.inDays <= 0 ? " due" : "");
    const when = r.inDays < 0 ? `Check now (${-r.inDays} days overdue)` : r.inDays === 0 ? "Check today" :
      r.inDays === 1 ? "Check tomorrow" : `Check in ${r.inDays} days`;
    el.innerHTML = `<span>🪴</span><div class="what"><strong></strong><div class="when"></div></div>`;
    el.querySelector("strong").textContent = `${p.name}${p.pet_safe ? "" : " · keep from pets"}`;
    el.querySelector(".when").textContent = `${when} · ${r.spot === "low" ? "dim" : r.spot} spot`;
    const water = document.createElement("button");
    water.textContent = "Watered today";
    water.addEventListener("click", () => {
      writeShelf(readShelf().map((it) => (it.key === r.key ? { ...it, lastWatered: today() } : it)));
      renderShelf();
    });
    const remove = document.createElement("button");
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove ${p.name}`);
    remove.addEventListener("click", () => {
      writeShelf(readShelf().filter((it) => it.key !== r.key));
      renderShelf();
    });
    el.append(water, remove);
    box.append(el);
  }
}

const manual = $("manualPlant");
for (const p of [...plants].sort((a, b) => a.name.localeCompare(b.name))) {
  manual.append(new Option(p.name, p.id));
}
$("manualAdd").addEventListener("click", () => addToShelf(manual.value, "medium"));
renderShelf();
