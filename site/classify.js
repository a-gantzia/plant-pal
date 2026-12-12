// Pure helpers for zero-shot plant ID with CLIP embeddings.
// No browser APIs here, so Node's test runner can check them.
//
// How it works: every class (each houseplant, and each kind of "not a plant") is described by a few
// sentences. CLIP's text encoder turns each sentence into a vector; a class is the normalised average
// of its sentence vectors (prompt ensembling, as in the CLIP paper). The photo becomes a vector too,
// and the class whose vector points the same way wins. A softmax over cosine similarities x 100
// (CLIP's learned temperature) turns that into probabilities.

// Things people point a phone at that are not houseplants. If these win, the app says so instead of
// forcing a plant name.
export const NOT_A_PLANT = [
  "a person or a selfie",
  "a cat or a dog",
  "a plate of food",
  "a room with furniture and no plants",
  "a screenshot or a page of text",
  "a bouquet of cut flowers in a vase",
  "a tree or garden outdoors",
];

// Each description is dropped into a few phrasings and the results averaged.
export const TEMPLATES = ["a photo of {}.", "a close-up photo of {}.", "a photo of {}, a houseplant."];
const NOT_PLANT_TEMPLATES = ["a photo of {}.", "a close-up photo of {}."];

// classes: [{ plantId | null, label, texts: [...] }]. Texts are unique across classes.
export function buildClasses(plants) {
  const classes = plants.map((p) => ({
    plantId: p.id,
    label: p.name,
    texts: p.labels.flatMap((l) => TEMPLATES.map((t) => t.replace("{}", l))),
  }));
  for (const l of NOT_A_PLANT) {
    classes.push({ plantId: null, label: l, texts: NOT_PLANT_TEMPLATES.map((t) => t.replace("{}", l)) });
  }
  return classes;
}

export function normalize(v) {
  let s = 0;
  for (const x of v) s += x * x;
  const n = Math.sqrt(s) || 1;
  return Float32Array.from(v, (x) => x / n);
}

// textEmbeds: Float32Array of shape [allTexts, dim] in the order buildClasses lists the texts.
// Returns one unit vector per class.
export function classEmbeddings(textEmbeds, dim, classes) {
  const out = [];
  let row = 0;
  for (const c of classes) {
    const sum = new Float32Array(dim);
    for (let k = 0; k < c.texts.length; k++, row++) {
      const v = normalize(textEmbeds.subarray(row * dim, (row + 1) * dim));
      for (let d = 0; d < dim; d++) sum[d] += v[d];
    }
    out.push(normalize(sum));
  }
  return out;
}

// Cosine similarity of the photo to every class, then a softmax with CLIP's temperature.
// Returns plants ranked by probability, the total probability of "not a plant", and the raw
// similarities so the page can show them.
export function scoreImage(imageEmbed, classEmbeds, classes, scale = 100) {
  const img = normalize(imageEmbed);
  const sims = classEmbeds.map((c) => {
    let s = 0;
    for (let d = 0; d < img.length; d++) s += img[d] * c[d];
    return s;
  });
  const max = Math.max(...sims);
  const exps = sims.map((s) => Math.exp(scale * (s - max)));
  const z = exps.reduce((a, b) => a + b, 0);
  const ranked = [];
  let notPlant = 0;
  let bestNotPlant = null;
  classes.forEach((c, i) => {
    const prob = exps[i] / z;
    if (c.plantId === null) {
      notPlant += prob;
      if (!bestNotPlant || prob > bestNotPlant.prob) bestNotPlant = { label: c.label, prob, sim: sims[i] };
    } else ranked.push({ plantId: c.plantId, prob, sim: sims[i] });
  });
  ranked.sort((a, b) => b.prob - a.prob);
  return { ranked, notPlant, bestNotPlant };
}

// Turn the scores into one of three answers:
//   "sure"     the top plant clearly wins
//   "unsure"   a plant is likely but the top few are close
//   "no_plant" most of the probability says this is not a houseplant
export function decide({ ranked, notPlant }, { minTop = 0.45, minMargin = 0.2 } = {}) {
  const top = ranked[0];
  if (!top || notPlant > top.prob) return { kind: "no_plant", notPlant };
  const second = ranked[1]?.prob ?? 0;
  const kind = top.prob >= minTop && top.prob - second >= minMargin ? "sure" : "unsure";
  return { kind, top, alternatives: ranked.slice(1, 3) };
}
