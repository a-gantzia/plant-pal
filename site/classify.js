// Pure helpers for turning CLIP zero-shot scores into a plant answer.
// No browser APIs here, so Node's test runner can check them.

// Things people point a phone at that are not houseplants. If one of these
// wins, the app says so instead of forcing a plant name.
export const NOT_A_PLANT = [
  "a person or a selfie",
  "a cat or a dog",
  "a plate of food",
  "a room with furniture and no plants",
  "a screenshot or a page of text",
  "a bouquet of cut flowers in a vase",
  "a tree or garden outdoors",
];

// Every plant has a few descriptions. CLIP sees one candidate per
// description; the plant's probability is the sum over its descriptions.
export function buildCandidates(plants) {
  const candidates = [];
  for (const p of plants) {
    for (const text of p.labels) candidates.push({ text, plantId: p.id });
  }
  for (const text of NOT_A_PLANT) candidates.push({ text, plantId: null });
  return candidates;
}

// scores: [{label, score}] from the pipeline (softmax over all candidates).
// Returns plants ranked by summed probability, and the mass on "not a plant".
export function aggregate(scores, candidates) {
  const byText = new Map(candidates.map((c) => [c.text, c.plantId]));
  const totals = new Map();
  let notPlant = 0;
  for (const { label, score } of scores) {
    if (!byText.has(label)) continue;
    const id = byText.get(label);
    if (id === null) notPlant += score;
    else totals.set(id, (totals.get(id) ?? 0) + score);
  }
  const ranked = [...totals.entries()]
    .map(([plantId, prob]) => ({ plantId, prob }))
    .sort((a, b) => b.prob - a.prob);
  return { ranked, notPlant };
}

// Turn the aggregate into one of three answers:
//   "sure"     the top plant clearly wins
//   "unsure"   a plant is likely but the top few are close
//   "no_plant" most of the probability says this is not a houseplant
export function decide({ ranked, notPlant }, { minTop = 0.35, minMargin = 0.15 } = {}) {
  const top = ranked[0];
  if (!top || notPlant > top.prob) return { kind: "no_plant", notPlant };
  const second = ranked[1]?.prob ?? 0;
  const kind = top.prob >= minTop && top.prob - second >= minMargin ? "sure" : "unsure";
  return { kind, top, alternatives: ranked.slice(1, 3) };
}
