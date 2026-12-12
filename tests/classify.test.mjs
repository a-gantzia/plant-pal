import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildCandidates, aggregate, decide, NOT_A_PLANT } from "../site/classify.js";

const plants = JSON.parse(readFileSync(new URL("../site/plants.json", import.meta.url)));

test("care data is complete and ids are unique", () => {
  const ids = new Set();
  for (const p of plants) {
    assert.ok(!ids.has(p.id), `duplicate id ${p.id}`);
    ids.add(p.id);
    for (const k of ["name", "latin", "light", "humidity", "tip"]) assert.ok(p[k], `${p.id} missing ${k}`);
    assert.ok(p.labels.length >= 2, `${p.id} needs at least two descriptions`);
    assert.equal(typeof p.pet_safe, "boolean");
    assert.ok(p.water_days >= 1 && p.water_days <= 30);
  }
});

test("every description is unique so scores map back to one plant", () => {
  const texts = buildCandidates(plants).map((c) => c.text);
  assert.equal(new Set(texts).size, texts.length);
  assert.equal(texts.length, plants.reduce((n, p) => n + p.labels.length, 0) + NOT_A_PLANT.length);
});

const toy = [
  { id: "a", labels: ["a1", "a2"] },
  { id: "b", labels: ["b1", "b2"] },
  { id: "c", labels: ["c1", "c2"] },
];
const cands = buildCandidates(toy);
const scoresFrom = (m) => cands.map((c) => ({ label: c.text, score: m[c.text] ?? 0 }));

test("aggregate sums each plant's descriptions", () => {
  const { ranked, notPlant } = aggregate(scoresFrom({ a1: 0.2, a2: 0.3, b1: 0.4, [NOT_A_PLANT[0]]: 0.1 }), cands);
  assert.equal(ranked[0].plantId, "a");
  assert.ok(Math.abs(ranked[0].prob - 0.5) < 1e-9);
  assert.ok(Math.abs(notPlant - 0.1) < 1e-9);
});

test("a clear winner is 'sure'", () => {
  const d = decide(aggregate(scoresFrom({ a1: 0.5, a2: 0.2, b1: 0.1, c1: 0.1 }), cands));
  assert.equal(d.kind, "sure");
  assert.equal(d.top.plantId, "a");
  assert.deepEqual(d.alternatives.map((x) => x.plantId), ["b", "c"]);
});

test("a close call is 'unsure'", () => {
  assert.equal(decide(aggregate(scoresFrom({ a1: 0.4, b1: 0.35, c1: 0.25 }), cands)).kind, "unsure");
});

test("mostly not-a-plant says so", () => {
  const m = Object.fromEntries(NOT_A_PLANT.map((t) => [t, 0.1]));
  assert.equal(decide(aggregate(scoresFrom({ ...m, a1: 0.3 }), cands)).kind, "no_plant");
});
