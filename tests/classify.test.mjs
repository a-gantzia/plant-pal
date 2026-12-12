import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildClasses, classEmbeddings, scoreImage, decide, normalize, NOT_A_PLANT, TEMPLATES } from "../site/classify.js";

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

test("one class per plant plus one per not-a-plant kind, and every prompt is unique", () => {
  const classes = buildClasses(plants);
  assert.equal(classes.length, plants.length + NOT_A_PLANT.length);
  const texts = classes.flatMap((c) => c.texts);
  assert.equal(new Set(texts).size, texts.length);
  assert.equal(classes[0].texts.length, plants[0].labels.length * TEMPLATES.length);
});

// Toy 3-d embeddings: class a points along x, b along y, the not-a-plant class along z.
const toyPlants = [{ id: "a", name: "A", labels: ["a"] }, { id: "b", name: "B", labels: ["b"] }];
const classes = buildClasses(toyPlants).slice(0, 3);
const embeds = classEmbeddings(
  Float32Array.from([
    ...[1, 0, 0], ...[2, 0.1, 0], ...[1, -0.1, 0], // a: three templates
    ...[0, 1, 0], ...[0, 3, 0], ...[0.1, 1, 0], // b
    ...[0, 0, 1], ...[0, 0, 2], // not a plant: two templates
  ]),
  3,
  classes
);

test("class vectors are unit-length averages of their prompts", () => {
  for (const e of embeds) assert.ok(Math.abs(Math.hypot(...e) - 1) < 1e-6);
  assert.ok(embeds[0][0] > 0.99 && embeds[1][1] > 0.99 && embeds[2][2] > 0.99);
});

test("a photo close to one class is 'sure'", () => {
  const s = scoreImage(Float32Array.from([0.9, 0.1, 0.05]), embeds, classes);
  assert.equal(s.ranked[0].plantId, "a");
  assert.ok(Math.abs(s.ranked.reduce((t, r) => t + r.prob, 0) + s.notPlant - 1) < 1e-6);
  assert.equal(decide(s).kind, "sure");
});

test("a photo between two plants is 'unsure'", () => {
  const mid = Float32Array.from(embeds[0], (x, d) => x + embeds[1][d]);
  const s = scoreImage(mid, embeds, classes);
  assert.equal(decide(s).kind, "unsure");
});

test("a photo of something else says so", () => {
  const s = scoreImage(Float32Array.from([0.1, 0.1, 1]), embeds, classes);
  assert.equal(decide(s).kind, "no_plant");
  assert.equal(s.bestNotPlant.label, classes[2].label);
});

test("normalize handles a zero vector", () => {
  assert.deepEqual([...normalize([0, 0])], [0, 0]);
});
