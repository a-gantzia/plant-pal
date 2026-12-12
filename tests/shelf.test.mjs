import test from "node:test";
import assert from "node:assert/strict";
import { intervalDays, seasonFactor, nextCheck, schedule, formatDay, parseDay } from "../site/shelf.js";

const fern = { id: "fern", water_days: 4 };
const snake = { id: "snake", water_days: 18 };
const byId = new Map([[fern.id, fern], [snake.id, snake]]);

test("dates round-trip", () => {
  assert.equal(formatDay(parseDay("2026-03-09")), "2026-03-09");
});

test("winter stretches the interval in the north, summer in the south", () => {
  assert.equal(seasonFactor(new Date(2026, 0, 10)), 1.3);
  assert.equal(seasonFactor(new Date(2026, 6, 10)), 1);
  assert.equal(seasonFactor(new Date(2026, 6, 10), true), 1.3);
});

test("bright spots dry faster than dim ones", () => {
  const june = new Date(2026, 5, 1);
  assert.ok(intervalDays(snake, "bright", june) < intervalDays(snake, "medium", june));
  assert.ok(intervalDays(snake, "medium", june) < intervalDays(snake, "low", june));
  assert.equal(intervalDays({ water_days: 1 }, "bright", june), 1);
});

test("next check adds the interval to the last watering", () => {
  assert.equal(formatDay(nextCheck({ lastWatered: "2026-06-01", spot: "medium" }, fern)), "2026-06-05");
});

test("schedule puts the thirstiest first and drops unknown plants", () => {
  const items = [
    { key: 1, plantId: "snake", spot: "medium", lastWatered: "2026-06-01" },
    { key: 2, plantId: "fern", spot: "medium", lastWatered: "2026-06-01" },
    { key: 3, plantId: "gone", spot: "medium", lastWatered: "2026-06-01" },
  ];
  const rows = schedule(items, byId, new Date(2026, 5, 6));
  assert.deepEqual(rows.map((r) => r.plantId), ["fern", "snake"]);
  assert.equal(rows[0].inDays, -1);
  assert.equal(rows[1].inDays, 13);
});
