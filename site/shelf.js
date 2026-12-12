// "My shelf": the plants you own and when each one next needs a check.
// Pure date maths so it can be tested; storage lives in app.js.

const DAY = 24 * 60 * 60 * 1000;

// A brighter spot dries soil faster, a dim one slower.
export const SPOT_FACTOR = { bright: 0.85, medium: 1, low: 1.25 };

// Plants drink less in the darker months. Northern-hemisphere months by
// default; flip for the south.
export function seasonFactor(date, southern = false) {
  const m = date.getMonth(); // 0 = January
  const winter = southern ? m >= 5 && m <= 7 : m === 10 || m === 11 || m <= 1;
  return winter ? 1.3 : 1;
}

export function parseDay(s) {
  const [y, m, d] = s.split("-").map(Number);
  return new Date(y, m - 1, d);
}

export function formatDay(date) {
  const p = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${p(date.getMonth() + 1)}-${p(date.getDate())}`;
}

export function intervalDays(plant, spot, date, southern = false) {
  const f = (SPOT_FACTOR[spot] ?? 1) * seasonFactor(date, southern);
  return Math.max(1, Math.round(plant.water_days * f));
}

export function nextCheck(item, plant, southern = false) {
  const last = parseDay(item.lastWatered);
  const days = intervalDays(plant, item.spot, last, southern);
  return new Date(last.getTime() + days * DAY);
}

// Days from today until the next check; 0 or less means due now.
export function daysUntil(date, today) {
  const a = new Date(date.getFullYear(), date.getMonth(), date.getDate());
  const b = new Date(today.getFullYear(), today.getMonth(), today.getDate());
  return Math.round((a - b) / DAY);
}

// Shelf items sorted with the thirstiest first.
export function schedule(items, plantsById, today, southern = false) {
  return items
    .filter((it) => plantsById.has(it.plantId))
    .map((it) => {
      const next = nextCheck(it, plantsById.get(it.plantId), southern);
      return { ...it, next: formatDay(next), inDays: daysUntil(next, today) };
    })
    .sort((a, b) => a.inDays - b.inDays);
}
