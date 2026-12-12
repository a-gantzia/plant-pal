# Plant Pal 🪴

**Live app: https://a-gantzia.github.io/plant-pal/**

Snap a photo of a houseplant. A vision-language model running **in your browser** names it, then tells you how much light and water it wants and whether it's safe for your cat. Add it to your shelf and the page tells you which plants to check today.

No server, no account, no upload: the photo never leaves your device.

## How it works

```mermaid
flowchart LR
  P[Your photo] --> C[CLIP ViT-B/32<br/>in the browser]
  D[38 plants x 2 descriptions<br/>+ 7 'not a plant' descriptions] --> C
  C --> S[Softmax over 83 candidates]
  S --> A[Sum per plant]
  A --> R{Decide}
  R -->|clear winner| Y[Care card]
  R -->|close call| U[Best guess + runners-up]
  R -->|not-a-plant wins| N[Ask for a better photo]
  Y --> W[Shelf: watering plan]
```

1. **Zero-shot image classification.** [CLIP](https://arxiv.org/abs/2103.00020) embeds images and text in the same space, so it can match a photo against plant descriptions it was never fine-tuned on. The quantised ONNX model runs client-side through [transformers.js](https://github.com/huggingface/transformers.js) and is cached after the first visit.
2. **Label ensembling.** Each plant has two descriptions ("a snake plant with tall upright sword-shaped leaves", "a sansevieria"). A plant's probability is the sum over its descriptions, which is steadier than relying on a single prompt.
3. **Abstaining.** Seven "not a plant" descriptions (a selfie, a pet, food, a bouquet, an outdoor tree…) soak up probability for photos that aren't houseplants. If they outweigh the best plant, the app says so instead of guessing. If the top two plants are within 15 points, or the top one is under 35%, it shows a best guess with the runners-up one tap away.
4. **Watering plan.** Each plant has a typical check interval. The shelf stretches it by 25% for a dim spot, shortens it by 15% for a bright one, and stretches it by 30% in the darker months, then sorts your plants thirstiest first. It's a reminder to feel the soil, not an order to water.

## Run it locally

```bash
python -m http.server -d site 8000   # then open http://localhost:8000
node --test tests/*.test.mjs         # 11 tests: decision logic, care data, schedule
```

## Project layout

| Path | What it is |
| --- | --- |
| `site/classify.js` | Candidate building, per-plant aggregation and the sure / unsure / not-a-plant decision |
| `site/shelf.js` | Watering interval and schedule maths |
| `site/plants.json` | Care data for 38 common houseplants |
| `site/app.js` | Page logic: loads the model, handles photos, renders the shelf (localStorage) |
| `tests/` | Node test runner suites, run in CI on every push |
| `.github/workflows/ci.yml` | Tests, then deploys `site/` to GitHub Pages |

## Limits

- It knows 38 common houseplants. Anything else should land in "not sure" or "not a plant", but CLIP can be confidently wrong on look-alikes (a pothos and a heartleaf philodendron, for one).
- Care intervals are rules of thumb. Pots, soil and climate matter more than any table.
- Pet safety follows the ASPCA's toxic and non-toxic plant list. If a pet ate a plant, call your vet.

## Licence

MIT. CLIP weights are released by OpenAI under the MIT licence; the ONNX conversion is from the Xenova/clip-vit-base-patch32 repository on Hugging Face.
