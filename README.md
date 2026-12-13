# Plant Pal 🪴

**Live app: https://a-gantzia.github.io/plant-pal/**

Snap a photo of a houseplant. A vision-language model running **in your browser** names it, then tells you how much light and water it wants and whether it's safe for your cat. Add it to your shelf and the page tells you which plants to check today.

No server, no account, no upload: the photo never leaves your device.

## How it works

```mermaid
flowchart LR
  P[Your photo] --> V[CLIP ViT-B/16 vision encoder<br/>fp16, in the browser]
  D[38 plants x 2-3 descriptions x 3 phrasings<br/>+ 7 'not a plant' classes] --> T[CLIP text encoder, fp32<br/>run once, offline]
  T --> K[45 class vectors<br/>shipped as classvecs.json]
  V --> S[Cosine similarity + softmax]
  K --> S
  S --> R{Decide}
  R -->|clear winner| Y[Care card]
  R -->|close call| U[Best guess + runners-up]
  R -->|not-a-plant wins| N[Ask for a better photo]
  Y --> W[Shelf: watering plan]
```

1. **Zero-shot image classification.** [CLIP](https://arxiv.org/abs/2103.00020) embeds images and text in the same space, so it can match a photo against plant descriptions it was never fine-tuned on. The ViT-B/16 vision encoder (16-bit weights, about 170 MB) runs client-side through [transformers.js](https://github.com/huggingface/transformers.js), on WebGPU where the browser has it, and is cached after the first visit.
2. **Prompt ensembling.** Each plant has two or three descriptions ("a snake plant with tall upright sword-shaped leaves", "a sansevieria"), each written in three phrasings ("a photo of {}.", "a close-up photo of {}.", "a photo of {}, a houseplant."). A class vector is the normalised mean of its prompt vectors.
3. **Precomputed text side.** The class vectors come from the full-precision text encoder and ship with the page as `classvecs.json` (one signed byte per number plus a per-class scale, 31 KB). An 8-bit text encoder was tried first and confused monstera with snake plant; full precision fixed it. Visitors never download the text model.
4. **Abstaining.** Seven "not a plant" classes (a selfie, a pet, food, a bouquet, an outdoor tree…) soak up probability for photos that aren't houseplants. If they outweigh the best plant, the app says so instead of guessing. If the top plant is under 45%, or leads by less than 20 points, it shows a best guess with the runners-up one tap away.
5. **Watering plan.** Each plant has a typical check interval. The shelf stretches it by 25% for a dim spot, shortens it by 15% for a bright one, and stretches it by 30% in the darker months, then sorts your plants thirstiest first. It's a reminder to feel the soil, not an order to water.

**See the model at work:** turn on *Under the hood* in the page footer (or add `?how=1` to the address). Info marks explain each step, and every result shows the top-5 scores. Regular visitors never see it.

## Run it locally

```bash
python -m http.server -d site 8000   # then open http://localhost:8000
npm ci && npm run lint               # ESLint
npm test                             # 12 tests: class vectors, decision logic, care data, schedule
```

## Project layout

| Path | What it is |
| --- | --- |
| `site/classify.js` | Prompt ensembling, class vectors, scoring and the sure / unsure / not-a-plant decision |
| `site/classvecs.json` | Precomputed class vectors from the full-precision text encoder |
| `site/explain.js` | The hidden *Under the hood* mode: footer switch, info marks and tooltips |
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

MIT. CLIP weights are released by OpenAI under the MIT licence; the ONNX conversion is from the Xenova/clip-vit-base-patch16 repository on Hugging Face.
