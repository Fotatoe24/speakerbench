# SpeakerBench

Real vs. fake voice detection model comparison dashboard (CNN / RNN / BiLSTM / Hybrid,
with & without emotion features).

## Deploy to Vercel (easiest)

1. Unzip this folder.
2. Push it to a GitHub repo (or use the Vercel CLI without git — see below).
3. Go to https://vercel.com/new, import the repo, click Deploy.
   Vercel auto-detects Vite — no config needed.

**No GitHub? Use the CLI instead:**
```bash
npm install -g vercel
cd speakerbench-app
npm install
vercel
```
Follow the prompts — it'll give you a live URL in under a minute.

## Deploy to Netlify (alternative, no CLI needed)

```bash
npm install
npm run build
```
This creates a `dist/` folder. Go to https://app.netlify.com/drop and drag
the `dist` folder in. You get a live URL immediately, free.

## Run locally first (optional but recommended)

```bash
npm install
npm run dev
```
Opens at http://localhost:5173

## Notes

- Data (samples, model names, predictions) is saved in the browser's
  localStorage — it's per-browser, not shared between visitors. If you want
  multiple people (e.g. your panel) to see the same data, you'd need a real
  backend/database instead — not necessary just to demo or use it yourself.
- Recorded audio itself is not saved between page reloads (same as the
  Claude.ai version) — only labels, predictions, and metrics persist.
