# Sketch-edit demo

A public page where anyone draws marks on a poster and Muse Glimmer 30B with the sketch adapter carries them out
(`app.py`: the page, the API and the GPU server on Modal; `index.html`: the page; `pack.py`: the posters).

Live: https://duy-le--halo-sketch-demo.us-east.modal.run (Modal workspace `duy-le`, the Halo Modal credits).

## Deploy and check

```bash
python -m competition.sketch.demo.pack --episodes competition/sketch/data/v4/eval-v4.jsonl --count 30 \
  --out competition/sketch/data/demo/designs.json.gz            # once: 30 test posters with their layers (git-ignored)
MODAL_PROFILE=duy-le uvx modal deploy competition/sketch/demo/app.py
python -m competition.sketch.demo.smoke                         # waits out the cold start; exits 1 if no edit
```

- **The GPU image** comes from `infra/modal_images.py`. Halo's vLLM image needs two changes to start under Modal;
  building it there keeps every app's fix in one place.
- **Cold start.** Every deploy replaces the GPU container. The GPU server scales to zero 10 minutes after its last
  request. The first request after that waits about 3.5 to 5 minutes; after that an edit takes about 6 s. The page
  calls `/api/warm` when a visitor starts drawing.
- **Long requests.** Modal answers a request still running after 150 s with a 303 redirect to its result. Browsers
  and urllib follow it. With curl use `curl -sL --data @body.json -H 'Content-Type: application/json' …/api/edit`;
  with `-X POST` curl re-sends the POST to the result URL and gets a 400.
- **Logs.** `modal app logs halo-sketch-demo` shows only build output once the app is deployed. To read the
  containers' logs, find the container ids with `MODAL_PROFILE=duy-le uvx modal container list --json`, then run
  `MODAL_PROFILE=duy-le uvx modal container logs <id>`.
- **Cost.** One H100 at a time, only while it runs, about $4 an hour. There is also a per-visitor limit
  (`EDITS_PER_HOUR`). To stop the app, run `MODAL_PROFILE=duy-le uvx modal app stop halo-sketch-demo`.

## API

`POST /api/edit` takes `{"design": id, "strokes": [...], "shown_width": px}`, with strokes in Research Crafter's
sketch format (`{pen, width, points: [[x, y, ms, pressure], …]}` in the shown image's pixels). It returns:
- the marked poster and the edited poster;
- the patch ops and the tool calls;
- the model's reply and reasoning.

`GET /api/designs` lists the posters, and `GET /api/design/<id>.jpg` serves one.
