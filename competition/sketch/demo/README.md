# Sketch-edit demo

A public page where anyone draws marks on a poster and Muse Glimmer 30B with the sketch adapter carries them out
(`app.py`: the page, the API and the GPU server on Modal; `index.html`: the page; `pack.py`: the posters).

Live: https://duy-le--halo-sketch-demo.us-east.modal.run (Modal workspace `duy-le`, the Halo Modal credits).

## Deploy and check

```bash
python -m competition.sketch.demo.pack --episodes competition/sketch/data/v4/eval-v4.jsonl --count 30 \
  --out competition/sketch/data/demo/designs.json.gz            # once: 30 test posters with their layers (git-ignored)
MODAL_PROFILE=duy-le uvx modal deploy competition/sketch/demo/app.py
python -m competition.sketch.demo.smoke                         # waits for the new version and the cold start
```

- **The GPU image** comes from `infra/modal_images.py`. Halo's vLLM image needs two changes to start under Modal;
  building it there keeps every app's fix in one place.
- **The deploy takes over within about a minute.** Until then the previous web container keeps answering, and a
  request it accepted finishes on the old code. `smoke.py` polls `/api/version` (a hash of app.py and index.html,
  `version.py`) until it matches the local files.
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

## What it keeps

Each request samples `SAMPLES` (4) answers at once. The distinct ones are the readings, most frequent first.
Two answers count as one reading when the test's grader (`tasks.grade`) passes one against the other. The page
shows the readings and asks "Which one did you mean?". A visitor who picks none can write what they meant.

Every request goes to the Modal volume `halo-sketch-demo-log` as `<UTC date>/<request id>/`:
- `request.json`: the strokes, the scale, the model and adapter revisions, the sampling, and every sample's full
  messages, reasoning, ops, calls, errors, seconds and tokens;
- `marked.jpg` and `after-<n>.jpg`, one per reading;
- `feedback.json`, once the visitor answers.

No visitor address is kept. smoke.py's requests are marked `smoke`.

`python -m competition.sketch.demo.pull_log --out <dir>` downloads the volume. It writes the picked requests as
eval-format episodes (`demo-episodes.jsonl`, the picked reading's ops as the reference). It writes the rest, with
the visitor's words, to `needs-label.jsonl` for a person to label. The share of requests with a pick is the model's
pass@k on people's own intent.

## API

`POST /api/sketch` is the call a Research Crafter sketch item makes when it names this model. It takes
`{"image": data URL, "strokes": [...] in that image's pixels, "ref": design id}` and returns
`{"image", "text", "details"}`. The image is the most frequent reading; the details list the other readings.

`POST /api/edit` takes `{"design": id, "strokes": [...], "shown_width": px}`, with strokes in Research Crafter's
sketch format (`{pen, width, points: [[x, y, ms, pressure], …]}` in the shown image's pixels). It returns:
- the marked poster;
- `answers` (the readings, each with its edited poster, ops, reply and reasoning);
- `request_id` for `POST /api/feedback {"request_id", "pick": n | null, "meant"}`.

`GET /api/designs` lists the posters, and `GET /api/design/<id>.jpg` serves one.
