"""The sketch-edit demo on Modal: pick a poster, draw on it, and the model carries out the marks.

    MODAL_PROFILE=duy-le modal deploy competition/sketch/demo/app.py     # from the root of this checkout

Two parts. `Glimmer` serves Muse Glimmer 30B with the sketch adapter under vLLM on one H100, the same server settings
as eval.sh; it scales to zero 10 minutes after the last request, so the first request after a pause waits for a cold
start (about 3 to 5 minutes; the weights load from the Modal volume halo-sketch-demo-cache). `web` (CPU) serves the
page and plays each request exactly as the test does (tasks.play: inspect_scene, then apply_patches on the design),
with the person's strokes drawn onto the poster as human.py draws Research Crafter sketch answers.

POST /api/edit takes {"design": id, "strokes": [...], "shown_width": px}, strokes in Research Crafter's sketch format
({pen, width, points: [[x, y, ms, pressure], ...]} in the shown image's pixels), and returns the marked poster, the
edited poster, the tool calls and the model's reply. The posters (data/demo/designs.json.gz) come from pack.py.
Needs the Modal secret halo-sketch-hf (HF_TOKEN: read access to the private adapter repo).
"""

import base64
import gzip
import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SKETCH = HERE.parent
ROOT = SKETCH.parent.parent
if modal.is_local():
    sys.path.insert(0, str(ROOT))  # in the containers /root holds competition/sketch/infra
from competition.sketch.infra.modal_images import halo_vllm_image  # noqa: E402, I001
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER = "obello-duy/halo-sketch-muse-glimmer-30b-lora"
ADAPTER_REVISION = "4fd2eaaa6c21e9fc86d79930185146424af7b3cd"  # the entry: v4.1 at 0.8 strength (lora_alpha 102, E29)
DESIGNS = Path(os.environ.get("DEMO_DESIGNS", SKETCH / "data" / "demo" / "designs.json.gz"))
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 2048}  # eval.sh's
EDITS_PER_HOUR = 30  # per visitor address, so one visitor cannot keep the GPU busy
SAMPLES = 4  # answers sampled per request at once (the owner's ask): a drawing that reads two ways shows both
PROMPT = None  # API 2 system prompt version (markup.PROMPTS): None plays the entry's (4); a v4.2 adapter wants 6

app = modal.App("halo-sketch-demo")
cache = modal.Volume.from_name("halo-sketch-demo-cache", create_if_missing=True)
# Every request the page or Research Crafter sends, kept for analysis (the owner's ask, 7 December 2026): one folder per
# request, <UTC date>/<request id>/ with request.json, marked.jpg, after.jpg and feedback.json when the visitor answers.
# No visitor address is stored. pull_log.py turns them into test episodes.
requests_log = modal.Volume.from_name("halo-sketch-demo-log", create_if_missing=True)
hf_secret = modal.Secret.from_name("halo-sketch-hf")

vllm_image = (
    halo_vllm_image()  # infra/modal_images.py: why Halo's vLLM image needs changes to start under Modal
    .env({"HF_HOME": "/cache/hf"})
    .add_local_file(ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja", "/demo/chat.jinja")
)
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("fonts-dejavu-core")
    .pip_install("pillow>=11", "fastapi[standard]")
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(SKETCH, "/root/competition/sketch", ignore=["data", "**/__pycache__", "**/*.pyc"])
    .add_local_file(DESIGNS, "/root/designs.json.gz")
)


@app.cls(image=vllm_image, gpu="H100", volumes={"/cache": cache}, secrets=[hf_secret], scaledown_window=600,
         timeout=20 * 60, max_containers=1)  # fmt: skip
@modal.concurrent(max_inputs=16)
class Glimmer:
    @modal.enter()
    def serve(self) -> None:
        import subprocess
        import urllib.request

        from huggingface_hub import snapshot_download

        adapter = snapshot_download(ADAPTER, revision=ADAPTER_REVISION, local_dir=f"/cache/adapter-{ADAPTER_REVISION[:8]}")
        snapshot_download(MODEL, revision=REVISION)
        cache.commit()
        self.server = subprocess.Popen([
            "vllm", "serve", MODEL, "--revision", REVISION, "--max-model-len", "8192", "--max-num-seqs", "16",
            "--limit-mm-per-prompt", '{"image": 1, "video": 0}', "--chat-template", "/demo/chat.jinja",
            "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
            "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"sketch-adapter={adapter}", "--port", "8000",
        ])  # fmt: skip
        while True:
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                return
            except OSError:
                if self.server.poll() is not None:
                    raise RuntimeError(f"vLLM exited with {self.server.returncode}") from None
                time.sleep(3)

    @modal.method()
    def chat(self, body: dict) -> dict:
        import urllib.request

        request = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())

    @modal.method()
    def ready(self) -> bool:
        return True

    @modal.exit()
    def stop(self) -> None:
        self.server.terminate()


def _policy(usage: dict):
    """tasks.play's policy: one chat completion from the served adapter, as http_policy.HTTPPolicy makes it."""
    glimmer = Glimmer()

    def call(messages: list[dict], tools: list[dict]) -> dict:
        payload = glimmer.chat.remote({"model": "sketch-adapter", "messages": messages, "tools": tools,
                                       "tool_choice": "auto", "parallel_tool_calls": False, **SAMPLING})  # fmt: skip
        message = payload["choices"][0]["message"]
        out = {"role": "assistant", "content": message.get("content")}
        calls = [{"id": c["id"], "type": "function",
                  "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                 for c in message.get("tool_calls") or []]  # fmt: skip
        if calls:
            out["tool_calls"] = calls
        usage["completion_tokens"] += (payload.get("usage") or {}).get("completion_tokens", 0)
        usage["reasoning"].append(message.get("reasoning_content") or message.get("reasoning") or "")
        return out

    return call


def _image_width(url: object) -> int | None:
    """The width of an image sent as a data URL, or None when there is none or it does not decode."""
    import io

    from PIL import Image

    if not isinstance(url, str) or "," not in url:
        return None
    try:
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).width
    except (ValueError, OSError):
        return None


def _in_words(op: dict, label) -> str:
    """One patch op as a sentence, as the page writes it (index.html WORDS)."""
    kind, layer = op.get("op"), label(op.get("id"))
    if kind == "move":
        dx, dy = op.get("dx", 0), op.get("dy", 0)
        return f"Move {layer} {abs(dx)} px {'right' if dx >= 0 else 'left'}, {abs(dy)} px {'down' if dy >= 0 else 'up'}"
    words = {
        "resize": lambda: f"Resize {layer} to {op.get('percent')}%",
        "remove": lambda: f"Remove {layer}",
        "swap": lambda: f"Swap {layer} with {label(op.get('with'))}",
        "text": lambda: f'Change the words of {layer} to "{op.get("text")}"',
        "add_text": lambda: f'Add the text "{op.get("text")}" at ({op.get("x")}, {op.get("y")})',
        "color": lambda: f"Recolour {layer} to {op.get('color')}",
        "style": lambda: f"Restyle {layer}: " + ", ".join(f"{k} {op[k]}" for k in ("bold", "italic", "align", "case") if k in op),
    }  # fmt: skip
    return words[kind]() if kind in words else json.dumps(op)


@app.function(image=web_image, scaledown_window=900, timeout=15 * 60, max_containers=1, volumes={"/log": requests_log})
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label="halo-sketch-demo")
def web():
    import io
    import re
    import uuid
    from collections import defaultdict, deque
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    from competition.sketch.crello import compose
    from competition.sketch.demo.version import code_version
    from competition.sketch.human import draw_strokes
    from competition.sketch.showcase import _shown
    from competition.sketch.tasks import grade, image_data_url, play

    with gzip.open("/root/designs.json.gz", "rt", encoding="utf-8") as handle:
        designs = {d["id"]: d for d in json.load(handle)}
    for design in designs.values():
        for layer in design["layers"]:
            layer["image"] = base64.b64decode(layer["image"])
    version = code_version(Path("/root/competition/sketch/demo"))
    pictures: dict[str, bytes] = {}
    recent: dict[str, deque] = defaultdict(deque)
    api = FastAPI(title="Halo sketch-edit demo")

    def picture(design_id: str) -> bytes:
        if design_id not in pictures:
            buffer = io.BytesIO()
            compose(designs[design_id]).save(buffer, format="JPEG", quality=88)
            pictures[design_id] = buffer.getvalue()
        return pictures[design_id]

    @api.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (Path("/root/competition/sketch/demo/index.html")).read_text(encoding="utf-8")

    @api.get("/api/version")
    def deployed() -> dict:
        """The deployed code's hash (code_version), so smoke.py can wait until a deploy is the one answering."""
        return {"version": version}

    @api.get("/api/designs")
    def listing() -> list[dict]:
        return [{"id": d["id"], "width": d["width"], "height": d["height"], "title": d.get("title", "")}
                for d in designs.values() if d.get("listed", True)]  # fmt: skip  # human-marks designs: /api/sketch only

    @api.get("/api/design/{design_id}.jpg")
    def design_image(design_id: str) -> Response:
        if design_id not in designs:
            raise HTTPException(404, "no such design")
        return Response(picture(design_id), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @api.post("/api/warm")
    def warm() -> dict:
        Glimmer().ready.spawn()  # starts the GPU server while the visitor draws
        return {"ok": True}

    def limit(request: Request) -> None:
        who = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
        stamps, now = recent[who], time.time()
        while stamps and now - stamps[0] > 3600:
            stamps.popleft()
        if len(stamps) >= EDITS_PER_HOUR:
            raise HTTPException(429, "That is the hourly limit for one visitor; try again later.")
        stamps.append(now)

    def keep(rid: str, record: dict, images: dict) -> None:
        """Write one request's folder on the log volume; a failure to log never fails the request."""
        try:
            folder = Path("/log") / rid[:8] / rid
            folder.mkdir(parents=True, exist_ok=True)
            for name, image in images.items():
                image.convert("RGB").save(folder / f"{name}.jpg", format="JPEG", quality=88)
            (folder / "request.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            requests_log.commit()
        except Exception as exc:  # noqa: BLE001 # the edit is what the visitor waits for
            print(f"[log] could not keep {rid}: {exc!r}")  # noqa: T201

    def stored(messages: list[dict]) -> list[dict]:
        """The messages with the poster's data URL replaced by its file name: the image is marked.jpg beside it."""
        out = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                content = [{"type": "image_url", "image_url": {"url": "marked.jpg"}} if part.get("type") == "image_url" else part
                           for part in content]  # fmt: skip
            out.append({**message, "content": content})
        return out

    def one_answer(episode: dict) -> dict:
        """One sampled answer: play the request once, as the test does."""
        usage = {"completion_tokens": 0, "reasoning": []}
        started = time.time()
        try:
            result = play(episode, _policy(usage), prompt=PROMPT)
        except Exception as exc:  # noqa: BLE001 # one failed sample leaves the others
            return {"failed": repr(exc), "seconds": round(time.time() - started, 1)}
        ops, reply = [], ""
        for message in result["messages"]:
            if message["role"] != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                if call["function"]["name"] == "apply_patches":
                    try:
                        ops += json.loads(call["function"]["arguments"]).get("ops", [])
                    except (ValueError, AttributeError):
                        pass
            if not message.get("tool_calls"):
                reply = message.get("content") or ""
        return {"ops": ops, "reply": reply, "calls": result["calls"], "errors": result["errors"], "scene": result["scene"],
                "messages": result["messages"], "reasoning": usage["reasoning"], "seconds": round(time.time() - started, 1),
                "completion_tokens": usage["completion_tokens"]}  # fmt: skip

    def carry_out(design: dict, strokes: list, scale: float, route: str, extra: dict) -> dict:
        """Draw the strokes (scaled to the design's pixels) on the poster and sample SAMPLES answers at once; the
        distinct ones come back most frequent first, so a drawing that reads two ways shows both."""
        if not strokes or len(strokes) > 200:
            raise HTTPException(400, "Draw at least one mark (at most 200 strokes).")
        marked = draw_strokes(compose(design), strokes, scale)
        episode = {"id": f"{design['id']}-demo", "instruction": "Edit the design as sketched.",
                   "image_url": image_data_url(marked), "scene": design, "edits": [], "api": 2}  # fmt: skip
        started = time.time()
        rid = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"
        record = {"id": rid, "time": datetime.now(UTC).isoformat(), "route": route, "design": design["id"],
                  "strokes": strokes, "scale": scale, **extra, "model": MODEL, "model_revision": REVISION,
                  "adapter": ADAPTER, "adapter_revision": ADAPTER_REVISION, "sampling": SAMPLING, "k": SAMPLES}  # fmt: skip
        with ThreadPoolExecutor(SAMPLES) as pool:
            samples = list(pool.map(one_answer, [episode] * SAMPLES))
        played = [i for i, s in enumerate(samples) if "failed" not in s]
        if not played:
            keep(rid, {**record, "error": samples[0]["failed"], "seconds": round(time.time() - started, 1)}, {"marked": marked})
            raise HTTPException(502, "The model could not answer; try again in a minute.")
        # One reading per answer the test would count as the same edit: a sample joins a group when its edited scene
        # passes the grader (tasks.grade, the test's tolerances) with the group's first ops as the reference, so a
        # move that lands 3 px away is not a second reading.
        def same(reference: dict, sample: dict) -> bool:
            if not reference["ops"] or not sample["ops"]:
                return not reference["ops"] and not sample["ops"]  # "no edit" is its own reading
            try:
                return grade({"scene": design, "edits": reference["ops"], "api": 2}, sample["scene"])["success"]
            except ValueError:  # ops the scene refuses
                return False

        groups: list[list[int]] = []
        for i in played:
            home = next((g for g in groups if same(samples[g[0]], samples[i])), None)
            if home is None:
                groups.append([i])
            else:
                home.append(i)
        order = sorted(groups, key=lambda members: (-len(members), members[0]))
        images, answers = {"marked": marked}, []
        for n, members in enumerate(order):
            first = samples[members[0]]
            after = compose(_shown(design, first["scene"] or design))
            images[f"after-{n}"] = after
            answers.append({"ops": first["ops"], "reply": first["reply"], "samples": len(members), "after": image_data_url(after),
                            "calls": first["calls"], "errors": first["errors"], "seconds": first["seconds"],
                            "completion_tokens": first["completion_tokens"],
                            "reasoning": [r[:1500] for r in first["reasoning"] if r]})  # fmt: skip
        kept_samples = [{"failed": s["failed"]} if "failed" in s else
                        {"answer": next(n for n, m in enumerate(order) if i in m), "ops": s["ops"], "reply": s["reply"],
                         "calls": s["calls"], "errors": s["errors"], "kept": s["scene"] is not None, "seconds": s["seconds"],
                         "completion_tokens": s["completion_tokens"], "messages": stored(s["messages"]), "reasoning": s["reasoning"]}
                        for i, s in enumerate(samples)]  # fmt: skip
        seconds = round(time.time() - started, 1)
        keep(rid, {**record, "samples": kept_samples, "answers": [{"ops": a["ops"], "samples": a["samples"]} for a in answers],
                   "ops": answers[0]["ops"], "seconds": seconds}, images)  # fmt: skip
        top = answers[0]
        return {
            "request_id": rid, "marked": image_data_url(marked), "answers": answers, "k": SAMPLES,
            "labels": {layer["id"]: layer["label"] for layer in design["layers"]},
            # the most frequent answer, as before
            "after": top["after"], "ops": top["ops"], "reply": top["reply"], "calls": top["calls"], "errors": top["errors"],
            "seconds": seconds, "completion_tokens": sum(samples[i]["completion_tokens"] for i in played),
            "reasoning": top["reasoning"],
        }  # fmt: skip

    @api.post("/api/edit")
    def edit(body: dict, request: Request) -> JSONResponse:
        """The page's call: strokes in the pixels of the poster as shown, `shown_width` wide."""
        design = designs.get(body.get("design"))
        if design is None:
            raise HTTPException(400, "Pick a design.")
        limit(request)
        scale = design["width"] / float(body.get("shown_width") or design["width"])
        shown = {"shown_width": body.get("shown_width"), "smoke": bool(body.get("smoke"))}  # smoke.py's checks
        return JSONResponse(carry_out(design, body.get("strokes") or [], scale, "edit", shown))

    @api.post("/api/feedback")
    def feedback(body: dict) -> dict:
        """The visitor's answer to "Which one did you mean?", kept beside its request."""
        rid = str(body.get("request_id") or "")
        folder = Path("/log") / rid[:8] / rid
        if not re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{8}", rid):
            raise HTTPException(400, "Unknown request.")
        requests_log.reload()
        if not folder.is_dir():
            raise HTTPException(404, "Unknown request.")
        pick = body.get("pick")  # the index of the answer the visitor meant, or null for none of them
        pick = pick if isinstance(pick, int) and not isinstance(pick, bool) and 0 <= pick < SAMPLES else None
        answer = {"time": datetime.now(UTC).isoformat(), "pick": pick, "as_meant": pick is not None,
                  "meant": str(body.get("meant") or "")[:1000]}  # fmt: skip
        (folder / "feedback.json").write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
        requests_log.commit()
        return {"ok": True}

    @api.post("/api/sketch")
    def sketch(body: dict, request: Request) -> JSONResponse:
        """Research Crafter's sketch-model call (a sketch item that names this model): {"image": data URL of the
        item's image, "strokes": [...] in that image's pixels, "ref": a design id, "request", "item"} -> {"image":
        the edited poster as a data URL, "text": the edits in words, "details"}. The strokes are scaled from the
        image's width to the design's, so the item's image may be the poster at any size."""
        design = designs.get(body.get("ref") or "")
        if design is None:
            raise HTTPException(400, f"ref must name one of this demo's {len(designs)} designs (GET /api/designs)")
        limit(request)
        width = _image_width(body.get("image")) or design["width"]
        caller = {"image_width": width, "request": body.get("request"), "item": body.get("item"),
                  "smoke": body.get("request") == "smoke"}  # fmt: skip
        out = carry_out(design, body.get("strokes") or [], design["width"] / float(width), "sketch", caller)
        label = lambda layer_id: f"{layer_id} ({out['labels'].get(layer_id, '?')})"  # noqa: E731
        lines = [_in_words(op, label) for op in out["ops"]] or ["No edit applied" + (f": {out['reply']}" if out["reply"] else "")]
        details = (f"{out['seconds']} s, {out['calls']} tool calls, {out['completion_tokens']} generated tokens"
                   + (f", {out['errors']} refused call(s)" if out["errors"] else "")
                   + "\nops: " + json.dumps(out["ops"]))  # fmt: skip
        for n, other in enumerate(out["answers"][1:], start=2):
            details += f"\nreading {n} ({other['samples']} of {SAMPLES} samples): " + "; ".join(_in_words(op, label) for op in other["ops"])
        details += f"\nrequest {out['request_id']}"
        return JSONResponse({"image": out["after"], "text": "\n".join(lines)[:2000], "details": details[:4000]})

    return api
