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
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SKETCH = HERE.parent
ROOT = SKETCH.parent.parent
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER = "obello-duy/halo-sketch-muse-glimmer-30b-lora"
ADAPTER_REVISION = "92d7cdc9311f7da895763da95503db29f42a1e7c"  # v4.1, the entry
DESIGNS = Path(os.environ.get("DEMO_DESIGNS", SKETCH / "data" / "demo" / "designs.json.gz"))
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 2048}  # eval.sh's
EDITS_PER_HOUR = 30  # per visitor address, so one visitor cannot keep the GPU busy

app = modal.App("halo-sketch-demo")
cache = modal.Volume.from_name("halo-sketch-demo-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("halo-sketch-hf")

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        # The image has python3 only, and its pip constraint file (PIP_CONSTRAINT) keeps Modal's own client
        # dependencies (grpclib) from installing, so the container could not start.
        setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python", "ENV PIP_CONSTRAINT="],
    )
    .entrypoint([])
    .run_commands("python -m pip install --no-cache-dir modal==1.7.0")  # Modal's client dependencies (grpclib, …)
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


@app.function(image=web_image, scaledown_window=900, timeout=15 * 60, max_containers=1)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label="halo-sketch-demo")
def web():
    import io
    from collections import defaultdict, deque

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    from competition.sketch.crello import compose
    from competition.sketch.human import draw_strokes
    from competition.sketch.showcase import _shown
    from competition.sketch.tasks import image_data_url, play

    with gzip.open("/root/designs.json.gz", "rt", encoding="utf-8") as handle:
        designs = {d["id"]: d for d in json.load(handle)}
    for design in designs.values():
        for layer in design["layers"]:
            layer["image"] = base64.b64decode(layer["image"])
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

    @api.get("/api/designs")
    def listing() -> list[dict]:
        return [{"id": d["id"], "width": d["width"], "height": d["height"], "title": d.get("title", "")}
                for d in designs.values()]  # fmt: skip

    @api.get("/api/design/{design_id}.jpg")
    def design_image(design_id: str) -> Response:
        if design_id not in designs:
            raise HTTPException(404, "no such design")
        return Response(picture(design_id), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @api.post("/api/warm")
    def warm() -> dict:
        Glimmer().ready.spawn()  # starts the GPU server while the visitor draws
        return {"ok": True}

    @api.post("/api/edit")
    def edit(body: dict, request: Request) -> JSONResponse:
        who = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
        stamps, now = recent[who], time.time()
        while stamps and now - stamps[0] > 3600:
            stamps.popleft()
        if len(stamps) >= EDITS_PER_HOUR:
            raise HTTPException(429, "That is the hourly limit for one visitor; try again later.")
        design = designs.get(body.get("design"))
        strokes = body.get("strokes") or []
        if design is None or not strokes or len(strokes) > 200:
            raise HTTPException(400, "Pick a design and draw at least one mark (at most 200 strokes).")
        stamps.append(now)
        scale = design["width"] / float(body.get("shown_width") or design["width"])
        marked = draw_strokes(compose(design), strokes, scale)
        episode = {"id": f"{design['id']}-demo", "instruction": "Edit the design as sketched.",
                   "image_url": image_data_url(marked), "scene": design, "edits": [], "api": 2}  # fmt: skip
        usage = {"completion_tokens": 0, "reasoning": []}
        started = time.time()
        result = play(episode, _policy(usage))
        edited = result["scene"] or design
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
        return JSONResponse({
            "marked": image_data_url(marked),
            "after": image_data_url(compose(_shown(design, edited))),
            "ops": ops, "reply": reply, "labels": {layer["id"]: layer["label"] for layer in design["layers"]}, "calls": result["calls"], "errors": result["errors"],
            "kept": result["scene"] is not None, "seconds": round(time.time() - started, 1),
            "completion_tokens": usage["completion_tokens"],
            "reasoning": [r[:1500] for r in usage["reasoning"] if r],
        })  # fmt: skip

    return api
