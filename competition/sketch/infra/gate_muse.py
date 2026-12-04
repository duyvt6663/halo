"""Go/no-go gate: LoRA SFT of meta-models/Muse-Glimmer-30B on the sketch task, then vLLM evaluation, on one Modal B200.

From the repository root, in order (each GPU stage has a CPU stage before it):

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_muse.py --stage prepare
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_muse.py --stage train
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_muse.py --stage smoke
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_muse.py --stage evaluate

prepare (CPU) downloads the pinned release into the Volume's HF cache, converts the first 1,000 rows of train.jsonl,
renders every one through Halo's own VLM row map, template and processor, and keeps the rows that fit max_length.
train runs Halo's sft.py on them. smoke (CPU, serving image) checks the vLLM parsers, the template and the reference
policy on the evaluation episodes. evaluate serves the base model and the adapter from one vLLM server and scores both.

Row conversion: Muse Glimmer's template drops an assistant message's content when the message carries tool calls, so
the plan text of the apply_patches turn would vanish from the render. prepare moves it to reasoning_content, which the
template writes as the model's own ``to=self`` segment before the call (and vLLM's muse_glimmer reasoning parser reads
back). Nothing else changes: Halo parses the JSON-text tool-call arguments into mappings for this template itself.
"""

import os

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import modal  # noqa: E402

# Billing guard: Halo jobs must not run on the owner's personal Modal workspace (it pays for research-crafter too).
# Launch from a Modal profile funded by the Halo competition's credits (MODAL_PROFILE=<halo profile>), or set
# HALO_ALLOW_OWNER_MODAL=1 only with the owner's explicit approval for that run.
OWNER_MODAL_PROFILES = {"duyvt6663"}
if modal.is_local():
    from modal.config import _profile as _modal_profile  # noqa: E402

    if _modal_profile in OWNER_MODAL_PROFILES and os.environ.get("HALO_ALLOW_OWNER_MODAL") != "1":
        raise SystemExit(
            f"Refusing to launch on Modal profile '{_modal_profile}', the owner's personal workspace. Use the Halo "
            "credits: set MODAL_PROFILE to the Halo workspace's profile (see the research repo's AGENTS.md, Compute and "
            "credits), or ask the owner and set HALO_ALLOW_OWNER_MODAL=1 for this run."
        )

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"  # the revision Halo's recipes pin
ROOT = Path("/mnt/halo")
DATA = ROOT / "sketch" / "data"
GATE = ROOT / "sketch" / "gates" / "muse"
CODE = "/opt/sketch"
TEMPLATE = f"{CODE}/muse-glimmer-reasoning-effort.jinja"
ROWS = 1000
MAX_LENGTH = 4096
BATCH, ACCUMULATION = 2, 4  # 8 rows per optimizer step: 1,000 rows -> 125 steps
LORA_RANK = 64
GPU = "B200"
HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/nonexistent")  # competition/
REPO = HERE.parent
ONCE = {"max_containers": 1, "retries": 0}

app = modal.App("halo-sketch-gate-muse")
volume = modal.Volume.from_name("halo-sketch-gate", version=2)
# HALO_CHECKOUT (local path) mounts a Halo checkout at /workspace, as Halo's docs launch it: Muse Glimmer support is on
# whitecircle/halo's competition branch only, and the image's own copy of Halo (1.3.0) has none (whitecircle/halo#357).
CHECKOUT = os.environ.get("HALO_CHECKOUT", "")
CHECKOUT_COMMIT = os.environ.get("HALO_CHECKOUT_COMMIT", "image 1.3.0")
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "HALO_CHECKOUT_COMMIT": CHECKOUT_COMMIT,
        }
    )
    .add_local_file(str(REPO / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"), TEMPLATE)
    .add_local_dir(str(HERE), f"{CODE}/competition", ignore=["**/__pycache__", "**/data/**"])
)
if CHECKOUT:
    train_image = train_image.add_local_dir(CHECKOUT, "/workspace", ignore=[".git", "**/__pycache__", "tests/**"])
# Halo's vLLM image puts its own sitecustomize.py on PYTHONPATH, which hides Modal's runtime dependencies, so the
# image installs modal itself and PYTHONPATH stays as it is (whitecircle/halo#350); the code path is added at run time.
serve_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_file(str(REPO / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"), TEMPLATE)
    .add_local_dir(str(HERE), f"{CODE}/competition", ignore=["**/__pycache__", "**/data/**"])
)


def convert_row(row: dict) -> dict:
    """Move the text of an assistant message that carries tool calls into reasoning_content (see the module doc)."""
    messages = json.loads(row["messages"])
    for message in messages:
        if message["role"] == "assistant" and message.get("tool_calls") and message.get("content"):
            message["reasoning_content"] = message["content"]
            message["content"] = None
    return {**row, "messages": json.dumps(messages)}


@app.function(image=train_image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=60 * 60, **ONCE)
def prepare() -> dict:
    """CPU: model download, row conversion, and Halo's own VLM row map + render + processor on every row."""
    import statistics
    import sys
    import time

    sys.path.insert(0, "/workspace")
    for sub in ("hf/datasets", "tmp"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    GATE.mkdir(parents=True, exist_ok=True)

    started = time.time()
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION)
    volume.commit()
    download_s = time.time() - started

    from transformers import AutoProcessor

    from halo.data.pipeline.vlm_rows import build_vlm_row_processor
    from halo.data.vlm_render import render_vlm_training_text, run_vlm_processor, vlm_row_template_kwargs

    template = Path(TEMPLATE).read_text(encoding="utf-8")
    shipped = Path("/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.chat_template = template
    tokenizer = processor.tokenizer
    tokenizer.chat_template = template
    eos_ids = frozenset({tokenizer.convert_tokens_to_ids("<|eot|>"), tokenizer.eos_token_id})
    image_token_id = tokenizer.convert_tokens_to_ids("<|patch|>")
    process_row = build_vlm_row_processor("messages", tools_field="tools")

    rows = []
    with (DATA / "train.jsonl").open(encoding="utf-8") as source:
        for line in source:
            rows.append(json.loads(line))
            if len(rows) == ROWS:
                break
    converted = [convert_row(row) for row in rows]
    moved = sum(1 for row in converted for m in json.loads(row["messages"]) if m.get("reasoning_content") is not None)

    stats, errors, sample, kept = [], [], None, []
    for index, row in enumerate(converted):
        try:
            mapped = process_row(row)
            text = render_vlm_training_text(
                processor, tokenizer, mapped["history"], eos_ids, **vlm_row_template_kwargs(mapped)
            )
            encoded = run_vlm_processor(processor, [text], [mapped["images"]])
            ids = encoded["input_ids"][0].tolist()
            stat = {
                "total": len(ids),
                "image": sum(1 for token in ids if token == image_token_id),
                "pixel_shape": list(encoded["pixel_values"].shape) if "pixel_values" in encoded else None,
            }
            stats.append(stat)
            if stat["total"] <= MAX_LENGTH:
                kept.append(row)
            if sample is None:
                sample = text
        except Exception as exc:  # noqa: BLE001 - report every failing row, not just the first
            errors.append(f"row {index}: {type(exc).__name__}: {exc}"[:500])
    with (GATE / "train1000.jsonl").open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row) + "\n")
    totals = [s["total"] for s in stats]
    images = [s["image"] for s in stats]
    report = {
        "download_s": round(download_s, 1),
        "template_matches_image_copy": shipped.exists() and shipped.read_text(encoding="utf-8") == template,
        "rows": len(rows),
        "plans_moved_to_reasoning": moved,
        "rendered": len(stats),
        "kept": len(kept),
        "dropped_over_length": sum(t > MAX_LENGTH for t in totals),
        "errors": errors[:5],
        "error_count": len(errors),
        "tokens_per_row_min_mean_median_max": [min(totals), round(statistics.mean(totals), 1),
                                               statistics.median(totals), max(totals)] if totals else None,
        "image_tokens_per_row_min_mean_max": [min(images), round(statistics.mean(images), 1), max(images)]
        if images else None,
        "pixel_shapes": sorted({json.dumps(s["pixel_shape"]) for s in stats})[:5],
        "total_tokens_kept": sum(t for t in totals if t <= MAX_LENGTH),
    }  # fmt: skip
    (GATE / "prepare.json").write_text(json.dumps(report, indent=1))
    (GATE / "sample_render.txt").write_text(sample or "")
    volume.commit()
    return {**report, "sample_render": sample}


def sft_config(rows: int, run_dir: Path, dataset: Path, max_steps: int = 0) -> dict:
    steps = max_steps or math.ceil(rows / (BATCH * ACCUMULATION))
    return {
        # Model, as examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "use_liger_kernel": False,
        "bf16": True,
        # Data: Halo VLM rows (an image part in the user turn, tools as JSON text)
        "dataset": str(dataset),
        "conversation_field": "messages",
        "tools_field": "tools",
        "chat_template": TEMPLATE,
        "force_chat_template": True,
        "assistant_message_template": "<|start|>assistant",
        "train_on_completions_only": True,
        "max_length": MAX_LENGTH,
        "packing": False,
        "padding_free": False,
        "remove_unused_columns": False,
        # LoRA on the language model's seven projections only (the recipe's pattern)
        "use_peft": True,
        "lora_r": LORA_RANK,
        "lora_alpha": 2 * LORA_RANK,
        "lora_target_modules": (
            r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)"
            r"|mlp\.(gate_proj|up_proj|down_proj))"
        ),
        # One pass over the rows
        "per_device_train_batch_size": BATCH,
        "gradient_accumulation_steps": ACCUMULATION,
        "max_steps": steps,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, round(0.1 * steps)),
        "seed": 42,
        "dataloader_num_workers": 4,
        "enable_efficiency_metrics": True,
        "output_dir": str(run_dir / "model"),
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": min(steps, 100),  # mid-run checkpoints (about 7 minutes apart), so a lost run resumes
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 5,
        "logging_first_step": True,
        "report_to": "none",
    }


def _gray_row(row: dict) -> dict:
    import base64
    import io

    from PIL import Image

    messages = json.loads(row["messages"])
    for message in messages:
        for part in message.get("content") if isinstance(message.get("content"), list) else []:
            if part.get("type") == "image":
                size = Image.open(io.BytesIO(base64.b64decode(part["image"].split(",", 1)[1]))).size
                buffer = io.BytesIO()
                Image.new("RGB", size, (128, 128, 128)).save(buffer, format="JPEG", quality=90)
                part["image"] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    return {**row, "messages": json.dumps(messages)}


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=3 * 60 * 60, **ONCE)
def train(run: str, gray: bool = False, max_steps: int = 0, full: bool = False) -> dict:
    """gray replaces every image with a uniform gray one of the same size: if the loss still falls as before, the
    answers reach the model without the image (the check asked for on whitecircle/halo#357)."""
    import subprocess
    import threading
    import time

    import yaml

    run_dir = GATE / run
    if (run_dir / "model").exists():
        raise SystemExit(f"{run_dir}/model exists; pick a new --run")
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = GATE / "train1000.jsonl"
    if full:  # every SFT row, converted as prepare converts the first 1,000 (all of those fit max_length)
        dataset = run_dir / "train-all.jsonl"
        with (DATA / "train.jsonl").open(encoding="utf-8") as source, dataset.open("w", encoding="utf-8") as out:
            for line in source:
                out.write(json.dumps(convert_row(json.loads(line))) + "\n")
    if gray:
        dataset = run_dir / "train1000-gray.jsonl"
        source_path, dataset = dataset, run_dir / f"{dataset.stem}-gray.jsonl"
        with source_path.open(encoding="utf-8") as source, dataset.open("w", encoding="utf-8") as out:
            for line in source:
                out.write(json.dumps(_gray_row(json.loads(line))) + "\n")
    rows = sum(1 for _ in dataset.open(encoding="utf-8"))
    config = sft_config(rows, run_dir, dataset, max_steps)
    (run_dir / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # The image's own copy of the template differs from the checkout's; record how (training uses the checkout's).
    shipped = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    (run_dir / "template.diff").write_text(
        subprocess.run(["diff", "-u", shipped, TEMPLATE], capture_output=True, text=True).stdout
        if Path(shipped).exists()
        else "no template in the image at " + shipped
    )

    peak = {"mib": 0}
    stop = threading.Event()

    def poll_gpu() -> None:
        while not stop.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if out:
                peak["mib"] = max(peak["mib"], int(out.splitlines()[0]))
            time.sleep(2)

    threading.Thread(target=poll_gpu, daemon=True).start()
    started = time.time()
    log_path = run_dir / "train.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            ["python", "scripts/training/sft.py", str(run_dir / "sft.yaml")],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        returncode = proc.wait()
    wall_s = time.time() - started
    stop.set()
    report = {
        "run": run,
        "halo": os.environ.get("HALO_CHECKOUT_COMMIT"),
        "gray": gray,
        "rows": rows,
        "steps": config["max_steps"],
        "returncode": returncode,
        "wall_s": round(wall_s, 1),
        "nvidia_smi_peak_mib": peak["mib"],
        "files": sorted(str(p.relative_to(run_dir)) for p in (run_dir / "model").rglob("*") if p.is_file())[:40]
        if (run_dir / "model").exists()
        else [],
    }
    (run_dir / "train.json").write_text(json.dumps(report, indent=1))
    volume.commit()
    return report


def _adapter(run: str) -> Path | None:
    model_dir = GATE / run / "model"
    checkpoints = sorted(model_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for candidate in [*reversed(checkpoints), model_dir]:
        if (candidate / "adapter_config.json").exists():
            return candidate
    return None


@app.function(image=serve_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=20 * 60, **ONCE)
def smoke(count: int = 20) -> dict:
    """CPU: the serving image's parsers, the template on an evaluation conversation, and the reference policy."""
    import subprocess
    import sys

    sys.path.insert(0, CODE)
    from competition.sketch.tasks import TOOLS, grade, planned_policy, play

    report: dict = {}
    vllm_dir = subprocess.run(
        ["python3", "-c", "import os, vllm; print(os.path.dirname(vllm.__file__)); print(vllm.__version__)"],
        capture_output=True,
        text=True,
    )
    report["vllm"] = vllm_dir.stdout.split() or vllm_dir.stderr[-1000:]
    if vllm_dir.returncode == 0:
        found = subprocess.run(
            ["grep", "-rlE", "muse_glimmer", vllm_dir.stdout.split()[0] + "/entrypoints", vllm_dir.stdout.split()[0]
             + "/reasoning", vllm_dir.stdout.split()[0] + "/tool_parsers"],
            capture_output=True, text=True,
        )  # fmt: skip
        report["parser_files"] = [line for line in found.stdout.splitlines() if line.endswith(".py")][:10]

    episodes = [json.loads(line) for line in (DATA / "eval.jsonl").open(encoding="utf-8")][:count]
    passed = 0
    played_one = None
    for episode in episodes:
        played = play(episode, planned_policy(episode))
        passed += grade(episode, played["scene"])["success"]
        played_one = played_one or played
    report["reference_policy_pass"] = f"{passed}/{len(episodes)}"

    # The template on the conversation the evaluation sends back after a tool round (arguments parsed, as vLLM hands
    # the template; and as JSON text, which this template refuses).
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    template = Path(TEMPLATE).read_text(encoding="utf-8")
    history = [dict(m) for m in played_one["messages"][:4]]
    parsed = [
        {**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                             for c in m["tool_calls"]]} if m.get("tool_calls") else m
        for m in history
    ]  # fmt: skip
    for name, conversation in (("parsed", parsed), ("json_text", history)):
        try:
            text = tokenizer.apply_chat_template(
                conversation, tools=TOOLS, chat_template=template, tokenize=False, add_generation_prompt=True
            )
            report[f"render_{name}"] = text[-1200:]
        except Exception as exc:  # noqa: BLE001
            report[f"render_{name}"] = f"{type(exc).__name__}: {exc}"[:400]

    # vLLM hands the template the arguments it parsed from the JSON text the client sends back?
    found = subprocess.run(
        ["grep", "-rn", "-E", "\\[.arguments.\\] = |_postprocess_messages|arguments.*json.loads|json.loads\\(.*arguments",
         vllm_dir.stdout.split()[0] + "/entrypoints", vllm_dir.stdout.split()[0] + "/renderers"],
        capture_output=True, text=True,
    )  # fmt: skip
    report["vllm_parses_arguments"] = [
        line[:220] for line in found.stdout.splitlines() if "chat_utils" in line or "renderers" in line
    ][:8]

    # The tool parser on the call block the template writes for apply_patches.
    import importlib

    ToolParserManager = ChatCompletionRequest = None
    for module in ("vllm.tool_parsers", "vllm.entrypoints.openai.tool_parsers"):
        try:
            ToolParserManager = importlib.import_module(module).ToolParserManager
            break
        except (ImportError, AttributeError):
            continue
    for module in (
        "vllm.entrypoints.openai.protocol",
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.entrypoints.openai.serving_chat",
    ):
        try:
            ChatCompletionRequest = importlib.import_module(module).ChatCompletionRequest
            break
        except (ImportError, AttributeError):
            continue
    if ToolParserManager is None or ChatCompletionRequest is None:
        found = subprocess.run(
            ["grep", "-rln", "^class ChatCompletionRequest", vllm_dir.stdout.split()[0]],
            capture_output=True,
            text=True,
        )
        report["tool_parser"] = f"imports not found; ChatCompletionRequest in {found.stdout.split()[:3]}"
        ToolParserManager = None
    if ToolParserManager is not None:
        try:
            call = next(
                c
                for m in played_one["messages"]
                for c in m.get("tool_calls") or []
                if "ops" in c["function"]["arguments"]
            )
            call = {**call, "function": {**call["function"], "arguments": json.loads(call["function"]["arguments"])}}
            block = (
                f'<atem:function_calls>\n<atem:invoke name="{call["function"]["name"]}">\n<atem:parameter name="ops">'
                f"{json.dumps(call['function']['arguments']['ops'])}</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>"
            )
            parser = ToolParserManager.get_tool_parser("muse_glimmer")(tokenizer)
            request = ChatCompletionRequest(model=MODEL, messages=[{"role": "user", "content": "x"}], tools=TOOLS)
            result = parser.extract_tool_calls(block, request)
            report["tool_parser"] = {
                "called": result.tools_called,
                "arguments": [c.function.arguments for c in result.tool_calls][:1],
                "expected": json.dumps(call["function"]["arguments"]),
            }
        except Exception as exc:  # noqa: BLE001
            report["tool_parser"] = f"{type(exc).__name__}: {exc}"[:600]
    return report


@app.function(image=serve_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=50 * 60, **ONCE)
def evaluate(
    run: str = "",
    count: int = 20,
    seed: int = 0,
    temperature: float = 0.7,
    top_p: float = 0.8,
    max_tokens: int = 2048,
    models: str = "base,adapter",
) -> dict:
    import subprocess
    import sys
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, CODE)
    from competition.sketch.http_policy import HTTPPolicy
    from competition.sketch.tasks import grade, play

    episodes = [json.loads(line) for line in (DATA / "eval.jsonl").open(encoding="utf-8")][:count]
    adapter = _adapter(run) if run else None
    if run and "adapter" in models and adapter is None:
        raise SystemExit(f"no adapter under {GATE / run / 'model'}")
    command = [
        "vllm", "serve", MODEL, "--revision", REVISION, "--max-model-len", "8192", "--max-num-seqs", "32",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
        "--chat-template", TEMPLATE,
        "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
        "--port", "8000",
    ]  # fmt: skip
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", str(LORA_RANK), "--lora-modules", f"{run}={adapter}"]
    out_dir = GATE / (run or "base") / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("serving:", " ".join(command), flush=True)
    log_path = out_dir / "vllm.log"
    server = subprocess.Popen(command, stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    started = time.time()
    while True:
        if server.poll() is not None:
            volume.commit()
            raise RuntimeError("vllm exited during startup: " + log_path.read_text()[-3000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)  # noqa: S310
            break
        except OSError:
            if time.time() - started > 1200:
                server.kill()
                volume.commit()
                raise RuntimeError("vllm not healthy after 20 minutes: " + log_path.read_text()[-3000:]) from None
            time.sleep(5)
    startup_s = round(time.time() - started, 1)
    print(f"vllm healthy after {startup_s}s", flush=True)

    results: dict = {"vllm_startup_s": startup_s, "max_tokens": max_tokens}
    try:
        chosen = ([MODEL] if "base" in models.split(",") else []) + (
            [run] if adapter and "adapter" in models.split(",") else []
        )
        for model in chosen:

            def one(episode, model=model):
                policy = HTTPPolicy("http://127.0.0.1:8000/v1", model, temperature, top_p, seed, max_tokens=max_tokens)
                t0 = time.time()
                try:
                    played = play(episode, policy)
                    outcome = grade(episode, played["scene"])
                    error = None
                except Exception as exc:  # noqa: BLE001 - a failed request scores as a failed episode
                    played, outcome, error = (
                        {"calls": 0, "errors": 1, "messages": []},
                        {"success": False, "edits": [False] * len(episode["edits"]), "unrelated_unchanged": False},
                        repr(exc)[:500],
                    )
                return {
                    "id": episode["id"], "ops": [op["op"] for op in episode["edits"]], **outcome,
                    "calls": played["calls"], "errors": played["errors"], "tokens": policy.completion_tokens,
                    "seconds": round(time.time() - t0, 2), "error": error,
                    "messages": [m for m in played["messages"] if m["role"] != "user"],
                }  # fmt: skip

            t0 = time.time()
            with ThreadPoolExecutor(len(episodes)) as pool:
                rows = list(pool.map(one, episodes))
            name = f"{'base' if model == MODEL else 'adapter'}-seed{seed}"
            with (out_dir / f"eval-{name}.jsonl").open("w", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps(row) + "\n")
            by_op: dict[str, list[bool]] = {}
            for row in rows:
                for op, ok in zip(row["ops"], row["edits"], strict=True):
                    by_op.setdefault(op, []).append(ok)
            results[name] = {
                "episodes": len(rows),
                "passed": sum(r["success"] for r in rows),
                "edit_accuracy": {op: f"{sum(v)}/{len(v)}" for op, v in sorted(by_op.items())},
                "unrelated_unchanged": sum(r["unrelated_unchanged"] for r in rows),
                "mean_calls": round(sum(r["calls"] for r in rows) / max(1, len(rows)), 2),
                "invalid_calls": sum(r["errors"] for r in rows),
                "mean_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
                "request_errors": sum(1 for r in rows if r["error"]),
                "first_errors": [r["error"] for r in rows if r["error"]][:2],
                "wall_s": round(time.time() - t0, 1),
            }
            print(name, json.dumps(results[name]), flush=True)
    finally:
        server.terminate()
        (out_dir / "eval-summary.json").write_text(json.dumps(results, indent=1))
        volume.commit()
    return results


@app.local_entrypoint()
def main(
    stage: str,
    run: str = "sft-1k",
    count: int = 20,
    models: str = "base,adapter",
    max_tokens: int = 2048,
    gray: bool = False,
    max_steps: int = 0,
    full: bool = False,
    seed: int = 0,
):
    if stage == "prepare":
        report = prepare.remote()
        sample = report.pop("sample_render")
        print(json.dumps(report, indent=1))
        print(
            "SAMPLE RENDER (first 2500 and last 2500 chars)\n",
            (sample or "")[:2500],
            "\n...\n",
            (sample or "")[-2500:],
        )
    elif stage == "train":
        print(json.dumps(train.remote(run, gray=gray, max_steps=max_steps, full=full), indent=1))
    elif stage == "smoke":
        print(json.dumps(smoke.remote(count), indent=1))
    elif stage == "evaluate":
        print(
            json.dumps(
                evaluate.remote(run=run, count=count, models=models, max_tokens=max_tokens, seed=seed), indent=1
            )
        )
    else:
        raise SystemExit("stage must be prepare, train, smoke or evaluate")
