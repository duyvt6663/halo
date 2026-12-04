"""Go/no-go gate: LoRA SFT of Ministral-3-14B-Instruct-2512-BF16 on the sketch task, then a 20-episode evaluation.

From the repository root (Modal profile duyvt6663):

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_ministral.py --stage inspect
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_ministral.py --stage smoke-serve
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_ministral.py --stage train
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_ministral.py --stage evaluate
    # only if vLLM cannot serve the adapter as a LoRA module:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_ministral.py --stage merge
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/gate_ministral.py --stage evaluate --mode merged

inspect (CPU) downloads the release into the Volume's HF cache (the HF-format shards, not consolidated.safetensors),
writes the first ``rows`` rows of train.jsonl to the gate folder, and runs Halo's own VLM row map, render, processor and
completion labels on each, reporting tokens, image tokens and trained tokens per row. smoke-serve (CPU) checks the vLLM
image: its version, and that the mistral tool parser reads this release's tool-call text with the HF tokenizer. train
runs Halo's sft.py on one H100. evaluate serves the base model and the adapter with vLLM in one container and scores the
first ``count`` episodes of eval.jsonl with play() and grade(). Every function runs one container with no retries.
All outputs go to /mnt/halo/sketch/gates/ministral/.
"""

import os

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import json  # noqa: E402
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

MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
ADAPTER_NAME = "ministral-sft"
ROOT = Path("/mnt/halo")
DATA = ROOT / "sketch" / "data"
GATE = ROOT / "sketch" / "gates" / "ministral"
SUBSET = GATE / "train-first1000.jsonl"
RUN = GATE / "run"
MERGED = GATE / "merged"
CODE = "/opt/sketch"
MAX_LENGTH = 4096
MARKER = "[/INST]"
HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/nonexistent")
ONCE = {"max_containers": 1, "retries": 0}
# The HF-format shards only: consolidated.safetensors is the same weights again in Mistral's layout (28 GB).
HF_IGNORE = ["consolidated.safetensors"]
# Halo's VLM row map hands every string content to the template as [{"type": "text", ...}] (halo/data/vlm_render.py
# extract_conversation_images), and the hub template prints a tool reply with `message['content']|string`, so training
# would read a Python repr of the parts where vLLM serves the plain JSON. The training template differs only there: a
# parts list renders its text, and a string renders as the hub template does.
TEMPLATE = GATE / "chat_template_tool_text.jinja"
TOOL_HUB = "{{- '[TOOL_RESULTS]' ~ message['content']|string ~ '[/TOOL_RESULTS]' }}"
TOOL_TEXT = (
    "{%- if message['content'] is string %}{%- set tool_text = message['content'] %}"
    "{%- else %}{%- set tool_text = message['content'] | map(attribute='text') | join('') %}{%- endif %}"
    "{{- '[TOOL_RESULTS]' ~ tool_text ~ '[/TOOL_RESULTS]' }}"
)

app = modal.App("halo-sketch-gate-ministral")
volume = modal.Volume.from_name("halo-sketch-gate", create_if_missing=True, version=2)
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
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
        }
    )
    .add_local_dir(str(HERE), f"{CODE}/competition", ignore=["**/__pycache__", "**/data/**"])
)
# Halo's vLLM image puts its own sitecustomize.py on PYTHONPATH, which hides Modal's runtime dependencies, so the
# image installs modal itself and PYTHONPATH stays as it is (whitecircle/halo#350).
serve_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(str(HERE), f"{CODE}/competition", ignore=["**/__pycache__", "**/data/**"])
)

# Halo's Ministral 3 14B LoRA recipe (examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml) for the model-specific
# settings; rank, learning rate and schedule as the Qwen3-VL-4B sketch run (modal_sketch.py), so the two compare.
SFT_CONFIG = {
    "model_name_or_path": MODEL,
    "use_liger_kernel": False,  # Liger has no applier for Mistral3ForConditionalGeneration
    "conversation_field": "messages",
    "tools_field": "tools",
    "chat_template": str(TEMPLATE),  # the hub template with the tool-reply fix above; written by inspect
    "force_chat_template": True,
    "assistant_message_template": MARKER,  # precedes assistant content; Halo resumes spans after [/TOOL_RESULTS]
    "train_on_completions_only": True,
    "use_peft": True,
    "lora_r": 16,
    "lora_alpha": 32,
    # The language model's projections only; a name list would also adapt Pixtral's 168 modules.
    "lora_target_modules": (
        r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    ),
    "bf16": True,
    # One row per micro-batch: Halo's VLM collator hands the Pixtral processor every image of a batch with
    # return_tensors="pt", and PixtralImageProcessorFast (do_pad unset) returns them unpadded, so two image sizes in
    # one batch fail to stack ([3, 532, 784] vs [3, 784, 784]). 1 x 8 is still 8 rows per step: 125 optimizer steps.
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 10,
    "seed": 42,
    "max_length": MAX_LENGTH,
    "packing": False,
    "padding_free": False,
    "remove_unused_columns": False,
    "dataloader_num_workers": 4,
    "enable_efficiency_metrics": True,
    "eval_strategy": "no",
    "save_strategy": "steps",
    "save_total_limit": 1,
    "save_only_model": True,
    "logging_steps": 5,
    "logging_first_step": True,
    "report_to": "none",
}


def _snapshot() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL, ignore_patterns=HF_IGNORE)


def _resize(row: dict, edge: int) -> dict:
    """The user image scaled so its longer side is ``edge`` px (only when asked: rows over the context)."""
    import base64
    import io

    from PIL import Image

    messages = json.loads(row["messages"])
    for message in messages:
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part.get("type") == "image":
                head, data = part["image"].split(",", 1)
                image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
                scale = edge / max(image.size)
                if scale < 1:
                    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=90)
                part["image"] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    return {**row, "messages": json.dumps(messages)}


@app.function(image=train_image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=40 * 60, **ONCE)
def inspect(rows: int = 1000, resize: int = 0, detail: int = 3) -> dict:
    """Halo's VLM row map, render, processor and completion labels on each subset row, on CPU; writes the subset."""
    import statistics
    import sys
    import time

    sys.path.insert(0, "/workspace")
    for sub in ("hf/datasets", "tmp"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    GATE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    path = _snapshot()
    download_s = time.time() - started

    from transformers import AutoConfig, AutoProcessor

    from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels, resolve_span_bounds
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.data.vlm_render import render_vlm_training_text, run_vlm_processor, vlm_row_template_kwargs

    processor = AutoProcessor.from_pretrained(path)
    tokenizer = processor.tokenizer
    hub_template = Path(path, "chat_template.jinja").read_text()
    if hub_template.count(TOOL_HUB) != 1:
        raise RuntimeError("the hub template's tool branch changed; the training template patch no longer applies")
    TEMPLATE.write_text(hub_template.replace(TOOL_HUB, TOOL_TEXT))
    processor.chat_template = tokenizer.chat_template = TEMPLATE.read_text()
    config = AutoConfig.from_pretrained(path)
    eos_ids = resolve_eos_token_ids(tokenizer, config)
    bounds = resolve_span_bounds(tokenizer, MARKER, eos_ids, template_owner=processor)
    image_ids = {tokenizer.convert_tokens_to_ids(t) for t in ("[IMG]", "[IMG_BREAK]", "[IMG_END]")}
    process_row = build_vlm_row_processor("messages", tools_field="tools")

    source = []
    with (DATA / "train.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            source.append(json.loads(line))
            if len(source) >= rows:
                break
    if resize:
        source = [_resize(row, resize) for row in source]

    stats, errors, kept, samples, mismatched = [], [], [], [], []
    for index, row in enumerate(source):
        try:
            mapped = process_row(row)
            text = render_vlm_training_text(
                processor, tokenizer, mapped["history"], eos_ids, **vlm_row_template_kwargs(mapped)
            )
            encoded = run_vlm_processor(processor, [text], [mapped["images"]])
            ids = encoded["input_ids"]
            labels = build_training_labels(
                ids,
                tokenizer,
                MARKER,
                True,
                attention_mask=encoded.get("attention_mask"),
                eos_token_ids=eos_ids,
                span_policy=PADDED_SPAN_POLICY,
                span_bounds=bounds,
            )[0]
            # What vLLM renders from the raw messages (strings, the hub template) must equal the training render.
            raw = json.loads(row["messages"])
            served_text = processor.apply_chat_template(
                raw, tools=json.loads(row["tools"]), chat_template=hub_template, tokenize=False
            )
            if served_text != text:
                mismatched.append(index)
            flat = ids[0].tolist()
            trained = [t for t, lab in zip(flat, labels.tolist(), strict=True) if lab != -100]
            stat = {
                "total": len(flat),
                "image": sum(1 for t in flat if t in image_ids),
                "trained": len(trained),
                "image_hw": list(mapped["images"][0].size) if mapped["images"] else None,
            }
            stats.append(stat)
            if stat["total"] <= MAX_LENGTH:
                kept.append(row)
            if len(samples) < detail:
                samples.append(
                    {"render": text[-2500:], "trained_text": tokenizer.decode(trained, skip_special_tokens=False)}
                )
        except Exception as exc:  # noqa: BLE001 - report every failing row, not just the first
            errors.append(f"row {index}: {type(exc).__name__}: {str(exc)[:400]}")
    with SUBSET.open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row) + "\n")
    volume.commit()

    def summary(key: str) -> dict:
        values = [s[key] for s in stats]
        return {"min": min(values), "mean": round(statistics.mean(values), 1), "max": max(values)} if values else {}

    return {
        "snapshot": path,
        "download_s": round(download_s, 1),
        "rows": len(source),
        "rendered": len(stats),
        "kept_le_max_length": len(kept),
        "dropped_over_length": sum(s["total"] > MAX_LENGTH for s in stats),
        "resize": resize,
        "tokens_per_row": summary("total"),
        "image_tokens_per_row": summary("image"),
        "trained_tokens_per_row": summary("trained"),
        "image_sizes": sorted({tuple(s["image_hw"]) for s in stats if s["image_hw"]})[:10],
        "subset_tokens": sum(s["total"] for s in stats if s["total"] <= MAX_LENGTH),
        "eos_ids": sorted(eos_ids),
        "span_bounds": str(bounds),
        "train_vs_serve_render_mismatches": len(mismatched),
        "first_mismatch": mismatched[:5],
        "errors": errors[:5],
        "error_count": len(errors),
        "samples": samples,
        "seconds": round(time.time() - started, 1),
    }


@app.function(image=serve_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=15 * 60, **ONCE)
def smoke_serve() -> dict:
    """The vLLM image on CPU: versions, the competition package import, and the mistral tool parser on this release's
    tool-call text with the HF tokenizer (what --tokenizer-mode hf serves)."""
    import subprocess
    import sys

    sys.path.insert(0, CODE)
    from competition.sketch.http_policy import HTTPPolicy  # noqa: F401
    from competition.sketch.tasks import TOOLS, grade, play  # noqa: F401

    report: dict = {}
    import vllm

    report["vllm"] = vllm.__version__
    report["python"] = sys.version.split()[0]
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL, ignore_patterns=HF_IGNORE, local_files_only=True)
    report["snapshot"] = path
    help_text = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True).stdout
    report["flags_present"] = {
        flag: flag in help_text
        for flag in ("--config-format", "--load-format", "--tokenizer-mode", "--tool-call-parser", "--enable-lora")
    }
    try:
        from vllm.entrypoints.openai.protocol import ChatCompletionRequest
    except ImportError:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest  # type: ignore
    try:
        from vllm.entrypoints.openai.tool_parsers import ToolParserManager
    except ImportError:
        from vllm.tool_parsers import ToolParserManager  # type: ignore
    try:
        from vllm.tokenizers import get_tokenizer
    except ImportError:
        from vllm.transformers_utils.tokenizer import get_tokenizer  # type: ignore

    tokenizer = get_tokenizer(path, tokenizer_mode="hf")
    report["tokenizer_class"] = type(tokenizer).__name__
    parser = ToolParserManager.get_tool_parser("mistral")(tokenizer)
    request = ChatCompletionRequest(
        model=MODEL, messages=[{"role": "user", "content": "x"}], tools=TOOLS, tool_choice="auto"
    )
    request = parser.adjust_request(request)
    report["skip_special_tokens_after_adjust"] = getattr(request, "skip_special_tokens", None)
    cases = {
        "inspect": "[TOOL_CALLS]inspect_scene[ARGS]{}",
        "apply": 'Moving it.[TOOL_CALLS]apply_patches[ARGS]{"ops":[{"op":"remove","id":"L3"}]}',
    }
    parsed = {}
    for name, text in cases.items():
        try:
            info = parser.extract_tool_calls(text, request)
            parsed[name] = {
                "tools_called": info.tools_called,
                "calls": [(c.id, c.function.name, c.function.arguments) for c in info.tool_calls],
                "content": info.content,
            }
        except Exception as exc:  # noqa: BLE001
            parsed[name] = f"{type(exc).__name__}: {exc}"
    report["parser"] = parsed
    # The round trip the policy makes: the token ids the model emits decode back to the same text.
    ids = tokenizer.encode(cases["apply"], add_special_tokens=False)
    report["decode_roundtrip"] = tokenizer.decode(ids, skip_special_tokens=False) == cases["apply"]
    report["tool_calls_token_is_special"] = len(tokenizer.encode("[TOOL_CALLS]", add_special_tokens=False)) == 1
    return report


@app.function(image=train_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600, **ONCE)
def train(max_steps: int = 0, run: str = "run", full: bool = False) -> dict:
    """full trains on all of train.jsonl (the Qwen SFT v1 rows) instead of the gate's first 1,000; run names the folder."""
    import re
    import subprocess
    import threading
    import time

    import yaml

    RUN = GATE / run  # noqa: N806 - the gate's folder by default
    dataset = DATA / "train.jsonl" if full else SUBSET
    rows = sum(1 for _ in dataset.open(encoding="utf-8"))
    per_step = SFT_CONFIG["per_device_train_batch_size"] * SFT_CONFIG["gradient_accumulation_steps"]
    steps = max_steps or -(-rows // per_step)
    RUN.mkdir(parents=True, exist_ok=True)
    config = {
        **SFT_CONFIG,
        "dataset": str(dataset),
        "output_dir": str(RUN / "model"),  # Halo refuses a non-empty output_dir; config and log sit beside it
        "max_steps": steps,
        "save_steps": min(steps, 200),  # a checkpoint every 200 steps, so a lost run can resume
    }
    (RUN / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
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
    first_step = None
    with (RUN / "train.log").open("w") as log:
        proc = subprocess.Popen(
            ["python", "scripts/training/sft.py", str(RUN / "sft.yaml")],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            if first_step is None and re.search(r"'loss'|\"loss\"", line):
                first_step = time.time() - started
        code = proc.wait()
    wall = time.time() - started
    stop.set()
    volume.commit()
    lines = (RUN / "train.log").read_text(errors="replace").splitlines()
    keys = ("loss", "tokens", "step_time", "memory", "peak", "train_runtime", "Dropp", "rejected", "attn", "attention")
    return {
        "rows": rows,
        "steps": steps,
        "returncode": code,
        "wall_s": round(wall, 1),
        "first_log_s": round(first_step, 1) if first_step else None,
        "nvidia_smi_peak_mib": peak["mib"],
        "adapter": sorted(str(p.relative_to(RUN)) for p in (RUN / "model").rglob("adapter_*")),
        "metric_lines": [line[:400] for line in lines if any(k in line for k in keys)][-60:],
        "log_tail": lines[-40:],
    }


@app.function(image=train_image, cpu=8, memory=98304, volumes={"/mnt/halo": volume}, timeout=60 * 60, **ONCE)
def merge() -> dict:
    """Fallback when vLLM cannot take the adapter as a LoRA module: the adapter merged into the bf16 weights on CPU."""
    import shutil
    import sys
    import time

    import torch

    sys.path.insert(0, "/workspace")
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    started = time.time()
    path = _snapshot()
    adapter = _adapter()
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    if MERGED.exists():
        shutil.rmtree(MERGED)
    model.save_pretrained(MERGED, safe_serialization=True)
    for name in os.listdir(path):
        if not name.endswith(".safetensors") and name not in (
            "model.safetensors.index.json",
            "config.json",
            "params.json",
        ):
            shutil.copy(os.path.join(path, name), MERGED / name)
    volume.commit()
    return {"merged": str(MERGED), "files": sorted(os.listdir(MERGED)), "seconds": round(time.time() - started, 1)}


def _adapter(run: str = "run") -> Path:
    RUN = GATE / run  # noqa: N806
    checkpoints = sorted((RUN / "model").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint under {RUN / 'model'}")
    return checkpoints[-1]


def _start_vllm(model_path: str, served: str, extra: list[str], log_path: Path):
    import subprocess
    import time
    import urllib.request

    command = [
        "vllm", "serve", model_path, "--served-model-name", served,
        # The HF-format checkpoint: Mistral3ForConditionalGeneration, which applies no llama-4 query scale. Our
        # contexts stay under 16k, so the window ends at the scale's start (original_max_position_embeddings 16,384).
        "--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf",
        "--max-model-len", "16384", "--max-num-seqs", "32",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
        "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
        "--enforce-eager", "--port", "8000", *extra,
    ]  # fmt: skip
    print(" ".join(command))
    server = subprocess.Popen(command, stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    started = time.time()
    while True:
        if server.poll() is not None:
            raise RuntimeError("vllm exited during startup: " + log_path.read_text(errors="replace")[-4000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)  # noqa: S310
            return server, round(time.time() - started, 1)
        except OSError:
            if time.time() - started > 900:
                server.kill()
                raise RuntimeError("vllm not healthy after 15 minutes") from None
            time.sleep(5)


def _score(
    served: str, label: str, episodes: list, temperature: float, top_p: float, seed: int, out: Path = GATE
) -> dict:
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, CODE)
    from competition.sketch.http_policy import HTTPPolicy
    from competition.sketch.tasks import grade, play

    def one(episode):
        policy = HTTPPolicy("http://127.0.0.1:8000/v1", served, temperature, top_p, seed)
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

    with ThreadPoolExecutor(len(episodes)) as pool:
        rows = list(pool.map(one, episodes))
    with (out / f"eval-{label}-seed{seed}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    by_op: dict[str, list[bool]] = {}
    for row in rows:
        for op, ok in zip(row["ops"], row["edits"], strict=True):
            by_op.setdefault(op, []).append(ok)
    return {
        "episodes": len(rows),
        "passed": sum(r["success"] for r in rows),
        "pass_rate": round(sum(r["success"] for r in rows) / max(1, len(rows)), 4),
        "edits_by_gesture": {op: f"{sum(v)}/{len(v)}" for op, v in sorted(by_op.items())},
        "unrelated_unchanged": sum(r["unrelated_unchanged"] for r in rows),
        "mean_calls": round(sum(r["calls"] for r in rows) / max(1, len(rows)), 2),
        "invalid_calls": sum(r["errors"] for r in rows),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 2),
        "request_errors": sum(1 for r in rows if r["error"]),
        "first_error": next((r["error"] for r in rows if r["error"]), None),
        "first_messages": rows[0]["messages"][:6] if rows else None,
    }


@app.function(image=serve_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=60 * 60, **ONCE)
def evaluate(
    mode: str = "lora", models: str = "base,adapter", count: int = 20, temperature: float = 0.7,
    top_p: float = 0.8, seed: int = 0, run: str = "run",
) -> dict:  # fmt: skip
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_OFFLINE"] = "1"
    path = snapshot_download(MODEL, ignore_patterns=HF_IGNORE, local_files_only=True)
    episodes = [json.loads(line) for line in (DATA / "eval.jsonl").open(encoding="utf-8")][:count]
    wanted = models.split(",")
    results: dict = {}
    out_dir = GATE if run == "run" else GATE / run  # the gate's first results stay where they were written
    # (served name, label, model path, extra flags) per server launch; lora mode serves both from one server.
    if mode == "lora":
        lora = ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"{ADAPTER_NAME}={_adapter(run)}"]
        launches = [(path, MODEL, lora if "adapter" in wanted else [])]
        targets = [(MODEL, "base")] * ("base" in wanted) + [(ADAPTER_NAME, "adapter")] * ("adapter" in wanted)
        plan = [(launches[0], targets)]
    else:
        plan = []
        if "base" in wanted:
            plan.append(((path, MODEL, []), [(MODEL, "base")]))
        if "adapter" in wanted:
            plan.append(((str(MERGED), ADAPTER_NAME, []), [(ADAPTER_NAME, "adapter-merged")]))
    try:
        for (model_path, served, extra), targets in plan:
            server, startup_s = _start_vllm(
                model_path, served, extra, GATE / f"vllm-{mode}-{served.split('/')[-1]}.log"
            )
            results[f"startup_s:{served}"] = startup_s
            try:
                for name, label in targets:
                    results[label] = _score(name, label, episodes, temperature, top_p, seed, out_dir)
            finally:
                server.terminate()
                server.wait(timeout=60)
    finally:
        (out_dir / f"eval-summary-{mode}-seed{seed}.json").write_text(json.dumps(results, indent=1))
        volume.commit()
    return results


@app.local_entrypoint()
def main(stage: str, rows: int = 1000, resize: int = 0, mode: str = "lora", models: str = "base,adapter",
         count: int = 20, max_steps: int = 0, run: str = "run", full: bool = False, seed: int = 0) -> None:  # fmt: skip
    if stage == "inspect":
        report = inspect.remote(rows=rows, resize=resize)
        samples = report.pop("samples")
        print(json.dumps(report, indent=1))
        for sample in samples[:2]:
            print("---- RENDER (tail)\n" + sample["render"] + "\n---- TRAINED TOKENS\n" + sample["trained_text"])
    elif stage == "smoke-serve":
        print(json.dumps(smoke_serve.remote(), indent=1))
    elif stage == "train":
        report = train.remote(max_steps=max_steps, run=run, full=full)
        tail = report.pop("log_tail")
        print(json.dumps(report, indent=1))
        print("\n".join(tail))
    elif stage == "merge":
        print(json.dumps(merge.remote(), indent=1))
    elif stage == "evaluate":
        print(
            json.dumps(
                evaluate.remote(mode=mode, models=models, count=count, run=run, seed=seed), indent=1, default=str
            )
        )
    else:
        raise SystemExit("stage must be inspect, smoke-serve, train, merge or evaluate")
