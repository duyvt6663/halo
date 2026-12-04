"""Go/no-go gate: the sketch task on thinkingmachines/Inkling-2-Mini (track ft-inkling), trained with Halo, served with vLLM.

From the repository root (MODAL_IMAGE_BUILDER_VERSION=2025.06 is set below):

    uvx modal run competition/sketch/infra/gate_inkling.py --stage smoke      # CPU: both images, versions, registries
    uvx modal run competition/sketch/infra/gate_inkling.py --stage inspect    # CPU: download, Halo row map/render/labels
    uvx modal run competition/sketch/infra/gate_inkling.py --stage train      # one H200: LoRA SFT on the first 1,000 rows
    uvx modal run competition/sketch/infra/gate_inkling.py --stage export     # CPU: engine adapter / merged checkpoints
    uvx modal run competition/sketch/infra/gate_inkling.py --stage evaluate   # one H200: vLLM, 20 episodes, base+adapter

Everything is written under /mnt/halo/sketch/gates/inkling/ on the halo-sketch-gate Volume. Every function runs one
container with no retries and a hard timeout, so a startup failure cannot loop.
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

MODEL = "thinkingmachines/Inkling-2-Mini"
ROOT = Path("/mnt/halo")
DATA = ROOT / "sketch" / "data"
GATE = ROOT / "sketch" / "gates" / "inkling"
ROWS = GATE / "data" / "train1k.jsonl"
RUN = GATE / "run"
CODE = "/opt/sketch"
HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/nonexistent")
ONCE = {"max_containers": 1, "retries": 0}
TRAIN_ROWS = 1000
MAX_LENGTH = 4096
# The Halo recipe's allocator cap (examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml: an H200 capped at 94 GiB).
CUDA_CAP_GIB = 94
ATTENTION_TARGETS = (
    r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)

app = modal.App("halo-gate-inkling")
volume = modal.Volume.from_name("halo-sketch-gate", create_if_missing=True, version=2)
ENV = {
    "HF_HOME": "/mnt/halo/hf",
}
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            **ENV,
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(HERE), f"{CODE}/competition", ignore=["**/__pycache__", "**/data/**"])
)


def _vllm_image(ref: str) -> modal.Image:
    # Halo's vLLM images put a sitecustomize.py on PYTHONPATH that hides Modal's runtime deps, so modal is installed
    # into the image and PYTHONPATH left alone (modal_sketch.py serve_image, whitecircle/halo#350).
    return (
        modal.Image.from_registry(
            ref, setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python']
        )
        .entrypoint([])
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .env(ENV)
        .add_local_dir(str(HERE), f"{CODE}/competition", ignore=["**/__pycache__", "**/data/**"])
    )


# Halo's Inkling 2 build (human-docs/installation.md), and upstream's nightly, which the vLLM recipe names for Mini.
halo_vllm_image = _vllm_image("public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0")
nightly_vllm_image = _vllm_image("vllm/vllm-openai:nightly")


def _run(code: str, timeout: int = 900) -> dict:
    """A snippet in a fresh interpreter, so one failing probe does not stop the others."""
    import subprocess

    proc = subprocess.run(["python3", "-c", code], capture_output=True, text=True, timeout=timeout)
    return {"rc": proc.returncode, "out": proc.stdout[-20000:], "err": proc.stderr[-3000:]}


# Stage: smoke (CPU).

TRAIN_PROBE = r"""
import json, transformers, torch
print("transformers", transformers.__version__, "torch", torch.__version__)
import transformers.models.inkling2_loop.modeling_inkling2_loop as m
import inspect
print("classes", [n for n, c in vars(m).items() if inspect.isclass(c) and n.startswith("Inkling2Loop")])
print("get_image_features on", [n for n, c in vars(m).items() if inspect.isclass(c) and "get_image_features" in vars(c)])
from transformers import conversion_mapping as cm
for name in dir(cm):
    obj = getattr(cm, name)
    if isinstance(obj, dict) and any("inkling" in str(k) for k in obj):
        for k, v in obj.items():
            if "inkling" in str(k):
                print("MAPPING", name, k, repr(v)[:3000])
import halo
print("halo", getattr(halo, "__version__", "?"))
from halo.models.moe.family_specs import find_moe_family_spec_for_config
"""

VLLM_PROBE = r"""
import vllm, importlib, inspect
print("vllm", vllm.__version__)
from vllm import ModelRegistry
archs = [a for a in ModelRegistry.get_supported_archs() if "nkling" in a]
print("archs", archs)
try:
    from vllm.tool_parsers import ToolParserManager
except Exception:
    from vllm.entrypoints.openai.tool_parsers import ToolParserManager
print("tool parsers", [p for p in ToolParserManager.list_registered() if "nkling" in p] if hasattr(ToolParserManager, "list_registered") else sorted(k for k in getattr(ToolParserManager, "tool_parsers", {}) if "nkling" in k))
try:
    from vllm.reasoning import ReasoningParserManager
    rp = ReasoningParserManager.list_registered() if hasattr(ReasoningParserManager, "list_registered") else list(getattr(ReasoningParserManager, "reasoning_parsers", {}))
    print("reasoning parsers", [p for p in rp if "nkling" in p])
except Exception as e:
    print("reasoning parsers ?", e)
from vllm.model_executor.models.interfaces import SupportsLoRA
for a in archs:
    try:
        cls = ModelRegistry._try_load_model_cls(a)
        print(a, cls.__module__, "SupportsLoRA", issubclass(cls, SupportsLoRA),
              "packed", getattr(cls, "packed_modules_mapping", None))
        mapper = getattr(cls, "hf_to_vllm_mapper", None)
        print("  mapper", mapper)
    except Exception as e:
        print(a, "load failed", repr(e)[:500])
"""


@app.function(image=train_image, cpu=4, memory=16384, timeout=20 * 60, **ONCE)
def smoke_train() -> dict:
    return _run(TRAIN_PROBE)


@app.function(image=halo_vllm_image, cpu=4, memory=16384, timeout=20 * 60, **ONCE)
def smoke_halo_vllm() -> dict:
    return _run(VLLM_PROBE)


@app.function(image=nightly_vllm_image, cpu=4, memory=16384, timeout=20 * 60, **ONCE)
def smoke_nightly_vllm() -> dict:
    return _run(VLLM_PROBE)


@app.function(image=train_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, timeout=30 * 60, **ONCE)
def probe_train(code: str) -> dict:
    return _run(code, timeout=1700)


@app.function(image=nightly_vllm_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=20 * 60, **ONCE)
def probe_nightly(code: str) -> dict:
    return _run(code)


# Stage: inspect (CPU).


def _dirs() -> None:
    for path in (ROOT / "hf" / "datasets", ROOT / "tmp", GATE / "data", RUN):
        path.mkdir(parents=True, exist_ok=True)


def _canonical_arguments(line: str) -> str:
    """The row with every tool call's arguments as a mapping, which Inkling's template requires (it raises on a JSON
    string). Used only if Halo's own render does not already canonicalize them."""
    row = json.loads(line)
    messages = json.loads(row["messages"])
    for message in messages:
        for call in message.get("tool_calls") or []:
            if isinstance(call["function"].get("arguments"), str):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"] or "{}")
    return json.dumps({**row, "messages": json.dumps(messages)})


@app.function(image=train_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=60 * 60, **ONCE)
def inspect_rows(limit: int = TRAIN_ROWS) -> dict:
    """Halo's own VLM row map, render, processor and label masking (VLMDataCollator) on the first rows, on CPU."""
    import sys
    import time

    sys.path.insert(0, "/workspace")
    _dirs()
    started = time.time()
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(MODEL)
    download_s = time.time() - started
    volume.commit()

    from transformers import AutoConfig, AutoProcessor, GenerationConfig

    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor

    with (DATA / "train.jsonl").open(encoding="utf-8") as source:
        lines = [next(source).rstrip("\n") for _ in range(TRAIN_ROWS)]
    processor = AutoProcessor.from_pretrained(MODEL)
    tokenizer = processor.tokenizer
    collator = VLMDataCollator(
        processor,
        tokenizer,
        MAX_LENGTH,
        train_on_completions_only=True,
        response_prompt_template="<|message_model|>",
        model_config=AutoConfig.from_pretrained(MODEL),
        generation_config=GenerationConfig.from_pretrained(MODEL),
    )
    process_row = build_vlm_row_processor("messages", tools_field="tools")
    image_ids = set(collator.image_token_ids)

    def collate(line: str):
        return collator([process_row(json.loads(line))])

    conversion = "none"
    try:
        collate(lines[0])
    except Exception as exc:  # noqa: BLE001 - the template's refusal of string arguments, if Halo passes them through
        first_error = f"{type(exc).__name__}: {exc}"[:600]
        lines = [_canonical_arguments(line) for line in lines]
        collate(lines[0])
        conversion = f"tool-call arguments parsed to mappings (raw rows failed: {first_error})"
    ROWS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    volume.commit()

    stats, errors, sample = [], [], None
    for index, line in enumerate(lines[:limit]):
        try:
            batch = collate(line)
        except Exception as exc:  # noqa: BLE001 - report every failing row
            errors.append(f"row {index}: {type(exc).__name__}: {str(exc)[:300]}")
            continue
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        stats.append(
            {
                "total": len(ids),
                "image": sum(token in image_ids for token in ids),
                "trained": sum(label != -100 for label in labels),
            }
        )
        if sample is None:
            spans, current = [], []
            for token, label in zip(ids, labels, strict=True):
                if label != -100:
                    current.append(token)
                elif current:
                    spans.append(tokenizer.decode(current))
                    current = []
            if current:
                spans.append(tokenizer.decode(current))
            text = tokenizer.decode([t for t in ids if t not in image_ids])
            sample = {
                "keys": {k: list(v.shape) for k, v in batch.items() if hasattr(v, "shape")},
                "vision_values": {
                    k: v.tolist()
                    for k, v in batch.items()
                    if k not in ("input_ids", "attention_mask", "labels") and hasattr(v, "numel") and v.numel() <= 16
                },
                "text_without_image_tokens": text[:4000],
                "trained_spans": spans,
            }

    def spread(key: str) -> list:
        values = sorted(s[key] for s in stats)
        return [values[0], round(sum(values) / len(values), 1), values[len(values) // 2], values[-1]] if values else []

    return {
        "snapshot": snapshot,
        "download_s": round(download_s, 1),
        "row_conversion": conversion,
        "rows_checked": min(limit, len(lines)),
        "rendered": len(stats),
        "over_max_length": sum(s["total"] > MAX_LENGTH for s in stats),
        "tokens_min_mean_median_max": spread("total"),
        "image_tokens_min_mean_median_max": spread("image"),
        "trained_tokens_min_mean_median_max": spread("trained"),
        "total_tokens": sum(s["total"] for s in stats),
        "errors": errors[:8],
        "sample": sample,
        "seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------- train (one H200)

SFT_CONFIG = {
    # The model recipe, examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml (agent-docs/models/inkling2.md#inkling-2-mini)
    "model_name_or_path": MODEL,
    "pad_token": "<|endoftext|>",  # the release names no pad token
    "moe_balancing": "none",  # the experts are frozen
    "use_peft": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "lora_target_modules": ATTENTION_TARGETS,  # text tower attention only; the vision tower also names q/k/v_proj
    "conversation_field": "messages",
    "tools_field": "tools",
    "assistant_message_template": "<|message_model|>",  # the release's template opens each assistant message with it
    "train_on_completions_only": True,
    "bf16": True,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": True},
    # The gate's shape: unpacked rows, 1,000 rows once, 8 rows per optimizer step = 125 steps.
    "packing": False,
    "padding_free": False,
    "max_length": MAX_LENGTH,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 1.0,
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 12,
    "seed": 42,
    "remove_unused_columns": False,
    "dataloader_num_workers": 4,
    "enable_efficiency_metrics": True,
    "eval_strategy": "no",
    "save_strategy": "steps",
    "save_steps": 125,
    "save_total_limit": 1,
    "save_only_model": True,
    "logging_steps": 5,
    "logging_first_step": True,
    "report_to": "none",
}

# Runs sft.py in this process after capping the CUDA caching allocator (the recipe's 94 GiB), and counts the vision
# tower's calls, so the run shows the images reach it.
LAUNCHER = r"""
import atexit, os, runpy, sys, torch
cap = float(os.environ["GATE_CUDA_CAP_GIB"]) * 2**30
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
print(f"[gate] allocator capped at {cap / 2**30:.0f} GiB of {total / 2**30:.0f} GiB", flush=True)
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
calls = {"n": 0, "tokens": 0}
original = loop.Inkling2LoopModel.get_image_features
def counted(self, *args, **kwargs):
    out = original(self, *args, **kwargs)
    first = out[0] if isinstance(out, (tuple, list)) else getattr(out, "pooler_output", None)
    if first is None and hasattr(out, "last_hidden_state"):
        first = out.last_hidden_state
    if isinstance(first, (tuple, list)):
        first = first[0]
    calls["n"] += 1
    shape = tuple(first.shape) if hasattr(first, "shape") else type(out).__name__
    if calls["n"] <= 3 or calls["n"] % 250 == 0:
        print(f"[gate] vision tower call {calls['n']}: features {shape}", flush=True)
    return out
loop.Inkling2LoopModel.get_image_features = counted
atexit.register(lambda: print(f"[gate] vision tower calls total {calls['n']}", flush=True))
sys.argv = ["scripts/training/sft.py", sys.argv[1]]
runpy.run_path("scripts/training/sft.py", run_name="__main__")
"""


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=80 * 60, **ONCE)
def train() -> dict:
    import subprocess
    import threading
    import time

    import yaml

    _dirs()
    rows = sum(1 for _ in ROWS.open(encoding="utf-8"))
    out_dir = RUN / "model"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"{out_dir} is not empty; remove it to retrain")
    config = {**SFT_CONFIG, "dataset": str(ROWS), "output_dir": str(out_dir)}
    config_path = RUN / "sft.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    log_path = RUN / "train.log"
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
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            ["python", "-c", LAUNCHER, str(config_path)],
            cwd="/workspace",
            env={**os.environ, "GATE_CUDA_CAP_GIB": str(CUDA_CAP_GIB)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        returncode = proc.wait()
    wall_s = time.time() - started
    stop.set()
    volume.commit()
    lines = log_path.read_text(errors="replace").splitlines()
    keys = (
        "[gate]",
        "loss",
        "train_runtime",
        "tokens",
        "step_time",
        "memory",
        "Dropp",
        "drop",
        "reject",
        "kept",
        "rows",
    )
    return {
        "rows": rows,
        "returncode": returncode,
        "wall_s": round(wall_s, 1),
        "nvidia_smi_peak_mib": peak["mib"],
        "files": sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())[:40]
        if out_dir.exists()
        else [],
        "metric_lines": [line for line in lines if any(key in line for key in keys)][-150:],
        "log_tail": lines[-50:],
    }


# Stage: export (CPU).

# transformers' inkling2 / inkling2_loop_text conversion: the release's attention linears and the live tree's.
LIVE_TO_RELEASE = (
    ("model.language_model.layers.", "model.llm.layers."),
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
)


def _checkpoint() -> Path:
    checkpoints = sorted((RUN / "model").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint under {RUN / 'model'}")
    return checkpoints[-1]


@app.function(image=train_image, cpu=16, memory=98304, volumes={"/mnt/halo": volume}, timeout=60 * 60, **ONCE)
def export() -> dict:
    """The trained adapter in the forms vLLM can take: Halo's engine export (expected refused for Mini), the adapter
    renamed to the release's module names (vLLM's Inkling 2 LoRA reads those), and the release with the attention
    deltas folded into its bf16 attention weights (experts untouched, still NVFP4/MXFP8)."""
    import shutil
    import subprocess
    import sys

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, "/workspace")
    report: dict = {}
    checkpoint = _checkpoint()
    report["checkpoint"] = str(checkpoint)
    adapter_config = json.loads((checkpoint / "adapter_config.json").read_text())
    report["adapter_config"] = {k: adapter_config.get(k) for k in ("r", "lora_alpha", "target_modules", "use_rslora")}

    halo_dir = GATE / "engine-adapter-halo"
    shutil.rmtree(halo_dir, ignore_errors=True)
    proc = subprocess.run(
        ["python", "scripts/after_training/export_engine_adapter.py", "--adapter_dir", str(checkpoint),
         "--output_dir", str(halo_dir)],
        cwd="/workspace", capture_output=True, text=True,
    )  # fmt: skip
    report["halo_export"] = {"rc": proc.returncode, "tail": (proc.stdout + proc.stderr)[-2500:]}

    tensors = load_file(str(checkpoint / "adapter_model.safetensors"))
    renamed, unmapped = {}, []
    for key, tensor in tensors.items():
        new = key
        for old, rep in LIVE_TO_RELEASE:
            new = new.replace(old, rep)
        if ".attn.w" not in new or "model.llm.layers." not in new:
            unmapped.append(key)
        renamed[new] = tensor.contiguous()
    report["adapter_tensors"] = len(tensors)
    report["unmapped"] = unmapped[:10]
    report["sample_keys"] = sorted(renamed)[:6]

    snapshot = Path(snapshot_download(MODEL))
    shard = snapshot / "model-00001-of-00001.safetensors"
    scale = adapter_config["lora_alpha"] / adapter_config["r"]
    with safe_open(str(shard), "pt") as release:
        shape_errors = []
        for key, tensor in renamed.items():
            module = key.split(".lora_")[0].removeprefix("base_model.model.")
            target = release.get_slice(f"{module}.weight").get_shape()
            if ".lora_A." in key and tensor.shape[1] != target[1]:
                shape_errors.append(f"{key} {list(tensor.shape)} vs {target}")
            if ".lora_B." in key and tensor.shape[0] != target[0]:
                shape_errors.append(f"{key} {list(tensor.shape)} vs {target}")
    report["shape_errors"] = shape_errors[:10]
    if unmapped or shape_errors:
        return report

    engine_dir = GATE / "engine-adapter"
    shutil.rmtree(engine_dir, ignore_errors=True)
    engine_dir.mkdir(parents=True)
    save_file(renamed, str(engine_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    engine_config = {
        **adapter_config,
        "base_model_name_or_path": MODEL,
        "target_modules": ["wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud"],
    }
    engine_config.pop("exclude_modules", None)
    (engine_dir / "adapter_config.json").write_text(json.dumps(engine_config, indent=1))
    report["engine_adapter"] = str(engine_dir)

    # The release with W += scale * B @ A on each adapted attention weight, written whole (vLLM reads every tensor of
    # each indexed file, so a second file holding the same names would load twice).
    patched_dir = GATE / "patched-release"
    shutil.rmtree(patched_dir, ignore_errors=True)
    patched_dir.mkdir(parents=True)
    pairs = {}
    for key, tensor in renamed.items():
        module = key.split(".lora_")[0].removeprefix("base_model.model.")
        pairs.setdefault(module, {})["A" if ".lora_A." in key else "B"] = tensor
    state, max_delta = {}, 0.0
    with safe_open(str(shard), "pt") as release:
        metadata = release.metadata()
        for key in release.keys():  # noqa: SIM118 - safe_open is not iterable
            weight = release.get_tensor(key)
            module = key.removesuffix(".weight")
            if module in pairs:
                delta = scale * (pairs[module]["B"].float() @ pairs[module]["A"].float())
                max_delta = max(max_delta, float(delta.abs().max()))
                weight = (weight.float() + delta).to(weight.dtype)
            state[key] = weight
    save_file(state, str(patched_dir / shard.name), metadata=metadata)
    for path in snapshot.iterdir():
        if path.name != shard.name and path.is_file():
            shutil.copy(path, patched_dir / path.name)
    del state
    report["patched_release"] = {"dir": str(patched_dir), "modules": len(pairs), "max_abs_delta": max_delta}
    report["release_has_mtp_in_index"] = "mtp" in (snapshot / "model.safetensors.index.json").read_text()
    volume.commit()
    return report


# ---------------------------------------------------------------- evaluate (one H200, upstream vLLM nightly)


def _serve(model: str, log_path: Path, extra: list[str], served_name: str | None = None, budget_s: int = 1200):
    import subprocess
    import time
    import urllib.request

    command = [
        "vllm", "serve", model, "--port", "8000", "--max-model-len", "16384", "--max-num-seqs", "32",
        "--gpu-memory-utilization", "0.6", "--limit-mm-per-prompt", json.dumps({"image": 1}),
        "--enable-auto-tool-choice", "--tool-call-parser", "inkling", "--reasoning-parser", "inkling",
        *(["--served-model-name", served_name] if served_name else []), *extra,
    ]  # fmt: skip
    log = log_path.open("w")
    log.write(" ".join(command) + "\n")
    log.flush()
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    started = time.time()
    while True:
        if server.poll() is not None:
            return None, round(time.time() - started, 1), log_path.read_text(errors="replace")[-3000:]
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)  # noqa: S310
            return server, round(time.time() - started, 1), None
        except OSError:
            if time.time() - started > budget_s:
                server.kill()
                return None, round(time.time() - started, 1), "not healthy in time: " + log_path.read_text()[-2000:]
            time.sleep(5)


def _stop(server) -> None:
    import time

    if server is None:
        return
    server.terminate()
    try:
        server.wait(timeout=60)
    except Exception:  # noqa: BLE001
        server.kill()
    time.sleep(5)


def _episodes(model: str, label: str, episodes: list, temperature: float, top_p: float, seed: int, out_dir: Path):
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, CODE)
    from competition.sketch.http_policy import HTTPPolicy
    from competition.sketch.tasks import grade, play

    def one(episode):
        policy = HTTPPolicy("http://127.0.0.1:8000/v1", model, temperature, top_p, seed)
        t0 = time.time()
        try:
            played = play(episode, policy)
            outcome = grade(episode, played["scene"])
            error = None
        except Exception as exc:  # noqa: BLE001 - a failed request scores as a failed episode
            played, outcome, error = (
                {"calls": 0, "errors": 1, "messages": []},
                {"success": False, "edits": [False] * len(episode["edits"]), "unrelated_unchanged": False},
                repr(exc)[:400],
            )
        return {
            "id": episode["id"], "ops": [op["op"] for op in episode["edits"]], **outcome,
            "calls": played["calls"], "errors": played["errors"], "tokens": policy.completion_tokens,
            "seconds": round(time.time() - t0, 2), "error": error,
            "messages": [m for m in played["messages"] if m["role"] != "user"],
        }  # fmt: skip

    with ThreadPoolExecutor(len(episodes)) as pool:
        rows = list(pool.map(one, episodes))
    with (out_dir / f"eval-{label}.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    by_op: dict[str, list[bool]] = {}
    for row in rows:
        for op, ok in zip(row["ops"], row["edits"], strict=True):
            by_op.setdefault(op, []).append(ok)
    return {
        "episodes": len(rows),
        "passed": sum(r["success"] for r in rows),
        "pass_rate": round(sum(r["success"] for r in rows) / max(1, len(rows)), 4),
        "per_gesture": {op: f"{sum(v)}/{len(v)}" for op, v in sorted(by_op.items())},
        "unrelated_unchanged": sum(r["unrelated_unchanged"] for r in rows),
        "mean_calls": round(sum(r["calls"] for r in rows) / max(1, len(rows)), 2),
        "invalid_calls": sum(r["errors"] for r in rows),
        "mean_completion_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 2),
        "request_errors": [r["error"] for r in rows if r["error"]][:3],
        "n_request_errors": sum(1 for r in rows if r["error"]),
        "first_reply": (rows[0]["messages"][1:2] or [None])[0],
    }


def _greedy_probe(model: str, episode: dict) -> str:
    """One greedy first turn, to show whether the served adapter changes the output."""
    import sys
    import urllib.request

    sys.path.insert(0, CODE)
    from competition.sketch.tasks import SYSTEM_PROMPT, TOOLS, user_message

    body = {
        "model": model, "messages": [{"role": "system", "content": SYSTEM_PROMPT}, user_message(episode)],
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 200,
    }  # fmt: skip
    request = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )  # fmt: skip
    try:
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            message = json.loads(response.read())["choices"][0]["message"]
        return json.dumps({k: message.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")})[
            :800
        ]
    except Exception as exc:  # noqa: BLE001
        return f"error {exc!r}"[:500]


@app.function(image=nightly_vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=75 * 60, **ONCE)
def evaluate(
    count: int = 20, temperature: float = 0.7, top_p: float = 0.8, seed: int = 0, crosscheck: bool = False
) -> dict:
    import time

    import vllm

    started = time.time()
    out_dir = GATE / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = [json.loads(line) for line in (DATA / "eval.jsonl").open(encoding="utf-8")][:count]
    report: dict = {"vllm": vllm.__version__, "episodes": count, "serving": {}, "results": {}}
    engine_dir = GATE / "engine-adapter"
    patched_dir = GATE / "patched-release"
    adapter_served = False
    try:
        # 1. The base with the adapter as a LoRA module (release names, attention targets packed into qkvr).
        server = None
        if engine_dir.exists():
            lora_args = ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1",
                         "--lora-target-modules", "qkvr", "wo_ud", "--lora-modules", f"sketch={engine_dir}"]  # fmt: skip
            server, seconds, error = _serve(MODEL, out_dir / "vllm-lora.log", lora_args)
            report["serving"]["lora_server"] = {"startup_s": seconds, "error": error}
        if server is None:
            server, seconds, error = _serve(MODEL, out_dir / "vllm-base.log", [])
            report["serving"]["base_server"] = {"startup_s": seconds, "error": error}
            if server is None:
                return report
        report["probe_base"] = _greedy_probe(MODEL, episodes[0])
        report["results"]["base"] = _episodes(MODEL, "base", episodes, temperature, top_p, seed, out_dir)
        if "lora_server" in report["serving"] and report["serving"]["lora_server"]["error"] is None:
            report["probe_lora"] = _greedy_probe("sketch", episodes[0])
            lora = _episodes("sketch", "adapter-lora", episodes, temperature, top_p, seed, out_dir)
            report["results"]["adapter_lora"] = lora
            adapter_served = lora["n_request_errors"] < len(episodes)
        _stop(server)
        server = None
        # 2. The merged form vLLM can read: the release with the attention deltas folded in (bf16 experts are refused).
        if (not adapter_served or crosscheck) and patched_dir.exists():
            server, seconds, error = _serve(str(patched_dir), out_dir / "vllm-patched.log", [], served_name="patched")
            report["serving"]["patched_release_server"] = {"startup_s": seconds, "error": error}
            if server is not None:
                report["probe_patched"] = _greedy_probe("patched", episodes[0])
                report["results"]["adapter_patched_release"] = _episodes(
                    "patched", "adapter-patched", episodes, temperature, top_p, seed, out_dir
                )
                _stop(server)
                server = None
    finally:
        _stop(server)
        report["gpu_minutes"] = round((time.time() - started) / 60, 1)
        (out_dir / "summary.json").write_text(json.dumps(report, indent=1))
        volume.commit()
    return report


@app.local_entrypoint()
def main(
    stage: str,
    code: str = "",
    image: str = "nightly",
    limit: int = TRAIN_ROWS,
    crosscheck: bool = False,
    gpu: str = "H200",
) -> None:
    if stage == "inspect":
        report = inspect_rows.remote(limit=limit)
        sample = report.pop("sample")
        print(json.dumps(report, indent=1))
        print(json.dumps(sample, indent=1))
    elif stage == "train":
        report = train.remote()
        tail = report.pop("log_tail")
        print(json.dumps(report, indent=1))
        print("\n".join(tail))
    elif stage == "export":
        print(json.dumps(export.remote(), indent=1))
    elif stage == "evaluate":
        # B200 if the H200 kernels fail (vllm-project/vllm#69046 reports missing Hopper kernels in the Mini image).
        print(json.dumps(evaluate.with_options(gpu=gpu).remote(crosscheck=crosscheck), indent=1))
    elif stage == "probe":
        report = (probe_nightly if image == "nightly" else probe_train).remote(Path(code).read_text())
        print("rc", report["rc"])
        print(report["out"])
        print(report["err"])
    elif stage == "smoke":
        for name, fn in (("train", smoke_train), ("halo_vllm", smoke_halo_vllm), ("nightly_vllm", smoke_nightly_vllm)):
            print(f"===== {name}")
            try:
                report = fn.remote()
                print("rc", report["rc"])
                print(report["out"])
                print(report["err"][-2000:])
            except Exception as exc:  # noqa: BLE001 - report every image, not just the first
                print("FAILED", repr(exc)[:2000])
    else:
        raise SystemExit(f"unknown stage {stage}")
