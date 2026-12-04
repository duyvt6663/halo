"""Go/no-go gate: LoRA SFT of Qwen3-VL-4B-Instruct on image + tool-call rows with Halo 1.3.0 on one Modal H100.

Generate the fixture first, then run from the repository root:

    python competition/sketch/infra/fixture.py --out /tmp/sketch-fixture.jsonl --rows 64
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/modal_sft.py \
        --fixture /tmp/sketch-fixture.jsonl --stage all

``--stage inspect`` runs only the CPU check (Halo's own VLM row map, render and processor on every row, plus the
model download into the Volume); ``--stage train`` only the H100 run. The job runs the Halo the image holds at
/workspace (1.3.0), whose VLM row map, render and collator match this checkout.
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

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ROOT = Path("/mnt/halo")
RUN_DIR = ROOT / "sketch-gate"
FIXTURE = RUN_DIR / "fixture.jsonl"
OUTPUT_DIR = RUN_DIR / "qwen3vl-4b-lora"
MAX_LENGTH = 4096

app = modal.App("halo-sketch-vlm-sft")
image = (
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
)
volume = modal.Volume.from_name("halo-sketch-gate", create_if_missing=True, version=2)

SFT_CONFIG = {
    "model_name_or_path": MODEL,
    "dataset": str(FIXTURE),
    "conversation_field": "messages",
    "tools_field": "tools",
    "assistant_message_template": "<|im_start|>assistant\n",
    "train_on_completions_only": True,
    "eos_token": "<|im_end|>",
    "pad_token": "<|endoftext|>",
    # LoRA r16 on every linear layer of the language model. Qwen3-VL's vision blocks name theirs qkv / proj /
    # linear_fc1 / linear_fc2, so these names reach only the text tower; adapters freeze the base, tower included.
    "use_peft": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "bf16": True,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 1,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 3,
    "seed": 42,
    "max_steps": 30,
    "max_length": MAX_LENGTH,
    "packing": False,
    "padding_free": False,
    "remove_unused_columns": False,
    "dataloader_num_workers": 0,
    "enable_efficiency_metrics": True,
    "output_dir": str(OUTPUT_DIR),
    "eval_strategy": "no",
    "save_strategy": "steps",
    "save_steps": 30,
    "save_total_limit": 1,
    "save_only_model": True,
    "logging_steps": 1,
    "logging_first_step": True,
    "report_to": "none",
}


def _dirs() -> None:
    for sub in ("hf/datasets", "tmp", "sketch-gate"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=30 * 60)
def inspect_rows(fixture_text: str) -> dict:
    """Halo's own VLM row map, render and processor on every row, on CPU: rows that fit, text vs image tokens."""
    import sys
    import time

    sys.path.insert(0, "/workspace")
    _dirs()
    FIXTURE.write_text(fixture_text)
    started = time.time()
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)
    download_s = time.time() - started

    from transformers import AutoProcessor

    from halo.data.pipeline.vlm_rows import build_vlm_row_processor
    from halo.data.vlm_render import render_vlm_training_text, run_vlm_processor, vlm_row_template_kwargs

    processor = AutoProcessor.from_pretrained(MODEL)
    tokenizer = processor.tokenizer
    eos_ids = frozenset({tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id})
    image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    process_row = build_vlm_row_processor("messages", tools_field="tools")

    stats, errors, sample = [], [], None
    for index, line in enumerate(fixture_text.splitlines()):
        row = json.loads(line)
        try:
            mapped = process_row(row)
            text = render_vlm_training_text(
                processor, tokenizer, mapped["history"], eos_ids, **vlm_row_template_kwargs(mapped)
            )
            text_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            encoded = run_vlm_processor(processor, [text], [mapped["images"]])
            ids = encoded["input_ids"][0].tolist()
            stats.append(
                {
                    "text_tokens": text_tokens,
                    "total_tokens": len(ids),
                    "image_tokens": sum(1 for token in ids if token == image_token_id),
                    "grid_thw": encoded["image_grid_thw"].tolist(),
                }
            )
            if sample is None:
                sample = text
        except Exception as exc:  # noqa: BLE001  report every failing row, not just the first
            errors.append(f"row {index}: {type(exc).__name__}: {exc}")
    volume.commit()
    totals = [s["total_tokens"] for s in stats]
    return {
        "download_s": round(download_s, 1),
        "rows": len(fixture_text.splitlines()),
        "rendered": len(stats),
        "fit_max_length": sum(t <= MAX_LENGTH for t in totals),
        "total_tokens_min_mean_max": [min(totals), sum(totals) / len(totals), max(totals)] if totals else None,
        "image_tokens_per_row": sorted({s["image_tokens"] for s in stats}),
        "grid_thw": stats[0]["grid_thw"] if stats else None,
        "errors": errors[:5],
        "sample_render": sample,
    }


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=40 * 60)
def train(fixture_text: str) -> dict:
    import subprocess
    import threading
    import time

    import yaml

    _dirs()
    FIXTURE.write_text(fixture_text)
    config_path = RUN_DIR / "sft.yaml"
    config_path.write_text(yaml.safe_dump(SFT_CONFIG, sort_keys=False))
    log_path = RUN_DIR / "train.log"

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
            time.sleep(1)

    threading.Thread(target=poll_gpu, daemon=True).start()
    started = time.time()
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            ["python", "scripts/training/sft.py", str(config_path)],
            cwd="/workspace",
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

    lines = log_path.read_text().splitlines()
    keys = ("rejected", "Dropping", "over-length", "train_runtime", "tokens_per_second", "step_time", "peak", "memory")
    return {
        "returncode": returncode,
        "wall_s": round(wall_s, 1),
        "nvidia_smi_peak_mib": peak["mib"],
        "adapter_files": sorted(p.name for p in OUTPUT_DIR.rglob("*") if p.is_file())[:40]
        if OUTPUT_DIR.exists()
        else [],
        "metric_lines": [line for line in lines if any(key in line for key in keys)][-80:],
        "log_tail": lines[-60:],
    }


@app.local_entrypoint()
def main(fixture: str, stage: str = "all") -> None:
    text = Path(fixture).read_text()
    if stage in ("all", "inspect"):
        report = inspect_rows.remote(text)
        sample = report.pop("sample_render")
        print("INSPECT", json.dumps(report, indent=1))
        print("SAMPLE RENDER (first 3000 chars)\n", (sample or "")[:3000])
        if report["errors"] or not report["fit_max_length"]:
            raise SystemExit("inspect failed; not training")
    if stage in ("all", "train"):
        report = train.remote(text)
        print("TRAIN", json.dumps({k: v for k, v in report.items() if k != "log_tail"}, indent=1))
        print("LOG TAIL\n" + "\n".join(report["log_tail"]))
        if report["returncode"] != 0:
            raise SystemExit(report["returncode"])
