"""The sketch task on Modal: prepare rows from Crello, train Qwen3-VL-4B with Halo, evaluate base and adapter with vLLM.

From the repository root:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/modal_sketch.py --stage prepare
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/modal_sketch.py --stage train --run sft-v1
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/modal_sketch.py --stage evaluate \
        --run sft-v1 --seeds 0,1,2

prepare downloads Crello shards from the Hub on Modal's network, writes Halo SFT rows (train.jsonl) and evaluation
episodes from Crello's official test split (eval.jsonl) to the Volume. train runs Halo's sft.py on one H100.
evaluate serves the base model and the run's adapter with vLLM in one container and scores both. Every GPU function
runs one container with no retries, so a startup failure cannot loop.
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

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ROOT = Path("/mnt/halo")
DATA = ROOT / "sketch" / "data"
RUNS = ROOT / "sketch" / "runs"
CODE = "/opt/sketch"
# The competition package, added to the images from this machine; inside a container the image is already built.
HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/nonexistent")
ONCE = {"max_containers": 1, "retries": 0}

app = modal.App("halo-sketch")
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
# image installs modal itself. PYTHONPATH is left alone to keep Halo's vLLM patches; the code path is added at run time.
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
TRAIN_SHARDS = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)  # shard 1 is the local preview baseline's held-out set
TEST_SHARDS = (0, 1)


def _shard_rows(shard: int, per_design: int, seed: int) -> dict:
    import sys

    sys.path.insert(0, CODE)
    from huggingface_hub import hf_hub_download

    from competition.sketch.crello import iter_designs
    from competition.sketch.tasks import build_episode, training_row

    path = hf_hub_download("cyberagent/crello", f"data/train-{shard:05d}-of-00031.parquet", repo_type="dataset")
    out_path = DATA / f"train-{shard:02d}.jsonl"
    rows = designs = 0
    gestures: dict[str, int] = {}
    with out_path.open("w", encoding="utf-8") as out:
        for design in iter_designs(path):
            designs += 1
            for index in range(per_design):
                episode = build_episode(design, index, seed)
                if episode is None:
                    continue
                out.write(json.dumps(training_row(episode)) + "\n")
                rows += 1
                for op in episode["edits"]:
                    gestures[op["op"]] = gestures.get(op["op"], 0) + 1
    return {"shard": shard, "designs": designs, "rows": rows, "gestures": gestures}


@app.function(image=train_image, cpu=12, memory=49152, volumes={"/mnt/halo": volume}, timeout=90 * 60, **ONCE)
def prepare(per_design: int = 2, eval_count: int = 200, seed: int = 42) -> dict:
    import sys
    from concurrent.futures import ProcessPoolExecutor

    sys.path.insert(0, CODE)
    from huggingface_hub import hf_hub_download

    from competition.sketch.crello import iter_designs
    from competition.sketch.tasks import build_episode, eval_record

    for sub in ("hf/datasets", "tmp"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(TRAIN_SHARDS)) as pool:
        shards = list(
            pool.map(_shard_rows, TRAIN_SHARDS, [per_design] * len(TRAIN_SHARDS), [seed] * len(TRAIN_SHARDS))
        )
    with (DATA / "train.jsonl").open("w", encoding="utf-8") as out:
        for shard in TRAIN_SHARDS:
            part = DATA / f"train-{shard:02d}.jsonl"
            out.write(part.read_text(encoding="utf-8"))
            part.unlink()
    made = 0
    with (DATA / "eval.jsonl").open("w", encoding="utf-8") as out:
        for shard in TEST_SHARDS:
            test = hf_hub_download("cyberagent/crello", f"data/test-{shard:05d}-of-00004.parquet", repo_type="dataset")
            for design in iter_designs(test):
                episode = build_episode(design, 0, seed + 1000)
                if episode is None:
                    continue
                out.write(json.dumps(eval_record(episode)) + "\n")
                made += 1
                if made >= eval_count:
                    break
            if made >= eval_count:
                break
    volume.commit()
    return {"shards": shards, "train_rows": sum(s["rows"] for s in shards), "eval_episodes": made}


SFT_BASE = {
    "model_name_or_path": MODEL,
    "conversation_field": "messages",
    "tools_field": "tools",
    "assistant_message_template": "<|im_start|>assistant\n",
    "train_on_completions_only": True,
    "eos_token": "<|im_end|>",
    "pad_token": "<|endoftext|>",
    "use_peft": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "bf16": True,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 2,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 20,
    "seed": 42,
    "max_length": 4096,
    "packing": False,
    "padding_free": False,
    "remove_unused_columns": False,
    "dataloader_num_workers": 4,
    "enable_efficiency_metrics": True,
    "eval_strategy": "no",
    "save_strategy": "steps",
    "save_total_limit": 1,
    "save_only_model": True,
    "logging_steps": 10,
    "logging_first_step": True,
    "report_to": "none",
}


@app.function(image=train_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600, **ONCE)
def train(run: str, epochs: float = 1.0, learning_rate: float = 1.0e-4, limit: int = 0) -> dict:
    """limit > 0 trains on the first limit rows of train.jsonl, the subset the model gates (gate_*.py) train on."""
    import itertools
    import subprocess
    import time

    import yaml

    out_dir = RUNS / run
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = DATA / "train.jsonl"
    if limit:
        subset = out_dir / f"train-first{limit}.jsonl"
        with dataset.open(encoding="utf-8") as source:
            subset.write_text("".join(itertools.islice(source, limit)), encoding="utf-8")
        dataset = subset
    rows = sum(1 for _ in dataset.open(encoding="utf-8"))
    per_step = SFT_BASE["per_device_train_batch_size"] * SFT_BASE["gradient_accumulation_steps"]
    steps = max(1, math.ceil(rows * epochs / per_step))
    config = {
        **SFT_BASE,
        "dataset": str(dataset),
        "output_dir": str(out_dir / "model"),  # Halo refuses a non-empty output_dir; the config and log sit beside it
        "max_steps": steps,
        "save_steps": steps,
        "learning_rate": learning_rate,
    }
    (out_dir / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    started = time.time()
    with (out_dir / "train.log").open("w") as log:
        code = subprocess.run(
            ["python", "scripts/training/sft.py", str(out_dir / "sft.yaml")],
            cwd="/workspace",
            stdout=log,
            stderr=subprocess.STDOUT,
        ).returncode
    volume.commit()
    tail = (out_dir / "train.log").read_text(errors="replace").splitlines()[-40:]
    return {
        "run": run,
        "rows": rows,
        "steps": steps,
        "returncode": code,
        "minutes": round((time.time() - started) / 60, 1),
        "log_tail": tail,
    }


def _adapter(run: str) -> Path | None:
    checkpoints = sorted((RUNS / run / "model").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


@app.function(image=serve_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600, **ONCE)
def evaluate(
    run: str = "",
    seeds: str = "0,1,2",
    count: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.8,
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
    command = [
        "vllm", "serve", MODEL, "--max-model-len", "8192", "--max-num-seqs", "64",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--port", "8000",
    ]  # fmt: skip
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"{run}={adapter}"]
    out_dir = RUNS / (run or "base")
    out_dir.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(command, stdout=(out_dir / "vllm.log").open("w"), stderr=subprocess.STDOUT)
    started = time.time()
    while True:
        if server.poll() is not None:
            raise RuntimeError("vllm exited during startup: " + (out_dir / "vllm.log").read_text()[-2000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)  # noqa: S310
            break
        except OSError:
            if time.time() - started > 900:
                server.kill()
                raise RuntimeError("vllm not healthy after 15 minutes") from None
            time.sleep(5)

    results = {}
    try:
        chosen = ([MODEL] if "base" in models.split(",") else []) + (
            [run] if adapter and "adapter" in models.split(",") else []
        )
        for model in chosen:
            for seed in [int(s) for s in seeds.split(",")]:

                def one(episode, model=model, seed=seed):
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
                            repr(exc)[:300],
                        )
                    return {
                        "id": episode["id"], "ops": [op["op"] for op in episode["edits"]], **outcome,
                        "calls": played["calls"], "errors": played["errors"], "tokens": policy.completion_tokens,
                        "seconds": round(time.time() - t0, 2), "error": error,
                        "messages": [m for m in played["messages"] if m["role"] != "user"],
                    }  # fmt: skip

                with ThreadPoolExecutor(32) as pool:
                    rows = list(pool.map(one, episodes))
                name = f"{'base' if model == MODEL else model}-seed{seed}"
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
                    "pass_rate": round(sum(r["success"] for r in rows) / max(1, len(rows)), 4),
                    "edit_accuracy": {op: round(sum(v) / len(v), 4) for op, v in by_op.items()},
                    "unrelated_unchanged": sum(r["unrelated_unchanged"] for r in rows),
                    "mean_calls": round(sum(r["calls"] for r in rows) / max(1, len(rows)), 2),
                    "invalid_calls": sum(r["errors"] for r in rows),
                    "mean_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
                    "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 2),
                    "request_errors": sum(1 for r in rows if r["error"]),
                }
    finally:
        server.terminate()
        volume.commit()
    (out_dir / "eval-summary.json").write_text(json.dumps(results, indent=1))
    volume.commit()
    return results


@app.local_entrypoint()
def main(
    stage: str,
    run: str = "",
    seeds: str = "0,1,2",
    count: int = 200,
    per_design: int = 2,
    epochs: float = 1.0,
    models: str = "base,adapter",
    limit: int = 0,
) -> None:
    if stage == "prepare":
        print(json.dumps(prepare.remote(per_design=per_design, eval_count=count), indent=1))
    elif stage == "train":
        report = train.remote(run, epochs=epochs, limit=limit)
        print(json.dumps({k: v for k, v in report.items() if k != "log_tail"}, indent=1))
        print("\n".join(report["log_tail"]))
    elif stage == "evaluate":
        print(json.dumps(evaluate.remote(run=run, seeds=seeds, count=count, models=models), indent=1))
    else:
        raise SystemExit("stage must be prepare, train or evaluate")
