"""The submission's own commands on Modal: train with the recipe, score with eval.sh, check general ability.

Each function mounts this checkout at /workspace in a public Halo image and runs the command a judge would run,
with competition/sketch/data and outputs/ pointing at the Volume. From the repository root:

    uvx modal run --detach competition/sketch/infra/modal_submit.py --stage data
    uvx modal run --detach competition/sketch/infra/modal_submit.py --stage train --run v1
    uvx modal run --detach competition/sketch/infra/modal_submit.py --stage evaluate --run v1 --seed 0 [--base]
    uvx modal run --detach competition/sketch/infra/modal_submit.py --stage general --run v1
"""

import os

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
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

ROOT = Path("/mnt/halo")
SUBMIT = ROOT / "sketch" / "submit"
RECIPE = "competition/sketch/configs/muse-glimmer-30b-sketch-lora.yaml"
REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/nonexistent")
IGNORE = [".git", "**/__pycache__", "tests/**", "outputs/**", "competition/sketch/data/**", "**/*.parquet", "logo.png"]
ONCE = {"max_containers": 1, "retries": 0}
GPU = "B200"

app = modal.App("halo-sketch-submit")
volume = modal.Volume.from_name("halo-sketch-gate", version=2)
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp"}
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            **ENV,
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )  # fmt: skip
    .add_local_dir(str(REPO), "/workspace", ignore=IGNORE)
)
# Halo's vLLM image hides Modal's runtime dependencies behind its sitecustomize, so modal is installed into it
# (whitecircle/halo#350); pyarrow is for the general-ability benchmarks only.
serve_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyarrow")
    .env(ENV)
    .add_local_dir(str(REPO), "/workspace", ignore=IGNORE)
)


def _link(run: str) -> Path:
    """competition/sketch/data and outputs/ on the Volume, as a judge's checkout would hold them."""
    out = SUBMIT / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    for link, target in (
        (Path("/workspace/competition/sketch/data"), SUBMIT / "data"),
        (Path("/workspace/outputs"), out),
    ):
        if link.is_symlink() or link.exists():
            subprocess.run(["rm", "-rf", str(link)], check=True)
        link.symlink_to(target)
    return out


def _commit_every(seconds: int) -> threading.Event:
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(seconds):
            volume.commit()

    threading.Thread(target=loop, daemon=True).start()
    return stop


def _run(command: list[str], log: Path) -> int:
    with log.open("w") as handle:
        proc = subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            handle.write(line)
        return proc.wait()


@app.function(image=train_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=30 * 60, **ONCE)
def data() -> dict:
    """The rows of the measured run and the test episodes, as competition/sketch/data holds them."""
    import shutil

    (SUBMIT / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "sketch/gates/muse/comp-full/train-all.jsonl", SUBMIT / "data/train-muse.jsonl")
    shutil.copy(ROOT / "sketch/data/eval.jsonl", SUBMIT / "data/eval.jsonl")
    volume.commit()
    return {p.name: p.stat().st_size for p in (SUBMIT / "data").iterdir()}


@app.function(image=train_image, cpu=12, memory=49152, volumes={"/mnt/halo": volume}, timeout=90 * 60, **ONCE)
def build() -> dict:
    """Regenerate the data with build_data.py and compare it with the files the measured runs used."""
    import hashlib

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    proc = subprocess.run(["python", "-m", "competition.sketch.build_data", "--out", "/tmp/rebuilt"],
                          cwd="/workspace", capture_output=True, text=True)  # fmt: skip
    if proc.returncode:
        return {"error": proc.stderr[-3000:]}
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    report["same_as_used"] = {
        name: report[name] == sha(SUBMIT / "data" / name) for name in ("train-muse.jsonl", "eval.jsonl")
    }
    return report


@app.function(image=train_image, cpu=12, memory=49152, volumes={"/mnt/halo": volume}, timeout=90 * 60, **ONCE)
def build2() -> dict:
    """Generator v2 training rows (E17) into competition/sketch/data; the test episodes must come out unchanged."""
    import hashlib
    import shutil

    out = Path("/tmp/v2")
    proc = subprocess.run(["python", "-m", "competition.sketch.build_data", "--version", "2", "--out", str(out)],
                          cwd="/workspace", capture_output=True, text=True)  # fmt: skip
    if proc.returncode:
        return {"error": proc.stderr[-3000:]}
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    used = hashlib.sha256((SUBMIT / "data/eval.jsonl").read_bytes()).hexdigest()
    report["eval_unchanged"] = report["eval.jsonl"] == used
    for name in ("train-v2.jsonl", "train-muse-v2.jsonl"):
        shutil.copy(out / name, SUBMIT / "data" / name)
    volume.commit()
    return report


@app.function(image=serve_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=3 * 3600, **ONCE)
def replay() -> dict:
    """The base model's own reasoned answers on general prompts (competition/sketch/replay.py)."""
    import urllib.request

    out = _link("replay")
    command = [
        "vllm", "serve", "meta-models/Muse-Glimmer-30B", "--revision", "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "--max-model-len", "8192", "--max-num-seqs", "96", "--limit-mm-per-prompt", '{"image": 1, "video": 0}',
        "--chat-template", "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "--reasoning-parser", "muse_glimmer", "--port", "8000",
    ]  # fmt: skip
    server = subprocess.Popen(command, cwd="/workspace", stdout=(out / "vllm-replay.log").open("w"),
                              stderr=subprocess.STDOUT)  # fmt: skip
    for _ in range(240):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)  # noqa: S310
            break
        except OSError:
            if server.poll() is not None:
                raise RuntimeError((out / "vllm-replay.log").read_text()[-3000:]) from None
            time.sleep(5)
    try:
        proc = subprocess.run(
            ["python3", "-m", "competition.sketch.replay", "--base-url", "http://127.0.0.1:8000/v1",
             "--model", "meta-models/Muse-Glimmer-30B", "--out", str(SUBMIT / "data/replay.jsonl")],
            cwd="/workspace", capture_output=True, text=True,
        )  # fmt: skip
        report = (
            json.loads(proc.stdout.strip().splitlines()[-1])
            if proc.returncode == 0
            else {"error": proc.stderr[-3000:]}
        )
    finally:
        server.terminate()
        volume.commit()
    return report


@app.function(image=train_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, timeout=30 * 60, **ONCE)
def mix(seed: int = 42) -> dict:
    """train-v2-mix.jsonl: the v2 sketch rows and the replay rows, shuffled with a fixed seed."""
    import random

    data = SUBMIT / "data"
    sketch = (data / "train-muse-v2.jsonl").read_text(encoding="utf-8").splitlines()
    general = (data / "replay.jsonl").read_text(encoding="utf-8").splitlines()
    rows = sketch + general
    random.Random(seed).shuffle(rows)
    (data / "train-v2-mix.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    volume.commit()
    return {"sketch": len(sketch), "general": len(general), "rows": len(rows), "steps_at_8": -(-len(rows) // 8)}


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=4 * 3600, **ONCE)
def train(run: str, recipe: str = RECIPE) -> dict:
    out = _link(run)
    if any(out.glob("sketch-muse-glimmer-30b-*")):
        raise SystemExit(f"{out} already holds a model; pick a new --run")
    commit = Path("/workspace/.halo-commit").read_text().strip() if Path("/workspace/.halo-commit").exists() else ""
    stop = _commit_every(300)
    started = time.time()
    code = _run(["python", "scripts/training/sft.py", recipe], out / "train.log")
    stop.set()
    report = {"run": run, "returncode": code, "minutes": round((time.time() - started) / 60, 1), "commit": commit}
    (out / "train.json").write_text(json.dumps(report, indent=1))
    volume.commit()
    return report


def _adapter(run: str) -> Path:
    checkpoints = sorted((SUBMIT / "runs" / run).glob("sketch-muse-glimmer-30b-*/checkpoint-*"),
                         key=lambda p: int(p.name.split("-")[1]))  # fmt: skip
    if not checkpoints:
        raise SystemExit(f"no checkpoint under {SUBMIT / 'runs' / run}")
    return checkpoints[-1]


@app.function(image=serve_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=90 * 60, **ONCE)
def evaluate(run: str, seed: int = 0, base: bool = False, adapter_dir: str = "") -> str:
    out = _link(run)
    adapter = [] if base else ["--adapter", adapter_dir or str(_adapter(run))]
    name = f"{'base' if base else 'adapter'}-seed{seed}"
    code = _run(["bash", "competition/sketch/eval.sh", *adapter, "--seed", str(seed), "--out", str(out / "eval")],
                out / f"eval-{name}.log")  # fmt: skip
    volume.commit()
    lines = (out / f"eval-{name}.log").read_text().strip().splitlines()
    return lines[-1] if code == 0 and lines else f"exit {code}: " + "\n".join(lines[-30:])


@app.function(image=serve_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=2 * 3600, **ONCE)
def general(run: str, count: int = 300, adapter_dir: str = "") -> dict:
    """MMStar and MMLU-Pro for the base and the adapter, served together from one vLLM server."""
    import urllib.request

    out = _link(run)
    adapter = adapter_dir or str(_adapter(run))
    command = [
        "vllm", "serve", "meta-models/Muse-Glimmer-30B", "--revision", "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "--max-model-len", "8192", "--max-num-seqs", "64", "--limit-mm-per-prompt", '{"image": 1, "video": 0}',
        "--chat-template", "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "--reasoning-parser", "muse_glimmer", "--enable-lora", "--max-lora-rank", "64",
        "--lora-modules", f"sketch-adapter={adapter}", "--port", "8000",
    ]  # fmt: skip
    server = subprocess.Popen(command, cwd="/workspace", stdout=(out / "vllm-general.log").open("w"),
                              stderr=subprocess.STDOUT)  # fmt: skip
    for _ in range(240):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)  # noqa: S310
            break
        except OSError:
            if server.poll() is not None:
                raise RuntimeError((out / "vllm-general.log").read_text()[-3000:]) from None
            time.sleep(5)
    results = {"adapter": adapter}
    try:
        for model, label in (("meta-models/Muse-Glimmer-30B", "base"), ("sketch-adapter", "adapter")):
            proc = subprocess.run(
                ["python3", "-m", "competition.sketch.general", "--base-url", "http://127.0.0.1:8000/v1",
                 "--model", model, "--count", str(count), "--out", str(out / f"general-{label}.jsonl")],
                cwd="/workspace", capture_output=True, text=True,
            )  # fmt: skip
            results[label] = (
                json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else proc.stderr[-2000:]
            )
            print(label, results[label], flush=True)
    finally:
        server.terminate()
        (out / "general.json").write_text(json.dumps(results, indent=1))
        volume.commit()
    return results


@app.local_entrypoint()
def main(
    stage: str,
    run: str = "v1",
    seed: int = 0,
    base: bool = False,
    count: int = 300,
    adapter_dir: str = "",
    recipe: str = "",
):
    if stage == "data":
        print(json.dumps(data.remote(), indent=1))
    elif stage == "build":
        print(json.dumps(build.remote(), indent=1))
    elif stage == "build2":
        print(json.dumps(build2.remote(), indent=1))
    elif stage == "replay":
        print(json.dumps(replay.remote(), indent=1))
    elif stage == "mix":
        print(json.dumps(mix.remote(), indent=1))
    elif stage == "train":
        print(json.dumps(train.remote(run, recipe=recipe or RECIPE), indent=1))
    elif stage == "evaluate":
        print(evaluate.remote(run, seed=seed, base=base, adapter_dir=adapter_dir))
    elif stage == "general":
        print(json.dumps(general.remote(run, count=count, adapter_dir=adapter_dir), indent=1))
    else:
        raise SystemExit("stage must be data, build, build2, replay, mix, train, evaluate or general")
