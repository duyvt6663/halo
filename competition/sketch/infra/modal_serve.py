"""Go/no-go gate: serve Qwen3-VL-4B-Instruct (and the gate's LoRA adapter when the Volume holds one) with vLLM on one
Modal H100, tool calling on, and send one chat completion with an image and the sketch tool schemas.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/sketch/infra/modal_serve.py \
        --fixture /tmp/sketch-fixture.jsonl [--stage smoke]

A CPU-only smoke call (runtime starts, vLLM imports) runs first, so a broken image never reaches the H100.

The server is Halo 1.3.0's rollout image (vLLM 0.32.0). Qwen3-VL's template writes calls as Hermes-style
``<tool_call>{json}</tool_call>``, so the parser is ``hermes``, Halo's default for Qwen3.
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
ADAPTER_ROOT = Path("/mnt/halo/sketch-gate/qwen3vl-4b-lora")

app = modal.App("halo-sketch-vlm-serve")
# Halo's vLLM image sets PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat, whose sitecustomize.py (Halo's vLLM patches)
# shadows the hook Modal's 2025.06 runtime uses to put its own dependencies on the path, so the container died at
# startup with "/pkg/modal/exception.py: No module named 'grpclib'" and crash-looped. Installing the client (same
# version as the local one) into the image's site-packages lets the runtime resolve its deps and keeps Halo's patches.
image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/mnt/halo/hf"})
)
# A startup failure must not loop on a GPU: one container, no retries.
ONCE = {"max_containers": 1, "retries": 0}
volume = modal.Volume.from_name("halo-sketch-gate", create_if_missing=True, version=2)


def _post(url: str, body: dict, timeout: float = 300) -> dict:
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode()[:2000]}") from None


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Training rows carry the HF chat part {"type": "image", "image": <data URI>}; the OpenAI API vLLM serves takes
    {"type": "image_url", "image_url": {"url": <data URI>}}."""
    converted = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = [
                {"type": "image_url", "image_url": {"url": part["image"]}} if part.get("type") == "image" else part
                for part in content
            ]
        converted.append({**message, "content": content})
    return converted


@app.function(image=image, cpu=2, timeout=5 * 60, **ONCE)
def smoke() -> str:
    """CPU only: the Modal runtime starts in this image and vLLM imports."""
    import subprocess

    import vllm

    return (
        f"vllm {vllm.__version__}; " + subprocess.run(["python", "-V"], capture_output=True, text=True).stdout.strip()
    )


def _attempt(row: dict, adapter_dir: Path | None, budget_s: float) -> dict:
    """Start vLLM (with the adapter when given), wait for health, send one image + tools completion per model."""
    import subprocess
    import time
    import urllib.request

    command = [
        "vllm", "serve", MODEL,
        "--port", "8000",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.85",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
    ]  # fmt: skip
    if adapter_dir:
        command += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"sketch={adapter_dir}"]
    started = time.time()
    log_path = Path("/tmp/vllm-lora.log" if adapter_dir else "/tmp/vllm-base.log")
    log = log_path.open("w")
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    result = {"command": " ".join(command), "adapter_dir": str(adapter_dir) if adapter_dir else None}
    try:
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vllm exited with {server.returncode} during startup")
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if time.time() - started > budget_s:
                    raise RuntimeError(f"vllm not healthy after {budget_s:.0f}s") from None
                time.sleep(3)
        result["startup_s"] = round(time.time() - started, 1)

        messages = to_openai_messages(json.loads(row["messages"])[:2])  # system + user (image + text)
        tools = json.loads(row["tools"])
        for name in ["base", "sketch"] if adapter_dir else ["base"]:
            body = {
                "model": MODEL if name == "base" else "sketch",
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": 256,
            }
            t0 = time.time()
            try:
                response = _post("http://127.0.0.1:8000/v1/chat/completions", body)
            except RuntimeError as exc:
                result[name] = {"error": str(exc)}
                result["error"] = f"{name}: {exc}"[:300]
                continue
            message = response["choices"][0]["message"]
            result[name] = {
                "latency_s": round(time.time() - t0, 2),
                "finish_reason": response["choices"][0]["finish_reason"],
                "tool_calls": message.get("tool_calls"),
                "content": message.get("content"),
                "usage": response.get("usage"),
            }
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
        result["log_tail"] = log_path.read_text().splitlines()[-40:]
    return result


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=20 * 60, **ONCE)
def serve_and_probe(row: dict) -> dict:
    """The adapter run first when the Volume holds one; if vLLM will not start with it, base only, same container."""
    adapters = sorted(ADAPTER_ROOT.rglob("adapter_config.json")) if ADAPTER_ROOT.exists() else []
    adapter_dir = adapters[-1].parent if adapters else None
    result = _attempt(row, adapter_dir, budget_s=8 * 60)
    if adapter_dir and "startup_s" not in result:
        return {"lora_attempt": result, **_attempt(row, None, budget_s=8 * 60)}
    return result


@app.local_entrypoint()
def main(fixture: str, stage: str = "all") -> None:
    print("SMOKE", smoke.remote())
    if stage == "smoke":
        return
    row = json.loads(Path(fixture).read_text().splitlines()[0])
    result = serve_and_probe.remote(row)
    tail = result.pop("log_tail")
    lora_tail = result.get("lora_attempt", {}).pop("log_tail", None)
    print("SERVE", json.dumps(result, indent=1))
    if lora_tail:
        print("LORA ATTEMPT VLLM LOG TAIL\n" + "\n".join(lora_tail))
    if "error" in result:
        print("VLLM LOG TAIL\n" + "\n".join(tail))
        raise SystemExit(1)
