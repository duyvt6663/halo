"""Modal image recipes the sketch apps share, so a fix made for one app reaches the others.

Halo 1.3.0's vLLM image (HALO_VLLM) does not start under Modal as it is:

- it has `python3` and no `python`, so `modal deploy` stops with "unable to determine the version of Python";
- its PYTHONPATH (/opt/vllm_patches, Halo's sitecustomize.py) shadows the hook Modal's runtime uses to put its own
  dependencies on the path, and its pip constraint file (PIP_CONSTRAINT) holds back packages Modal's client needs, so
  the container dies at start with "/pkg/modal/...: No module named 'grpclib'" and restarts on the GPU in a loop.

modal_serve.py fixed this first; on 7 December 2026 the demo (demo/app.py) built its own image from the same registry
tag and hit both failures again. Build every Modal app on Halo's vLLM image through halo_vllm_image().

An app imports this module at the top, locally and again inside its containers, so the image carries a copy of this
file at /root/competition/sketch/infra/ (Modal puts /root on the path); add the checkout root to sys.path before the
import when running locally (see demo/app.py).
"""

from pathlib import Path

import modal

HALO_VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"


def halo_vllm_image() -> modal.Image:
    """Halo's vLLM image with `python` on the path and Modal's client (the local client's version) installed, its
    entrypoint cleared. Add the app's own layers after it."""
    return (
        modal.Image.from_registry(
            HALO_VLLM,
            setup_dockerfile_commands=[
                'RUN ln -sf "$(command -v python3)" /usr/local/bin/python',
                "ENV PIP_CONSTRAINT=",
            ],
        )
        .entrypoint([])
        .run_commands(f"python -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .add_local_file(Path(__file__), "/root/competition/sketch/infra/modal_images.py", copy=True)
    )
