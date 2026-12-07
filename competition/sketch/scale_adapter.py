"""Copy a LoRA adapter at another strength: the same weights, lora_alpha scaled, so a server applies
strength x the learned change (W = W_base + lora_alpha / r * B @ A).

    python -m competition.sketch.scale_adapter <checkpoint dir> --strength 0.8 --out <dir>

The entry is v4.1's checkpoint-3000 at 0.8 (lora_alpha 128 -> 102; E29 in the research record): the sketch-edit task
held on every test set while MMStar and MMLU-Pro moved back toward the base model. Training keeps lora_alpha 128 (the
recipe); this step comes after it.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--strength", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("use_rslora") or config.get("alpha_pattern"):
        sys.exit("rsLoRA or per-module alphas: scale B instead")
    if args.out.exists():
        sys.exit(f"{args.out} exists")
    shutil.copytree(args.adapter, args.out, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*", "trainer_state.json"))
    alpha = round(config["lora_alpha"] * args.strength)
    (args.out / "adapter_config.json").write_text(json.dumps({**config, "lora_alpha": alpha}, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({"lora_alpha": [config["lora_alpha"], alpha], "r": config["r"], "out": str(args.out)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
