# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (revision 1297fd7dfeac4598948a5d15886968435c81c2b7)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, lovable
- Team lead: @duyvt6663
- Branch of the public fork that holds the final code: work

## What changed and why

We LoRA-trained Muse Glimmer 30B with Halo's SFT trainer to carry out edit marks drawn freehand on a poster. An arrow moves a layer, a box resizes it, a cross removes it and a two-headed arrow swaps two layers. The model looks at the marked poster, calls `inspect_scene` to read the layer list, then calls `apply_patches` with the edits. The training rows come from Crello designs with synthetic strokes (`competition/sketch/build_data.py --version 2`, deterministic), mixed with 1,968 of the base model's own reasoned answers on general prompts (`competition/sketch/replay.py`) so the adapter keeps its general skills: 8,078 rows in all. The recipe is `competition/sketch/configs/muse-glimmer-30b-sketch-lora-v2.yaml` (LoRA r64, 1,010 steps, one B200). Prompted, the base model reads the marks poorly and often runs out of tokens while reasoning. The adapter does the task in two tool calls with about 165 generated tokens.

## Result

Strict pass rate on 200 held-out requests over Crello test designs: **19.8%** for the prompted base, **84.5%** for the adapter. These are means of eval seeds 0, 1 and 2; the training seed is 42. The adapter passed 170, 170, 167 of 200. Measured on one B200 with vLLM 0.32.0 from the Halo image: temperature 0.7, top-p 0.8, at most 2048 generated tokens per turn, 32 requests at a time. A request passes only if every marked edit lands within tolerance (position 3% of the long side, size 12%) and no unmarked layer changes.

- Move accuracy: 5.9% → 89.9%
- Resize accuracy: 9.5% → 86.6%
- Remove accuracy: 73.9% → 97.6%
- Swap accuracy: 20.4% → 69.9%
- Unmarked layers left alone, runs of 200: 186 → 188
- Generated tokens per request: 2063.9 → 165
- General skills, 300 items each, base and adapter in the same run: MMLU-Pro 81.3% → 81.7%, MMStar 75.7% → 73.0%

## How to reproduce

```bash
bash competition/sketch/eval.sh --adapter obello-duy/halo-sketch-muse-glimmer-30b-lora --seed 0
# the base model: the same command without --adapter
```

One GPU with at least 80 GB; measured on a B200. About 15 minutes from an empty cache, the model download included. Training: `bash competition/sketch/get_data.sh && python scripts/training/sft.py competition/sketch/configs/muse-glimmer-30b-sketch-lora-v2.yaml`, 70 minutes on one B200.

## What it builds on

The Crello designs (https://huggingface.co/datasets/cyberagent/crello, CDLA-Permissive-2.0).

## Limits

Swaps are the weakest gesture: 69.9%, against 77.4% for a first adapter trained on sketch rows only (the model repo's v1 branch, 83.8% strict pass). MMStar stays 2.7 points under the base. The strokes are synthetic; requests drawn by people are not tested yet. It covers single-poster edits with four gestures.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @duyvt6663, 2026-12-03
