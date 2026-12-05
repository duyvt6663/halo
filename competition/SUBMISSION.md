# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (revision 1297fd7dfeac4598948a5d15886968435c81c2b7)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, lovable
- Platforms used: Modal (5.9 B200-hours and 3.3 H100-hours, $59.64: replay data, model choice, v1 and v2 runs), Hugging Face Jobs (6.7 H200-hours, about $33: the v3 training run and its evaluations), Lovable (the writeup)
- Team lead: @duyvt6663
- Branch of the public fork that holds the final code: work

## What changed and why

We LoRA-trained Muse Glimmer 30B with Halo's SFT trainer to carry out edit marks drawn freehand on a poster. An arrow moves a layer, a box resizes it, a cross removes it and a two-headed arrow swaps two layers. The model looks at the marked poster, calls `inspect_scene` to read the layer list, then calls `apply_patches` with the edits. The training rows come from Crello designs with synthetic strokes (`competition/sketch/build_data.py --version 2`, deterministic), mixed with 1,968 of the base model's own reasoned answers on general prompts (`competition/sketch/replay.py`) so the adapter keeps most of its general skills: 8,078 rows in all. The recipe is `competition/sketch/configs/muse-glimmer-30b-sketch-lora-v3.yaml` (LoRA r64, two epochs: 2,020 steps of 8 rows, 4x H200). Prompted, the base model reads the marks poorly and often runs out of tokens while reasoning. The adapter does the task in two tool calls with about 165 generated tokens.

## Result

Strict pass rate on 200 held-out requests over Crello test designs: **19.8%** for the prompted base, **87.8%** for the adapter. These are means of eval seeds 0, 1 and 2; the training seed is 42. The adapter passed 176, 176, 175 of 200. Measured on one GPU with vLLM 0.32.0 from the Halo image (the adapter on an H200, the base on a B200): temperature 0.7, top-p 0.8, at most 2048 generated tokens per turn, 32 requests at a time. A request passes only if every marked edit lands within tolerance (position 3% of the long side, size 12%) and no unmarked layer changes.

- Move accuracy: 5.9% → 92.5%
- Resize accuracy: 9.5% → 87.4%
- Remove accuracy: 73.9% → 100.0%
- Swap accuracy: 20.4% → 75.3%
- Unmarked layers left alone, runs of 200: 186 → 191.3
- Generated tokens per request: 2063.9 → 165
- General skills, 300 items each, base and adapter in the same run: MMLU-Pro 83.0% → 80.7%, MMStar 75.7% → 71.0%

## How to reproduce

```bash
bash competition/sketch/eval.sh --adapter obello-duy/halo-sketch-muse-glimmer-30b-lora --seed 0
# the base model: the same command without --adapter
```

One GPU with at least 80 GB; measured on a B200 and an H200. About 15 minutes from an empty cache, the model download included. Training: `bash competition/sketch/get_data.sh && torchrun --nproc_per_node 4 scripts/training/sft.py competition/sketch/configs/muse-glimmer-30b-sketch-lora-v3.yaml --gradient_accumulation_steps=1`, 73 minutes on 4x H200. On one GPU, leave out torchrun and the override: the recipe's accumulation of 4 gives the same 8 rows per step.

## What it builds on

The Crello designs (https://huggingface.co/datasets/cyberagent/crello, CDLA-Permissive-2.0).

## Limits

Swaps are the weakest gesture (75.3%). The second epoch costs general skills: MMStar 4.7 points and MMLU-Pro 2.3 points under the base. The model repo's v2 branch holds the one-epoch adapter (84.5%), level with the base on MMLU-Pro and 2.7 points under on MMStar. The strokes are synthetic; requests drawn by people are not tested yet. It covers single-poster edits with four gestures.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @duyvt6663, 2026-12-03
