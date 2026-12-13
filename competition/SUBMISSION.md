# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (revision 1297fd7dfeac4598948a5d15886968435c81c2b7)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, lovable
- Platforms used: Hugging Face Jobs, through Research Crafter's Lush sandboxes (the final model, v4.2: training on 4x H200, 141 minutes, $50.00, and its and the base model's evaluations; the previous entry, v4.1: training, 132 minutes, $49.29, and a first run lost to full storage, $44.92; earlier, 6.7 H200-hours, about $33, for the v3 model), Modal (v4.1's replay data and evaluations, its strength test, $31.54; the entry before, v4: training 95 minutes, $47.31, and its evaluations; earlier, 5.9 B200-hours and 3.3 H100-hours, $59.64, for the replay data, the model choice and the v1 and v2 runs; and the public demo, the entry on one H100 that shuts down when idle), Lovable (the writeup)
- Demo: https://duy-le--halo-sketch-demo.us-east.modal.run (draw on a poster and the entry carries out the marks; the first request after a pause waits a few minutes for the GPU to start)
- X post: https://x.com/duyvt1201/status/2131994913025745208
- Team lead: @duyvt6663
- Branch of the public fork that holds the final code: work

## What changed and why

We LoRA-trained Muse Glimmer 30B with Halo's SFT trainer to carry out the pen marks people draw on a poster. The model looks at the marked poster, calls `inspect_scene` to read the layers (each text's words, colour and style included), then calls `apply_patches` once with every edit: move, resize, remove, swap, new words in a text, added text, colour and type style. A generator draws every mark from a known edit on a Crello design, many ways per edit, so every label is exact (`competition/sketch/build_data.py`, `markup.py`, `grammar.py`, `strokes.py`; word positions from Tesseract). The previous entry, v4.1, learned the generator's marks well but read nearly every arrow people drew as a move. Generator 6 (`grammar.py`) draws marks the way those people did: something that picks the layer (an arrow pointing at it, a circle, box, brackets or underline) and what to do with it, written or drawn at the arrow's other end or beside it. v4.2 trains on 13,300 requests (55% generator 6, 30% generator 4, 15% generator 5's swap and word-edit rows) and 4,227 of the base model's own correct answers on general, tool-use and image prompts, which keep its general skills (`competition/sketch/replay.py`), under system prompt 6, which tells the model to read each mark by its context: 17,527 rows. The recipe is `competition/sketch/configs/muse-glimmer-30b-sketch-lora-v42.yaml` (LoRA r64, 3,000 steps of 8 rows, 1.37 epochs, 4x H200). The entry serves the weights at 0.8 of their trained strength (`lora_alpha` 102 instead of 128; `competition/sketch/scale_adapter.py`), as v4.1 did, which keeps more of the base model's image skills at no cost to the task.

## Result

Strict pass rate on 300 held-out requests (`v43/eval-300.jsonl`): one request on each of 300 Crello test designs, 100 drawn with the original simple marks (generator 1), 100 with generator 4's and 100 with generator 6's, built with the generator's clean option. **18.7%** for the prompted base, **90.6%** for the adapter (v4.2 at 0.8 strength, the model repo's main branch), both under system prompt 6. These are means of eval seeds 0, 1 and 2; the training seed is 42. The adapter passed 271, 271, 273 of 300; the base 55, 60, 53. Both measured on one H200 with vLLM 0.32.0 from the Halo image: temperature 0.7, top-p 0.8, at most 2048 generated tokens per turn, 32 requests at a time. A request passes only if every marked edit lands (position within 3% of the long side, size within 12%, an added text within 5%, a colour within 25 CIE76 units, words matching up to case and spacing, styles exact) and no unmarked layer changes; an edit on either of two identical stacked layers counts.

- Move: 0.9% → 91.1%
- Resize: 7.6% → 91.1%
- Remove: 63.0% → 93.7%
- Swap: 13.0% → 92.6%
- Word edits (replace, delete, insert): 39.6% → 86.5%
- Added text: 2.5% → 100.0%
- Colour: 35.1% → 93.0%
- Type style (bold, italic, alignment, case): 48.4% → 100.0%
- By how the marks are drawn: generator 1 13.7% → 89.7%, generator 4 16.0% → 91.3%, generator 6 26.3% → 90.7%
- Unmarked layers left alone, runs of 300: 282.0 → 295.3
- Generated tokens per request: 2,536 → 185.6
- General skills, 300 items each, base and adapter in the same run (`competition/sketch/general.py`): MMLU-Pro 83.3% → 80.3%, MMStar 73.7% → 72.7%, GSM8K 97.0% → 96.3%, IFEval (strict, prompt level) 90.7% → 89.3%, BFCL v3 simple tool calls 87.0% → 90.3%

## How to reproduce

```bash
bash competition/sketch/eval.sh --adapter halo-sketch/halo-sketch-muse-glimmer-30b-lora --prompt 6 --seed 0
# the base model: the same command without --adapter
```

One GPU with at least 80 GB; measured on an H200. About 15 minutes from an empty cache, the model download included. Training: `bash competition/sketch/get_data.sh && torchrun --nproc_per_node 4 scripts/training/sft.py competition/sketch/configs/muse-glimmer-30b-sketch-lora-v42.yaml --gradient_accumulation_steps=1`, 141 minutes on 4x H200, then `python -m competition.sketch.scale_adapter <output>/checkpoint-3000 --strength 0.8 --out <dir>` for the 0.8-strength copy. On one GPU, leave out torchrun and the override: the recipe's accumulation of 4 gives the same 8 rows per step.

## What it builds on

The Crello designs (https://huggingface.co/datasets/cyberagent/crello, CDLA-Permissive-2.0), Tesseract OCR for word positions (https://github.com/tesseract-ocr/tesseract) single-stroke Hershey glyphs for handwritten notes (https://github.com/apshu/HersheyFonts, MIT), and the training prompts of the replay rows, which keep the base model's general skills: UltraChat (https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), GSM8K (https://huggingface.co/datasets/openai/gsm8k), ARC-Challenge (https://huggingface.co/datasets/allenai/ai2_arc), A-OKVQA (https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA), ChartQA (https://huggingface.co/datasets/HuggingFaceM4/ChartQA), APIGen function calling (https://huggingface.co/datasets/argilla/apigen-function-calling) and ScienceQA (https://huggingface.co/datasets/derek-thomas/ScienceQA).

## Limits

Drawings by people on our team pass far less often than generated marks. They are a hard test, not a sample of how people usually mark up a design: each person saw the design before and after the edits and marked it however they liked, often with marks the generator never draws, and the key often asks for an exact size or position that the drawing does not show. We release the 86 requests (dataset repo, human/: the strokes, the marked pictures and the answer keys; competition/sketch/human.py). Under the same strict key v4.2 passes 104 of 258 tries (40.3%, three seeds) and the prompted base model 52 of 258 (20.2%). The first 25 shaped generator 6, and on them it passes 49.3% (base 21.3%); on the 35 drawn next, never used to build v4.2, 31.4% (base 17.1%); and on the 26 drawn after the entry was frozen, 43.6% (base 23.1%). The main causes: a resize drawn without a size where the key wants an exact one (the commonest on the newest drawings); marks the generator never draws (italic or a colour shown by example, colour by scribble, curly braces, a proofreader's delete curl); move arrows that end where the person wanted the layer, not where the key puts it; and notes written for a person that caused extra edits. A model trained 500 more steps on 17 such marks tied v4.2 on the 25 drawings made after both were trained (30 against 31 of 75 tries) and scored 2.2 points lower on the 300 generated requests, so the entry stays v4.2. On the 300 generated requests word edits are the weakest kind (86.5%), and swaps (92.6%) are below v4.1's (96.3%). General skills: MMLU-Pro is 3.0 points under the base, IFEval 1.4, MMStar 1.0 and GSM8K 0.7; simple tool calls rise from 87.0% to 90.3%. Each is 300 items, and the base itself scored up to 2.4 points apart in two runs of the same items. Single posters from Crello only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @duyvt6663, 2026-12-03
- Rules read and accepted by: @linhkid, recorded by the team lead on 2026-12-13
- Rules read and accepted by: @ivo-gilles, recorded by the team lead on 2026-12-13
- Rules read and accepted by: @huybik, recorded by the team lead on 2026-12-13
