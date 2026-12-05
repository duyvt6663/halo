# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (revision 1297fd7dfeac4598948a5d15886968435c81c2b7)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, lovable
- Platforms used: Modal (the final model's training on 4x H200, 95 minutes, $47.31, and the evaluations on one H200; earlier, 5.9 B200-hours and 3.3 H100-hours, $59.64, for the replay data, the model choice and the v1 and v2 runs), Hugging Face Jobs (6.7 H200-hours, about $33: the previous entry, v3), Lovable (the writeup)
- Team lead: @duyvt6663
- Branch of the public fork that holds the final code: work

## What changed and why

We LoRA-trained Muse Glimmer 30B with Halo's SFT trainer to carry out the pen marks people draw on a poster. The model looks at the marked poster, calls `inspect_scene` to read the layers (each text's words, colour and style included), then calls `apply_patches` once with every edit: move, resize, remove, swap, new words in a text, added text, colour and type style. Each edit is drawn many ways in training, as people draw it: straight or curved arrows, boxes or corner marks, circles with a written size or "delete", lines through, carets with the inserted words, colour names or swatches, "bold" or a wavy underline. The previous entry, trained on one drawing per edit, passed 87.8% of the original requests but 58.5% of the same edits drawn the messier ways, so the model has to learn what a mark means, not one picture of it. A generator draws every mark from a known edit on a Crello design (`competition/sketch/build_data.py --version 4`, `markup.py`, `strokes.py`; word positions from Tesseract), and 1,968 of the base model's own reasoned answers on general prompts (`competition/sketch/replay.py`) are mixed in so the adapter keeps most of its general skills: 12,308 rows in all. The recipe is `competition/sketch/configs/muse-glimmer-30b-sketch-lora-v4.yaml` (LoRA r64, 2,200 steps of 8 rows, about 1.4 epochs, 4x H200).

## Result

Strict pass rate on 200 held-out requests over Crello test designs with generator v4's marks (`v4/eval-v4.jsonl`): **17.8%** for the prompted base, **79.8%** for the adapter. These are means of eval seeds 0, 1 and 2; the training seed is 42. The adapter passed 163, 153, 163 of 200. Both measured on one H200 with vLLM 0.32.0 from the Halo image: temperature 0.7, top-p 0.8, at most 2048 generated tokens per turn, 32 requests at a time. A request passes only if every marked edit lands (position within 3% of the long side, size within 12%, an added text within 5%, a colour within 25 CIE76 units, words matching up to case and spacing, styles exact) and no unmarked layer changes.

- Move: 1.1% → 80.3%
- Resize: 10.1% → 91.8%
- Remove: 60.3% → 95.2%
- Swap: 19.1% → 83.3%
- Word edits (replace, delete, insert): 26.7% → 69.3%
- Added text: 10.0% → 96.7%
- Colour: 16.7% → 81.9%
- Type style (bold, italic, alignment, case): 43.4% → 95.4%
- Unmarked layers left alone, runs of 200: 179.3 → 183.3
- Generated tokens per request: 2,621 → 182.1
- The original 200 requests with simpler marks, under the same tools (`v4/eval-v1-api2.jsonl`): 13.0% → 85.2%
- 200 fresh requests made by `competition/sketch/fresh_items.sh` (generator v4, seed 7, Crello test designs neither test file uses), eval seed 0: 17.0% → 79.5%
- General skills, 300 items each, base and adapter in the same run (`competition/sketch/general.py`): MMLU-Pro 81.3% → 80.0%, MMStar 75.0% → 70.0%, GSM8K 97.0% → 97.0%, IFEval (strict, prompt level) 91.0% → 89.7%, BFCL v3 simple tool calls 87.7% → 80.3%

## How to reproduce

```bash
bash competition/sketch/eval.sh --adapter obello-duy/halo-sketch-muse-glimmer-30b-lora --seed 0
# the base model: the same command without --adapter
# the original requests: add --episodes competition/sketch/data/v4/eval-v1-api2.jsonl
```

One GPU with at least 80 GB; measured on an H200. About 15 minutes from an empty cache, the model download included. Training: `bash competition/sketch/get_data.sh && torchrun --nproc_per_node 4 scripts/training/sft.py competition/sketch/configs/muse-glimmer-30b-sketch-lora-v4.yaml --gradient_accumulation_steps=1`, 95 minutes on 4x H200. On one GPU, leave out torchrun and the override: the recipe's accumulation of 4 gives the same 8 rows per step.

## What it builds on

The Crello designs (https://huggingface.co/datasets/cyberagent/crello, CDLA-Permissive-2.0), Tesseract OCR for word positions (https://github.com/tesseract-ocr/tesseract) and single-stroke Hershey glyphs for handwritten notes (https://github.com/apshu/HersheyFonts, MIT).

## Limits

Word edits are the weakest: deleting words passes 53% (24 of 45) and inserting them 56% (5 of 9); a circle with an arrow from it moves its layer 64% of the time, and a colour written as a word alone 64%. General skills pay most in tool use: simple tool calls (BFCL v3, 300 items) fall from 87.7% to 80.3%; 15 of the 33 items it loses are malformed calls (a closing invoke tag without its slash, so the parser reads them as text) and the rest leave out required arguments. MMStar is 5.0 points under the base (75.0% to 70.0%), MMLU-Pro 1.3 (81.3% to 80.0%) and IFEval 1.3 (91.0% to 89.7%, strict, prompt level); GSM8K is level at 97.0%. The marks are generated by a program, many shapes per edit; marks drawn by people are not tested. Single posters from Crello only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @duyvt6663, 2026-12-03
