# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (revision 1297fd7dfeac4598948a5d15886968435c81c2b7)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, lovable
- Platforms used: Hugging Face Jobs (the final model, v4.1: training on 4x H200, 132 minutes, $49.29, and a first training run lost to full storage, $44.92; earlier, 6.7 H200-hours, about $33, for the v3 model), Modal (v4.1's replay data and evaluations on one H200, and its strength test and confirmation runs, $31.54; the previous entry, v4: training 95 minutes, $47.31, and its evaluations; earlier, 5.9 B200-hours and 3.3 H100-hours, $59.64, for the replay data, the model choice and the v1 and v2 runs; and the public demo, the entry on one H100 that shuts down when idle), Lovable (the writeup)
- Demo: https://duy-le--halo-sketch-demo.us-east.modal.run (draw on a poster and the entry carries out the marks; the first request after a pause waits a few minutes for the GPU to start)
- Team lead: @duyvt6663
- Branch of the public fork that holds the final code: work

## What changed and why

We LoRA-trained Muse Glimmer 30B with Halo's SFT trainer to carry out the pen marks people draw on a poster. The model looks at the marked poster, calls `inspect_scene` to read the layers (each text's words, colour and style included), then calls `apply_patches` once with every edit: move, resize, remove, swap, new words in a text, added text, colour and type style. Each edit is drawn many ways in training, as people draw it: straight or curved arrows, boxes or corner marks, circles with a written size or "delete", lines through, carets with the inserted words, colour names or swatches, "bold" or a wavy underline. An earlier entry, trained on one drawing per edit, passed 87.8% of the original requests but 58.5% of the same edits drawn the messier ways, so the model has to learn what a mark means, not one picture of it. A generator draws every mark from a known edit on a Crello design (`competition/sketch/build_data.py --version 4`, `markup.py`, `strokes.py`; word positions from Tesseract). The previous entry, v4, trained on 12,308 such rows and general replay rows, passed 79.8% but missed swaps and word edits most and lost ground on simple tool calls. v4.1 keeps v4's rows and adds 2,723 requests that hold a swap or a word edit (generator 5, which draws those edits more often) and 2,259 more of the base model's own correct answers, on APIGen tool-use requests and on ScienceQA, A-OKVQA and ChartQA image questions (`competition/sketch/replay.py`): 17,290 rows in all. The recipe is `competition/sketch/configs/muse-glimmer-30b-sketch-lora-v41.yaml` (LoRA r64, 3,000 steps of 8 rows, about 1.4 epochs, 4x H200). The entry serves v4.1's weights at 0.8 of their trained strength (`lora_alpha` 102 instead of 128; `competition/sketch/scale_adapter.py`): in one general-check run with both, 0.8 got 25 MMStar items right that full strength got wrong and lost 7, while the sketch test stayed level (86.7% against 86.5%).

## Result

Strict pass rate on 200 held-out requests over Crello test designs with generator v4's marks (`v4/eval-v4.jsonl`): **17.8%** for the prompted base, **86.7%** for the adapter (v4.1 at 0.8 strength, the model repo's main branch). These are means of eval seeds 0, 1 and 2; the training seed is 42. The adapter passed 174, 173, 173 of 200. Both measured on one H200 with vLLM 0.32.0 from the Halo image: temperature 0.7, top-p 0.8, at most 2048 generated tokens per turn, 32 requests at a time. A request passes only if every marked edit lands (position within 3% of the long side, size within 12%, an added text within 5%, a colour within 25 CIE76 units, words matching up to case and spacing, styles exact) and no unmarked layer changes.

- Move: 1.1% → 85.2%
- Resize: 10.1% → 94.7%
- Remove: 60.3% → 97.6%
- Swap: 19.1% → 85.7%
- Word edits (replace, delete, insert): 26.7% → 81.3%
- Added text: 10.0% → 96.7%
- Colour: 16.7% → 86.1%
- Type style (bold, italic, alignment, case): 43.4% → 97.7%
- Unmarked layers left alone, runs of 200: 179.3 → 187.0
- Generated tokens per request: 2,621 → 182.7
- The original 200 requests with simpler marks, under the same tools (`v4/eval-v1-api2.jsonl`): 13.0% → 87.2%
- 200 fresh requests made by `competition/sketch/fresh_items.sh` (generator v4, seed 7, Crello test designs neither test file uses), eval seed 0, both models in the same run: 15.0% → 84.0%
- General skills, 300 items each, base and adapter in the same run (`competition/sketch/general.py`): MMLU-Pro 81.3% → 80.0%, MMStar 75.0% → 71.7%, GSM8K 97.0% → 95.7%, IFEval (strict, prompt level) 91.3% → 91.0%, BFCL v3 simple tool calls 86.7% → 88.0%

## How to reproduce

```bash
bash competition/sketch/eval.sh --adapter obello-duy/halo-sketch-muse-glimmer-30b-lora --seed 0
# the base model: the same command without --adapter
# the original requests: add --episodes competition/sketch/data/v4/eval-v1-api2.jsonl
```

One GPU with at least 80 GB; measured on an H200. About 15 minutes from an empty cache, the model download included. Training: `bash competition/sketch/get_data.sh && torchrun --nproc_per_node 4 scripts/training/sft.py competition/sketch/configs/muse-glimmer-30b-sketch-lora-v41.yaml --gradient_accumulation_steps=1`, 132 minutes on 4x H200, then `python -m competition.sketch.scale_adapter <output>/checkpoint-3000 --strength 0.8 --out <dir>` for the 0.8-strength copy. On one GPU, leave out torchrun and the override: the recipe's accumulation of 4 gives the same 8 rows per step.

## What it builds on

The Crello designs (https://huggingface.co/datasets/cyberagent/crello, CDLA-Permissive-2.0), Tesseract OCR for word positions (https://github.com/tesseract-ocr/tesseract) and single-stroke Hershey glyphs for handwritten notes (https://github.com/apshu/HersheyFonts, MIT).

## Limits

Word edits are still the weakest kind (81.3%). Over the three seeds, deleting words marked with a line through fails all 6 tries (2 test items) and replacing words marked with a cross all 3 (1 item); a colour written as a word alone passes 69% (29 of 42) and a swap drawn as a two-headed arrow 80% (24 of 30). On the fresh requests the entry moves (79.0%) and resizes (79.4%) worse than v4 did on the same items (82.3% and 86.8%). General skills: MMStar is 3.3 points under the base (75.0% to 71.7%), MMLU-Pro 1.3 (81.3% to 80.0%), GSM8K 1.3 (97.0% to 95.7%) and IFEval 0.3 (91.3% to 91.0%, strict, prompt level); simple tool calls (BFCL v3) rise from 86.7% to 88.0%. Each is 300 items, and the base itself scored up to 2.4 points apart in two runs of the same items (MMLU-Pro 83.7% and 81.3%). The marks are generated by a program, many shapes per edit; marks drawn by people are not tested. In the public demo, an arrow drawn beside a layer rather than from it moves that layer by the arrow's length, not to its tip, and a circle in a coloured pen is not read as a colour change, because neither is drawn that way in training. Single posters from Crello only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @duyvt6663, 2026-12-03
