# Sketch-guided poster revisions

The editor interprets a sketch overlay and a brief on an existing vector poster. It commits two user requests in order. The grader checks the requested layer and all other layers after each commit, including whether a later edit undoes an earlier one. Original layouts, palettes, and pet drawings are generated from a seed.

Run these commands from the checkout root. The generator, renderer, and scorer use the Python standard library.

```sh
python -m competition.poster generate --out /tmp/halo-poster
python -m competition.poster preview --out /tmp/halo-poster-preview
python -m competition.poster score --policy oracle --count 36
python -m unittest competition.poster.test_episode
```

The oracle checks that each generated task has a valid solution. Training reads `train.jsonl`. Its `messages` and `tools` fields are JSON strings so Arrow preserves optional keys and each tool's schema. The screening split holds out layout families and ordered edit pairs. Its reference patches are available only to the scorer.

### Score a model

Serve the base or adapter behind an OpenAI-compatible endpoint with Qwen native tools enabled and a matching tool parser. Use the same endpoint settings for each candidate. With a local endpoint, run:

```sh
python -m competition.poster score --policy model \
  --model Qwen/Qwen3-4B-Instruct-2507 --count 36 \
  --seed 42 --sampling-seed 42 --results /tmp/poster-base.jsonl
```

Use `--base-url` for a different endpoint, and `OPENAI_API_KEY` if it requires a credential. The result JSON has strict episode pass rate, requested-edit and preservation counts, invalid calls, and mean calls on successful episodes.

### Multi-mark requests

One request can carry one to four sketch marks, and the `apply_patches` tool applies several operations at once, or none if any is invalid. A plain reply also ends a request and keeps a valid draft. Requests come in two mark styles and three namings:

- `--style exact` puts each mark inside its layer. `--style loose` gives marks ids and lets them land near a layer. An unassigned mark edits the layer nearest its anchor, with a 12-pixel margin over the next layer.
- `--naming named` assigns every mark to a layer by its label, `marks` assigns none, and `mixed` (loose only) assigns some. Assigned loose marks sit between two layers, so the label decides.

```sh
python -m competition.poster score --policy model --task multi --style loose --naming mixed --marks 3 \
  --model Qwen/Qwen3-4B-Instruct-2507 --count 12 --transcripts /tmp/poster-multi.jsonl
python -m competition.poster score --policy planned --task multi --style loose --naming mixed --marks 3 --count 12
python -m competition.poster generate --task multi --out competition/poster/data-multi --train-count 1200 --eval-count 120
```

The `planned` policy reads only what a model sees: the request and the `inspect_scene` result. It resolves each mark, applies every edit in one call with a short plan, and replies. It solves every generated episode in four tool calls and writes the multi-mark demonstrations, which `sft-multi.yaml` trains on.

### Run a LoRA smoke job

Inside the Halo GPU image with this checkout mounted at `/workspace`:

```sh
python -m competition.poster generate --out /workspace/competition/poster/data
python scripts/training/sft.py competition/poster/sft.yaml
```

The smoke configuration saves the adapter in `checkpoints/poster-sft-smoke/checkpoint-12`. Use a mounted, persistent output directory for cloud jobs. The adapter and the base model can be evaluated with the same scorer once they are served. This package implements the task and SFT demonstrations. The async GRPO adapter is a later stage.
