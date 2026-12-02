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

### Run a LoRA smoke job

Inside the Halo GPU image with this checkout mounted at `/workspace`:

```sh
python -m competition.poster generate --out /workspace/competition/poster/data
python scripts/training/sft.py competition/poster/sft.yaml
```

The smoke configuration saves the adapter in `checkpoints/poster-sft-smoke/checkpoint-12`. Use a mounted, persistent output directory for cloud jobs. The adapter and the base model can be evaluated with the same scorer once they are served. This package implements the task and SFT demonstrations. The async GRPO adapter is a later stage.
