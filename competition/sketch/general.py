"""General-ability check: does the sketch adapter keep the base model's general skills?

Scores a model behind an OpenAI-compatible endpoint on fixed random samples of two public multiple-choice benchmarks:
MMStar (image questions, Lin-Chen/MMStar) and MMLU-Pro (text questions, TIGER-Lab/MMLU-Pro). Same prompt, sampling and
items for every model, so base and adapter compare item by item.

    python -m competition.sketch.general --base-url http://127.0.0.1:8000/v1 --model <served name> --out <file.jsonl>
"""

import argparse
import base64
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCHES = {
    # name: (repo, parquet path in the repo)
    "mmstar": ("Lin-Chen/MMStar", "mmstar.parquet"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"),
}
LETTERS = "ABCDEFGHIJ"
INSTRUCTION = "Answer with the letter of the correct option only, as in 'Answer: B'."


def load(bench: str, count: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415 - only the loader needs it
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    repo, path = BENCHES[bench]
    table = pq.read_table(hf_hub_download(repo, path, repo_type="dataset")).to_pylist()
    rows = random.Random(seed).sample(table, min(count, len(table)))
    items = []
    for row in rows:
        if bench == "mmstar":
            image = row["image"]
            data = image["bytes"] if isinstance(image, dict) else image
            items.append({
                "id": str(row["index"]),
                "text": f"{row['question']}\n\n{INSTRUCTION}",
                "image": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
                "answer": row["answer"].strip()[:1].upper(),
                "category": row.get("category", ""),
            })  # fmt: skip
        else:
            options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row["options"]))
            items.append({
                "id": str(row["question_id"]),
                "text": f"{row['question']}\n\n{options}\n\n{INSTRUCTION}",
                "image": None,
                "answer": row["answer"].strip().upper(),
                "category": row.get("category", ""),
            })  # fmt: skip
    return items


def ask(base_url: str, model: str, item: dict, seed: int, max_tokens: int) -> tuple[str, int, int | None]:
    """The reply's text, the length of its reasoning in characters, and the tokens it generated."""
    content = [{"type": "text", "text": item["text"]}]
    if item["image"]:
        content.insert(0, {"type": "image_url", "image_url": {"url": item["image"]}})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "halo-sketch-eval/1.0"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:  # noqa: S310 - a local server
        answer = json.loads(response.read())
    message = answer["choices"][0]["message"]
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return message.get("content") or "", len(reasoning), (answer.get("usage") or {}).get("completion_tokens")


def letter(text: str) -> str | None:
    found = re.findall(r"[Aa]nswer\s*[:：]?\s*\(?([A-J])\b", text) or re.findall(r"\b([A-J])\b", text)
    return found[-1] if found else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bench", choices=sorted(BENCHES), action="append")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0, help="picks the items; generation is greedy")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    summary = {"model": args.model}
    with args.out.open("w", encoding="utf-8") as out:
        for bench in args.bench or sorted(BENCHES):
            items = load(bench, args.count, args.seed)

            def one(item, bench=bench):
                try:
                    (reply, reasoning, tokens), error = (
                        ask(args.base_url, args.model, item, args.seed, args.max_tokens),
                        None,
                    )
                except Exception as exc:  # noqa: BLE001 - a failed request counts as wrong
                    reply, reasoning, tokens, error = "", 0, None, repr(exc)[:300]
                picked = letter(reply)
                return {"bench": bench, "id": item["id"], "answer": item["answer"], "picked": picked,
                        "correct": picked == item["answer"], "error": error, "reasoning_chars": reasoning, "tokens": tokens,
                        "tool_text": "<|message|>" in reply, "reply": reply[-400:]}  # fmt: skip

            with ThreadPoolExecutor(args.concurrency) as pool:
                rows = list(pool.map(one, items))
            for row in rows:
                out.write(json.dumps(row) + "\n")
            summary[bench] = {
                "items": len(rows),
                "accuracy": round(sum(r["correct"] for r in rows) / max(1, len(rows)), 4),
                "no_answer": sum(r["picked"] is None for r in rows),
                "errors": sum(r["error"] is not None for r in rows),
                "mean_tokens": round(sum(r["tokens"] or 0 for r in rows) / max(1, len(rows)), 1),
                "with_reasoning": sum(r["reasoning_chars"] > 0 for r in rows),
                "tool_text": sum(r["tool_text"] for r in rows),
            }
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
