"""General replay rows for SFT v2 (E17): the base model's own answers, with its reasoning, on general prompts.

Training only on sketch requests cost Muse Glimmer general skills (E14, E19). These rows mix the base model's own
reasoned answers on general prompts into SFT, so the adapter keeps answering the way the base does. Sources are
disjoint from the general check's benchmarks (MMLU-Pro, MMStar): UltraChat prompts, GSM8K, ARC-Challenge, A-OKVQA and
ChartQA training splits. Answers with a reference (all but UltraChat) are kept only when correct; every kept answer
finished on its own and holds no tool-call text.

    python -m competition.sketch.replay --base-url http://127.0.0.1:8000/v1 --model <served base> --out replay.jsonl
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

LETTERS = "ABCDEFGHIJ"
# source: (repo, parquet file, items asked)
SOURCES = {
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet", 700),
    "gsm8k": ("openai/gsm8k", "main/train-00000-of-00001.parquet", 400),
    "arc": ("allenai/ai2_arc", "ARC-Challenge/train-00000-of-00001.parquet", 300),
    "aokvqa": ("HuggingFaceM4/A-OKVQA", "data/train-00000-of-00002-c1d24de3bacb5e0c.parquet", 400),
    "chartqa": ("HuggingFaceM4/ChartQA", "data/train-00000-of-00003-49492f364babfa44.parquet", 400),
}
MC = "Think it through, then end with the letter of the correct option as 'Answer: <letter>'."


def _image(value) -> str:
    data = value["bytes"] if isinstance(value, dict) else value
    kind = "png" if data[:4] == b"\x89PNG" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def load(source: str, count: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415 - only the loader needs it
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    repo, path, _ = SOURCES[source]
    table = pq.read_table(hf_hub_download(repo, path, repo_type="dataset")).to_pylist()
    rows = random.Random(f"{seed}/{source}").sample(table, min(count, len(table)))
    items = []
    for i, row in enumerate(rows):
        item = {"id": f"{source}-{i}", "source": source, "image": None, "check": None}
        if source == "ultrachat":
            item["text"] = row["prompt"]
        elif source == "gsm8k":
            item["text"] = row["question"] + "\n\nShow your working, then end with 'Answer: <number>'."
            item["check"] = ("number", row["answer"].split("####")[-1].strip().replace(",", ""))
        elif source == "arc":
            options = "\n".join(f"{LETTERS[k]}. {t}" for k, t in enumerate(row["choices"]["text"]))
            item["text"] = f"{row['question']}\n\n{options}\n\n{MC}"
            item["check"] = ("letter", LETTERS[row["choices"]["label"].index(row["answerKey"])])
        elif source == "aokvqa":
            options = "\n".join(f"{LETTERS[k]}. {t}" for k, t in enumerate(row["choices"]))
            item.update(text=f"{row['question']}\n\n{options}\n\n{MC}", image=_image(row["image"]),
                        check=("letter", LETTERS[row["correct_choice_idx"]]))  # fmt: skip
        else:  # chartqa
            label = row["label"][0] if isinstance(row["label"], list) else row["label"]
            item.update(text=row["query"] + "\n\nEnd with 'Answer: <short answer>'.", image=_image(row["image"]),
                        check=("short", str(label)))  # fmt: skip
        items.append(item)
    return items


def _final(text: str) -> str:
    found = re.findall(r"[Aa]nswer\s*[:：]\s*(.+)", text)
    return found[-1].strip().strip("*. ") if found else ""


def correct(check, content: str) -> bool:
    if check is None:
        return True
    kind, expected = check
    answer = _final(content)
    if kind == "letter":
        return answer[:1].upper() == expected
    numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
    if kind == "number":
        return bool(numbers) and float(numbers[0]) == float(expected)
    try:  # chartqa: a number within 5%, else the same words
        return bool(numbers) and abs(float(numbers[0]) - float(expected)) <= 0.05 * max(1.0, abs(float(expected)))
    except ValueError:
        return answer.lower().strip(" .%") == expected.lower().strip(" .%")


def ask(base_url: str, model: str, item: dict, seed: int, max_tokens: int) -> dict:
    content = [{"type": "text", "text": item["text"]}]
    if item["image"]:
        content.insert(0, {"type": "image_url", "image_url": {"url": item["image"]}})
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.6,
            "top_p": 0.95, "max_tokens": max_tokens, "seed": seed}  # fmt: skip
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "halo-sketch-eval/1.0"},
    )
    with urllib.request.urlopen(request, timeout=1200) as response:  # noqa: S310 - a local server
        choice = json.loads(response.read())["choices"][0]
    message = choice["message"]
    return {"finish": choice.get("finish_reason"), "content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or ""}  # fmt: skip


def row(item: dict, answer: dict) -> dict:
    """Halo's VLM SFT row, as training_row writes the sketch rows: messages and tools as JSON strings."""
    user = item["text"] if not item["image"] else [{"type": "image", "image": item["image"]},
                                                   {"type": "text", "text": item["text"]}]  # fmt: skip
    messages = [{"role": "user", "content": user},
                {"role": "assistant", "reasoning_content": answer["reasoning"], "content": answer["content"]}]  # fmt: skip
    return {"id": item["id"], "messages": json.dumps(messages), "tools": json.dumps([])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items = [item for source, (_, _, n) in SOURCES.items() for item in load(source, n, args.seed)]

    def one(item):
        try:
            answer = ask(args.base_url, args.model, item, args.seed, args.max_tokens)
        except Exception as exc:  # noqa: BLE001 - a failed request is dropped
            return item, None, repr(exc)[:200]
        if answer["finish"] != "stop" or not answer["content"].strip() or "<|message|>" in answer["content"]:
            return item, None, f"finish={answer['finish']}"
        if not answer["reasoning"]:
            return item, None, "no reasoning"
        if not correct(item["check"], answer["content"]):
            return item, None, "wrong"
        return item, answer, None

    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(one, items))
    report: dict = {}
    with args.out.open("w", encoding="utf-8") as out:
        for item, answer, why in results:
            stats = report.setdefault(item["source"], {"asked": 0, "kept": 0, "dropped": {}})
            stats["asked"] += 1
            if answer is None:
                key = "request" if why.startswith(("HTTP", "URLError", "Timeout", "RemoteDisconnected")) else why
                stats["dropped"][key] = stats["dropped"].get(key, 0) + 1
                continue
            stats["kept"] += 1
            out.write(json.dumps(row(item, answer)) + "\n")
    report["kept"] = sum(v["kept"] for k, v in report.items() if isinstance(v, dict))
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
