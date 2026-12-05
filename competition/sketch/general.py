"""General-ability check: does the sketch adapter keep the base model's general skills?

Scores a model behind an OpenAI-compatible endpoint on fixed random samples of public benchmarks, one per skill the
judges' general check names: general knowledge (MMLU-Pro, TIGER-Lab/MMLU-Pro), image questions (MMStar,
Lin-Chen/MMStar), math (GSM8K, openai/gsm8k), instruction following (IFEval, google/IFEval, strict prompt-level) and
tool use (BFCL v3 simple, gorilla-llm/Berkeley-Function-Calling-Leaderboard: one call, its arguments checked against
the possible answers). Same prompt, sampling and items for every model, so base and adapter compare item by item.

    python -m competition.sketch.general --base-url http://127.0.0.1:8000/v1 --model <served name> --out <file.jsonl>

IFEval needs Google's checker (google-research/instruction_following_eval: instructions.py, instructions_registry.py,
instructions_util.py, with langdetect, absl-py, immutabledict and nltk<3.9) in a folder named by --ifeval-lib; tool use
needs the server started with --enable-auto-tool-choice and the model's tool-call parser.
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
    # name: (repo, file in the repo)
    "mmstar": ("Lin-Chen/MMStar", "mmstar.parquet"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"),
    "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
    "ifeval": ("google/IFEval", "ifeval_input_data.jsonl"),
    "bfcl": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "BFCL_v3_simple.json"),
}
MATH_INSTRUCTION = "Solve it step by step, then give the final answer on its own last line as 'Answer: <number>'."
LETTERS = "ABCDEFGHIJ"
INSTRUCTION = "Answer with the letter of the correct option only, as in 'Answer: B'."


def load(bench: str, count: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415 - only the loader needs it
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    repo, path = BENCHES[bench]
    local = hf_hub_download(repo, path, repo_type="dataset")
    if path.endswith(".parquet"):
        table = pq.read_table(local).to_pylist()
    else:
        table = [json.loads(line) for line in Path(local).read_text(encoding="utf-8").splitlines() if line.strip()]
    if bench == "bfcl":
        answers = Path(hf_hub_download(repo, "possible_answer/" + path, repo_type="dataset")).read_text(
            encoding="utf-8"
        )
        truth = {row["id"]: row["ground_truth"] for row in map(json.loads, answers.splitlines()) if row}
        table = [{**row, "ground_truth": truth[row["id"]]} for row in table if row["id"] in truth]
    rows = random.Random(seed).sample(table, min(count, len(table)))
    items = []
    for row in rows:
        if bench == "gsm8k":
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            items.append({"id": row["question"][:60], "text": f"{row['question']}\n\n{MATH_INSTRUCTION}", "image": None,
                          "answer": gold, "category": ""})  # fmt: skip
        elif bench == "ifeval":
            items.append({"id": str(row["key"]), "text": row["prompt"], "image": None, "answer": None, "category": "",
                          "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]})  # fmt: skip
        elif bench == "bfcl":
            question = row["question"][0]
            items.append({"id": row["id"], "messages": question, "text": question[-1]["content"], "image": None,
                          "answer": row["ground_truth"], "category": "",
                          "tools": [_tool(function) for function in row["function"]]})  # fmt: skip
        elif bench == "mmstar":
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


def _schema(schema: dict) -> dict:
    """A BFCL parameter schema in JSON Schema's types (BFCL writes dict, float, tuple and any)."""
    schema = dict(schema)
    kind = schema.get("type")
    schema["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(kind, kind)
    if "properties" in schema:
        schema["properties"] = {name: _schema(value) for name, value in schema["properties"].items()}
    if isinstance(schema.get("items"), dict):
        schema["items"] = _schema(schema["items"])
    return schema


def _tool(function: dict) -> dict:
    name = function["name"].replace(".", "_")  # OpenAI tool names allow no dots
    return {"type": "function", "function": {"name": name, "description": function.get("description", ""),
                                             "parameters": _schema(function["parameters"])}}  # fmt: skip


def ask(base_url: str, model: str, item: dict, seed: int, max_tokens: int) -> tuple[dict, int, int | None]:
    """The reply message, the length of its reasoning in characters, and the tokens it generated."""
    content = [{"type": "text", "text": item["text"]}]
    if item["image"]:
        content.insert(0, {"type": "image_url", "image_url": {"url": item["image"]}})
    body = {
        "model": model,
        "messages": item.get("messages") or [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if item.get("tools"):
        body.update(tools=item["tools"], tool_choice="auto")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "halo-sketch-eval/1.0"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:  # noqa: S310 - a local server
        answer = json.loads(response.read())
    message = answer["choices"][0]["message"]
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return message, len(reasoning), (answer.get("usage") or {}).get("completion_tokens")


def letter(text: str) -> str | None:
    found = re.findall(r"[Aa]nswer\s*[:：]?\s*\(?([A-J])\b", text) or re.findall(r"\b([A-J])\b", text)
    return found[-1] if found else None


def number(text: str) -> str | None:
    found = re.findall(r"[Aa]nswer\s*[:：]?\s*\**\s*\$?(-?[\d,]*\.?\d+)", text) or re.findall(r"-?[\d,]*\.?\d+", text)
    return found[-1].replace(",", "") if found else None


def _same(value, allowed) -> bool:
    """BFCL's comparison of one argument value with one possible answer, simplified: strings compare without case,
    spaces and punctuation; numbers by value; lists item by item; dicts key by key."""
    if isinstance(allowed, str) and isinstance(value, str):
        squash = lambda s: re.sub(r"[ ,./\-_*^]", "", s.casefold())  # noqa: E731
        return squash(value) == squash(allowed)
    if isinstance(allowed, bool) or isinstance(value, bool):
        return value is allowed
    if isinstance(allowed, (int, float)) and isinstance(value, (int, float)):
        return float(value) == float(allowed)
    if isinstance(allowed, list) and isinstance(value, list):
        return len(value) == len(allowed) and all(_same(v, a) for v, a in zip(value, allowed, strict=True))
    if isinstance(allowed, dict) and isinstance(value, dict):
        return all(key in allowed and any(_same(v, a) for a in allowed[key]) for key, v in value.items()) and all(
            key in value or "" in options for key, options in allowed.items()
        )
    return value == allowed


def tool_call_ok(item: dict, message: dict) -> bool:
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return False
    ((name, allowed),) = item["answer"][0].items()
    function = calls[0].get("function") or {}
    if function.get("name") != name.replace(".", "_"):
        return False
    try:
        args = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError:
        return False
    return all(key in allowed and any(_same(value, a) for a in allowed[key]) for key, value in args.items()) and all(
        key in args or "" in options for key, options in allowed.items()
    )


def instructions_followed(item: dict, reply: str) -> list[bool]:
    """IFEval's strict check of each instruction in the prompt (Google's instructions_registry)."""
    from instruction_following_eval import instructions_registry  # noqa: PLC0415 - fetched by the job (--ifeval-lib)

    followed = []
    for index, instruction_id in enumerate(item["instruction_id_list"]):
        instruction = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        instruction.build_description(**{k: v for k, v in (item["kwargs"][index] or {}).items() if v is not None})
        if "prompt" in (instruction.get_instruction_args() or {}):
            instruction.build_description(prompt=item["text"])
        followed.append(bool(reply.strip()) and bool(instruction.check_following(reply)))
    return followed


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
    parser.add_argument("--ifeval-lib", type=Path, default=None, help="folder holding instruction_following_eval/")
    args = parser.parse_args()
    if args.ifeval_lib:
        sys.path.insert(0, str(args.ifeval_lib))
    benches = args.bench or ["mmlu_pro", "mmstar", "gsm8k", "ifeval", "bfcl"]
    if "ifeval" in benches:
        from instruction_following_eval import instructions_registry  # noqa: F401, PLC0415 - fail before the requests

    summary = {"model": args.model}
    with args.out.open("w", encoding="utf-8") as out:
        for bench in benches:
            items = load(bench, args.count, args.seed)

            def one(item, bench=bench):
                try:
                    (message, reasoning, tokens), error = (
                        ask(args.base_url, args.model, item, args.seed, args.max_tokens),
                        None,
                    )
                except Exception as exc:  # noqa: BLE001 - a failed request counts as wrong
                    message, reasoning, tokens, error = {}, 0, None, repr(exc)[:300]
                reply = message.get("content") or ""
                extra = {}
                if bench == "gsm8k":
                    picked = number(reply)
                    correct = picked is not None and abs(float(picked) - float(item["answer"])) < 1e-6
                elif bench == "ifeval":
                    followed = instructions_followed(item, reply) if not error else [False]
                    picked, correct, extra = None, all(followed), {"followed": followed}
                elif bench == "bfcl":
                    calls = message.get("tool_calls") or []
                    picked = [c.get("function") for c in calls] or None
                    correct = tool_call_ok(item, message)
                else:
                    picked = letter(reply)
                    correct = picked == item["answer"]
                return {"bench": bench, "id": item["id"], "answer": item["answer"], "picked": picked,
                        "correct": correct, "error": error, "reasoning_chars": reasoning, "tokens": tokens,
                        "tool_text": "<|message|>" in reply, "reply": reply[-400:], **extra}  # fmt: skip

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
            if bench == "ifeval":
                followed = [f for r in rows for f in r["followed"]]
                summary[bench]["instruction_accuracy"] = round(sum(followed) / max(1, len(followed)), 4)
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
