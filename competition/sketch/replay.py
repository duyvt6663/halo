"""General replay rows for SFT v2 (E17) and v4.1: the base model's own answers, with its reasoning, on general prompts.

Training only on sketch requests cost Muse Glimmer general skills (E14, E19). These rows mix the base model's own
reasoned answers on general prompts into SFT, so the adapter keeps answering the way the base does. Sources are
disjoint from the general check's benchmarks (MMLU-Pro, MMStar): UltraChat prompts, GSM8K, ARC-Challenge, A-OKVQA and
ChartQA training splits. Answers with a reference (all but UltraChat) are kept only when correct; every kept answer
finished on its own and holds no tool-call text.

v4.1 adds two sources for what v4 lost on the general check (E27: BFCL tool use 87.7 to 80.3, half of the lost items
malformed tool calls; MMStar 75.0 to 70.0): APIGen function-calling requests (argilla/apigen-function-calling, the
xLAM 60k set and its synthetic extension, disjoint from BFCL), asked with their tools and kept only when the base's
calls match the reference (names and arguments), or when it answers in text where no tool fits; and ScienceQA's
training questions that carry an image. The v2 sources keep their sampling, so the old rows reproduce:

    python -m competition.sketch.replay --base-url http://127.0.0.1:8000/v1 --model <served base> --out replay.jsonl
    python -m competition.sketch.replay ... --sources apigen,scienceqa,aokvqa,chartqa --seed 8 \
        --skip replay.jsonl --out replay-v41.jsonl      # v4.1's new rows, none repeating a v2 row's prompt
"""

import argparse
import base64
import hashlib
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
    "apigen": ("argilla/apigen-function-calling", "data/train-00000-of-00001.parquet", 2000),
    "scienceqa": ("derek-thomas/ScienceQA", "data/train-00000-of-00001-1028f23e353fbe3e.parquet", 700),
}
V41_COUNTS = {"aokvqa": 600, "chartqa": 600}  # with --sources: more image rows than v2 asked
TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # what an OpenAI-style tool name allows
XLAM_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array",
              "dict": "object", "set": "array", "tuple": "array", "any": "string"}  # fmt: skip


def _xlam_type(text: str) -> str:
    head = re.split(r"[\[ ,(]", text.strip())[0].lower()
    return XLAM_TYPES.get(head, "string")


def xlam_tool(fn: dict) -> dict:
    """An xLAM function (parameters as {name: {type: "str, optional", description, default}}) as an OpenAI tool."""
    properties, required = {}, []
    for name, spec in (fn.get("parameters") or {}).items():
        kind = str(spec.get("type", "str"))
        properties[name] = {"type": _xlam_type(kind), "description": str(spec.get("description", ""))}
        if "optional" not in kind.lower():
            required.append(name)
    return {"type": "function", "function": {"name": fn["name"], "description": fn.get("description") or "",
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}  # fmt: skip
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
    if source == "scienceqa":
        table = [row for row in table if row["image"]]
    rows = random.Random(f"{seed}/{source}").sample(table, min(count, len(table)))
    items = []
    for i, row in enumerate(rows):
        item = {"id": f"{source}-{i}", "source": source, "image": None, "check": None, "tools": None}
        if source == "apigen":  # xLAM rows list xLAM functions; the synthetic (distilabel) rows list OpenAI tools
            try:
                functions = json.loads(row["tools"])
            except (TypeError, json.JSONDecodeError):
                continue
            try:
                answers = json.loads(row["answers"])
            except (TypeError, json.JSONDecodeError):
                answers = []  # a synthetic row's text answer: no tool fits the query
            tools = [f if "function" in f else xlam_tool(f) for f in functions if isinstance(f, dict)]
            if not tools or any(not TOOL_NAME.match(t["function"].get("name") or "") for t in tools):
                continue
            item.update(text=row["query"], tools=tools, check=("calls", answers if isinstance(answers, list) else []))
        elif source == "scienceqa":
            options = "\n".join(f"{LETTERS[k]}. {t}" for k, t in enumerate(row["choices"]))
            context = f"Context: {row['hint']}\n\n" if row.get("hint") else ""
            item.update(text=f"{context}{row['question']}\n\n{options}\n\n{MC}", image=_image(row["image"]),
                        check=("letter", LETTERS[row["answer"]]))  # fmt: skip
        elif source == "ultrachat":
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


def _equal(got, want) -> bool:
    """A called argument against the reference: strings without case or surrounding space, numbers by value, lists
    and dicts item by item."""
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return float(got) == float(want)
    if isinstance(want, str) and isinstance(got, str):
        return got.strip().casefold() == want.strip().casefold()
    if isinstance(want, list) and isinstance(got, list):
        return len(got) == len(want) and all(_equal(g, w) for g, w in zip(got, want, strict=True))
    if isinstance(want, dict) and isinstance(got, dict):
        return got.keys() == want.keys() and all(_equal(got[k], want[k]) for k in want)
    return got == want


def calls_match(expected: list[dict], message: dict) -> bool:
    """The reply's tool calls are the reference's, in any order (each name with exactly its arguments); with no
    reference call, the reply calls nothing and answers in text."""
    calls = message.get("tool_calls") or []
    if not expected:
        return not calls and bool((message.get("content") or "").strip())
    if len(calls) != len(expected):
        return False
    left = list(expected)
    for call in calls:
        function = call.get("function") or {}
        try:
            args = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            return False
        hit = next((e for e in left if e.get("name") == function.get("name")
                    and _equal(args, e.get("arguments") or {})), None)  # fmt: skip
        if hit is None:
            return False
        left.remove(hit)
    return True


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
    if item.get("tools"):
        body.update(tools=item["tools"], tool_choice="auto")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "halo-sketch-eval/1.0"},
    )
    with urllib.request.urlopen(request, timeout=1200) as response:  # noqa: S310 - a local server
        choice = json.loads(response.read())["choices"][0]
    message = choice["message"]
    return {"finish": choice.get("finish_reason"), "content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
            "tool_calls": message.get("tool_calls") or []}  # fmt: skip


def row(item: dict, answer: dict) -> dict:
    """Halo's VLM SFT row, as training_row writes the sketch rows: messages and tools as JSON strings."""
    user = item["text"] if not item["image"] else [{"type": "image", "image": item["image"]},
                                                   {"type": "text", "text": item["text"]}]  # fmt: skip
    reply = {"role": "assistant", "reasoning_content": answer["reasoning"], "content": answer["content"]}
    if answer.get("tool_calls"):
        reply.update(content=None, tool_calls=[
            {"id": f"call_{k + 1}", "type": "function",
             "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
            for k, c in enumerate(answer["tool_calls"])])  # fmt: skip
    messages = [{"role": "user", "content": user}, reply]
    return {"id": item["id"], "messages": json.dumps(messages), "tools": json.dumps(item.get("tools") or [])}


def _prompt_key(text: str, image: str | None) -> str:
    return hashlib.sha256(((image or "")[:4096] + "\n" + text).encode()).hexdigest()


def _seen(path: Path) -> set[str]:
    """The prompts of an earlier replay file, so a new file repeats none of them."""
    keys = set()
    for line in path.open(encoding="utf-8"):
        if line.strip():
            user = json.loads(json.loads(line)["messages"])[0]["content"]
            if isinstance(user, list):
                image = next((p["image"] for p in user if p.get("type") == "image"), None)
                text = next((p["text"] for p in user if p.get("type") == "text"), "")
            else:
                image, text = None, user
            keys.add(_prompt_key(text, image))
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", default=None,
                        help="comma-separated subset of the sources (default: the v2 set, as replay.jsonl was built); "
                             "with it, A-OKVQA and ChartQA ask V41_COUNTS items")  # fmt: skip
    parser.add_argument("--skip", type=Path, default=None, help="an earlier replay file whose prompts to leave out")
    args = parser.parse_args()

    v2 = ("ultrachat", "gsm8k", "arc", "aokvqa", "chartqa")
    chosen = args.sources.split(",") if args.sources else list(v2)
    unknown = [s for s in chosen if s not in SOURCES]
    if unknown:
        parser.error(f"unknown sources {unknown}; choose from {list(SOURCES)}")
    counts = {s: (V41_COUNTS.get(s, SOURCES[s][2]) if args.sources else SOURCES[s][2]) for s in chosen}
    items = [item for source in chosen for item in load(source, counts[source], args.seed)]
    if args.skip:
        seen = _seen(args.skip)
        items = [item for item in items if _prompt_key(item["text"], item["image"]) not in seen]

    def one(item):
        try:
            answer = ask(args.base_url, args.model, item, args.seed, args.max_tokens)
        except Exception as exc:  # noqa: BLE001 - a failed request is dropped
            return item, None, repr(exc)[:200]
        if "<|message|>" in answer["content"] or "invoke>" in answer["content"]:
            return item, None, "tool text in content"
        if not answer["reasoning"]:
            return item, None, "no reasoning"
        if item.get("tools"):
            if answer["finish"] not in ("stop", "tool_calls"):
                return item, None, f"finish={answer['finish']}"
            return (item, answer, None) if calls_match(item["check"][1], answer) else (item, None, "wrong call")
        if answer["finish"] != "stop" or not answer["content"].strip() or answer["tool_calls"]:
            return item, None, f"finish={answer['finish']}"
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
