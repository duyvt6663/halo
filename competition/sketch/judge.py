"""Pick-the-option judge: build alternative readings of a model's edits, render each, and let a model choose one.

A request's answer (the ops of its apply_patches calls) is varied in the ways people's drawings were misread (E16,
E30): an edit nobody asked for (drop one), the right edit on a neighbouring layer (same op, another layer), and an
amount read too short or too long (scale a move, push a resize further or flip it). Each variant is rendered, and
the judge sees the request and up to four rendered options in one picture and answers with a letter."""

from copy import deepcopy
from math import hypot

from . import markup

MOVE_SCALES = (0.75, 1.33)
NEIGHBOURS = 2


def ops_of(messages: list[dict]) -> list[dict]:
    """The ops of every apply_patches call in a transcript, in order (later calls act on the earlier ones' draft)."""
    import json  # noqa: PLC0415

    ops = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            if call["function"]["name"] != "apply_patches":
                continue
            try:
                ops += json.loads(call["function"]["arguments"]).get("ops", [])
            except (ValueError, AttributeError):
                continue
    return ops


def _centre(layer: dict) -> tuple[float, float]:
    return layer["x"] + layer["width"] / 2, layer["y"] + layer["height"] / 2


def _neighbours(scene: dict, layer_id: str, op: str, count: int) -> list[str]:
    """The editable layers nearest to layer_id (by centre), of the same kind for text-only ops."""
    layer = markup.get_layer(scene, layer_id)
    if layer is None:
        return []
    text_only = op in ("text", "style") or (op == "color" and layer["kind"] == "text")
    pool = [
        other for other in scene["layers"]
        if other["id"] != layer_id and other.get("editable") and (not text_only or other["kind"] == "text")
    ]  # fmt: skip
    cx, cy = _centre(layer)
    pool.sort(key=lambda other: hypot(_centre(other)[0] - cx, _centre(other)[1] - cy))
    return [other["id"] for other in pool[:count]]


def variants(scene: dict, ops: list[dict]) -> list[tuple[str, list[dict]]]:
    """(family, ops) readings around ops, the original first; only readings that apply, one per distinct result."""
    out = [("own", ops)]
    if len(ops) > 1:
        out += [("drop", ops[:i] + ops[i + 1 :]) for i in range(len(ops))]
    for i, op in enumerate(ops):
        if "id" in op and op["op"] != "swap":
            for other in _neighbours(scene, op["id"], op["op"], NEIGHBOURS):
                out.append(("layer", [*ops[:i], {**op, "id": other}, *ops[i + 1 :]]))
        if op["op"] == "move":
            for scale in MOVE_SCALES:
                moved = {**op, "dx": round(op["dx"] * scale), "dy": round(op["dy"] * scale)}
                out.append(("amount", [*ops[:i], moved, *ops[i + 1 :]]))
        if op["op"] == "resize" and isinstance(op.get("percent"), (int, float)) and op["percent"] > 0:
            p = op["percent"]
            for q in (round(100 + (p - 100) * 1.6), round(100 + (p - 100) * 0.6), round(10000 / p)):
                if 10 <= q <= 400 and q != p:
                    out.append(("amount", [*ops[:i], {**op, "percent": q}, *ops[i + 1 :]]))
    seen, kept = set(), []
    for family, candidate in out:
        if not candidate:
            continue
        try:
            result = markup.apply_ops(scene, deepcopy(candidate))
        except ValueError:
            continue
        key = repr([{k: v for k, v in layer.items() if k != "image"} for layer in result["layers"]])
        if key not in seen:
            seen.add(key)
            kept.append((family, candidate))
    return kept


# --- rendering the options -------------------------------------------------------------------------------------------

LETTERS = "ABCD"
QUESTION = (
    "The top picture is a design with a person's pen marks asking for edits. Pictures A to {last} show the design "
    "after different edits, with the same pen marks drawn faintly on top so you can compare. Which picture makes "
    "exactly the edits the marks ask for, and nothing else? Answer with one letter."
)


def _ink(episode: dict):
    """The request's pen marks: the pixels where its picture differs from the design composed without them."""
    from PIL import Image, ImageChops, ImageFilter  # noqa: PLC0415

    from .crello import compose  # noqa: PLC0415
    from .tasks import image_data_url  # noqa: F401, PLC0415

    request = _request_image(episode)
    clean = compose(episode["scene"]).convert("RGB").resize(request.size)
    diff = ImageChops.difference(request, clean).convert("L").point(lambda v: 255 if v > 48 else 0)
    mask = diff.filter(ImageFilter.MaxFilter(3))
    ink = Image.new("RGBA", request.size, (0, 0, 0, 0))
    ink.paste(request, (0, 0), mask)
    return ink


def _request_image(episode: dict):
    import base64  # noqa: PLC0415
    import io  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    if episode.get("image") is not None:
        return episode["image"].convert("RGB")
    data = episode["image_url"].split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def render_option(episode: dict, ops: list[dict], ink=None):
    """The design after ops, with the request's pen marks at 45% on top."""
    from .crello import compose  # noqa: PLC0415
    from .showcase import _shown  # noqa: PLC0415

    after = markup.apply_ops(episode["scene"], deepcopy(ops))
    image = compose(_shown(episode["scene"], after)).convert("RGBA")
    ink = ink if ink is not None else _ink(episode)
    faint = ink.copy()
    faint.putalpha(ink.getchannel("A").point(lambda v: round(v * 0.45)))
    image = image.resize(ink.size)
    image.alpha_composite(faint)
    return image.convert("RGB")


def sheet(episode: dict, options: list, longest: int = 1280):
    """One picture: the request, then the options two by two at half its size, each labelled with its letter. A wide
    request sits on top of the options and a tall one beside them, so the options stay as large as the picture allows."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    request = _request_image(episode)
    tall = request.height > request.width
    scale = 1024 / (request.height if tall else request.width)
    w, h = round(request.width * scale), round(request.height * scale)
    cw, ch = w // 2, h // 2
    pad = 34
    rows = (len(options) + 1) // 2
    if tall:
        size, origin = (w + pad + 2 * cw, max(h, rows * (ch + pad))), (w + pad, 0)
    else:
        size, origin = (max(w, 2 * cw), h + pad + rows * (ch + pad)), (0, h + pad)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(request.resize((w, h)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=28)
    for k, option in enumerate(options):
        x, y = origin[0] + (k % 2) * cw, origin[1] + (k // 2) * (ch + pad)
        canvas.paste(option.resize((cw - 4, ch)), (x + 2, y))
        draw.rectangle((x + 2, y, x + 44, y + 40), fill="black")
        draw.text((x + 12, y + 4), LETTERS[k], fill="white", font=font)
    big = max(canvas.size)
    if big > longest:
        canvas = canvas.resize((round(canvas.width * longest / big), round(canvas.height * longest / big)))
    return canvas


# --- asking the judge ------------------------------------------------------------------------------------------------


def _post(base_url: str, body: dict, api_key: str | None) -> dict:
    import json  # noqa: PLC0415
    from urllib.request import Request, urlopen  # noqa: PLC0415

    headers = {"Content-Type": "application/json", "User-Agent": "halo-sketch-eval/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urlopen(request, timeout=300) as response:  # noqa: S310 - the endpoint the caller names
        return json.loads(response.read())


def ask(base_url: str, model: str, picture, count: int, api_key: str | None = None, mode: str = "letter") -> dict:
    """The judge's probability for each of the first count letters. mode "letter": read from the first token after
    "Answer:" (no reasoning; "mass" is the probability the letters had together). mode "think": the model reasons at
    low effort and writes its answer; the letter it names gets probability 1."""
    import re  # noqa: PLC0415
    from math import exp  # noqa: PLC0415

    from .tasks import image_data_url  # noqa: PLC0415

    user = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_data_url(picture)}},
        {"type": "text", "text": QUESTION.format(last=LETTERS[count - 1])},
    ]}  # fmt: skip
    if mode == "think":
        body = {"model": model, "messages": [user], "max_tokens": 1536, "temperature": 0,
                "chat_template_kwargs": {"reasoning_effort": "low"}}  # fmt: skip
        content = (_post(base_url, body, api_key)["choices"][0]["message"].get("content") or "").strip()
        found = re.findall(rf"\b([{LETTERS[:count]}])\b", content)
        probs = [0.0] * count
        if found:
            probs[LETTERS.index(found[-1])] = 1.0
        else:
            probs = [1.0 / count] * count
        return {"probs": probs, "mass": 1.0 if found else 0.0, "said": content[-80:]}
    body = {
        "model": model,
        "messages": [user, {"role": "assistant", "content": "Answer:"}],
        "add_generation_prompt": False,
        "continue_final_message": True,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 20,
    }
    top = _post(base_url, body, api_key)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    mass = [0.0] * count
    for entry in top:
        token = entry["token"].strip()
        if len(token) == 1 and token in LETTERS[:count]:
            mass[LETTERS.index(token)] += exp(entry["logprob"])
    total = sum(mass)
    probs = [m / total for m in mass] if total > 0 else [1.0 / count] * count
    return {"probs": probs, "mass": round(total, 4), "top": [(e["token"], round(e["logprob"], 2)) for e in top[:5]]}


def choose(
    episode: dict,
    ops: list[dict],
    base_url: str,
    model: str,
    api_key: str | None = None,
    margin: float = 0.0,
    mode: str = "letter",
) -> dict:
    """Pick among ops and its variants: groups of up to four (the model's own answer in the first), each group asked
    twice (as listed and reversed, to cancel position bias), winners meet until one is left. An option replaces the
    model's own answer only when the judge prefers it by more than margin."""
    readings = variants(episode["scene"], ops)
    if len(readings) == 1:
        return {"ops": ops, "family": "own", "options": 1, "asked": 0}
    ink = _ink(episode)
    pictures = {}

    def picture(k):
        if k not in pictures:
            pictures[k] = render_option(episode, readings[k][1], ink)
        return pictures[k]

    alive, asked, own_score, rounds = list(range(len(readings))), 0, None, []
    while len(alive) > 1:
        winners = []
        for start in range(0, len(alive), 4):
            group = alive[start : start + 4]
            if len(group) == 1:
                winners += group
                continue
            score, seen = [0.0] * len(group), []
            for order in (list(range(len(group))), list(reversed(range(len(group))))):
                got = ask(base_url, model, sheet(episode, [picture(group[i]) for i in order]), len(group), api_key,
                          mode)  # fmt: skip
                asked += 1
                seen.append({k: v for k, v in got.items() if k != "probs"})
                for position, i in enumerate(order):
                    score[i] += got["probs"][position] / 2
            best = max(range(len(group)), key=lambda i: score[i])
            if 0 in group:
                own_score = score[group.index(0)]
                if best != group.index(0) and score[best] - own_score <= margin:
                    best = group.index(0)
            rounds.append({"group": [readings[k][0] for k in group], "score": [round(s, 3) for s in score],
                           "asks": seen})  # fmt: skip
            winners.append(group[best])
        alive = winners
    family, chosen = readings[alive[0]]
    return {"ops": chosen, "family": family, "options": len(readings), "asked": asked, "own_score": own_score,
            "rounds": rounds}  # fmt: skip


# --- layer pixels ----------------------------------------------------------------------------------------------------
# Test episodes carry each layer's box, not its picture, so the options are drawn from a file of the test designs'
# layer pictures (judge.py pixels), read with plain json and gzip: the vLLM evaluation image has no pyarrow.


def design_id(episode_id: str) -> str:
    return episode_id.split("-", 1)[0]


def build_pixels(episode_paths: list[str], out: str) -> int:
    import base64  # noqa: PLC0415
    import gzip  # noqa: PLC0415
    import json  # noqa: PLC0415

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .crello import iter_designs  # noqa: PLC0415

    wanted = set()
    for path in episode_paths:
        with open(path, encoding="utf-8") as handle:
            wanted |= {design_id(json.loads(line)["id"]) for line in handle}
    store = {}
    for shard in range(4):
        path = hf_hub_download("cyberagent/crello", f"data/test-{shard:05d}-of-00004.parquet", repo_type="dataset")
        for design in iter_designs(path, rich=True):
            if design["id"] in wanted and design["id"] not in store:
                store[design["id"]] = {
                    layer["id"]: base64.b64encode(layer["image"]).decode() for layer in design["layers"]
                }
    with gzip.open(out, "wt", encoding="utf-8") as handle:
        json.dump(store, handle)
    return len(store)


def load_pixels(path: str) -> dict:
    import gzip  # noqa: PLC0415
    import json  # noqa: PLC0415

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def with_pixels(episode: dict, store: dict) -> dict:
    """The episode with each layer's picture from store; KeyError when the design or a layer is missing."""
    import base64  # noqa: PLC0415

    pictures = store[design_id(episode["id"])]
    scene = deepcopy(episode["scene"])
    for layer in scene["layers"]:
        layer["image"] = base64.b64decode(pictures[layer["id"]])
    return {**episode, "scene": scene}


# --- training rows ---------------------------------------------------------------------------------------------------
# Judge rows teach the picking step (E31: untrained, the adapter picks by letter position). Each row is a generator
# request whose true edits are known: the true edits and 1 or 3 near misses made by variants (an edit dropped, the
# same edit on a near layer, an amount off), rendered as the test-time sheet, the true one at a uniformly drawn letter.
# A 2-option row trains P(true) against P(other), the Bradley-Terry / RankNet loss on the letters; a 4-option row a
# softmax over four. The answer is "Answer: X", so the token after "Answer:" is the letter, as ask() reads it.

NEAR_MISS_ORDER = ("amount", "layer", "drop")  # hardest first: the same edit a little off is the closest wrong answer


def judge_row(episode: dict, rng) -> dict | None:
    """A training row for episode (scene with layer pictures), or None when it has no near miss."""
    import json  # noqa: PLC0415

    from .tasks import image_data_url  # noqa: PLC0415

    true = episode["edits"]
    misses = variants(episode["scene"], true)[1:]
    if not misses:
        return None
    count = 4 if rng.random() < 0.5 else 2
    picked, pool = [], list(misses)
    rng.shuffle(pool)
    for family in NEAR_MISS_ORDER:  # one of each family first, hardest first, then any
        for item in pool:
            if item[0] == family and item not in picked and len(picked) < count - 1:
                picked.append(item)
                break
    for item in pool:
        if item not in picked and len(picked) < count - 1:
            picked.append(item)
    options = [ops for _, ops in picked]
    rng.shuffle(options)
    target = rng.randrange(len(options) + 1)
    options.insert(target, true)
    ink = _ink(episode)
    image = sheet(episode, [render_option(episode, ops, ink) for ops in options])
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image_data_url(image)},
            {"type": "text", "text": QUESTION.format(last=LETTERS[len(options) - 1])},
        ]},
        {"role": "assistant", "content": f"Answer: {LETTERS[target]}"},
    ]  # fmt: skip
    return {
        "id": f"{episode['id']}-judge",
        "messages": json.dumps(messages),
        "tools": "[]",
        "judge": {"options": len(options), "answer": LETTERS[target], "families": ["true"] + [f for f, _ in picked]},
    }


def _rows_shard(job: tuple) -> list[str]:
    import json  # noqa: PLC0415
    from random import Random  # noqa: PLC0415

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .crello import iter_designs  # noqa: PLC0415
    from .tasks import build_episode  # noqa: PLC0415

    shard, per_shard, seed, cache = job
    if cache:
        from pathlib import Path  # noqa: PLC0415

        markup.use_word_cache(Path(cache), Path(cache).with_name(f"wordboxes-judge-part-{shard}.json"))
    path = hf_hub_download("cyberagent/crello", f"data/train-{shard:05d}-of-00031.parquet", repo_type="dataset")
    rng, lines = Random(f"{seed}/judge/{shard}"), []
    for index, design in enumerate(iter_designs(path, rich=True)):
        if len(lines) >= per_shard:
            break
        version = 6 if rng.random() < 0.65 else 4
        try:
            episode = build_episode(design, index, seed, version=version, clean=True)
        except ValueError:
            continue
        if episode is None:
            continue
        episode["api"] = 2
        try:
            row = judge_row(episode, rng)
        except (ValueError, KeyError):
            continue
        if row is not None:
            lines.append(json.dumps(row))
    return lines


def build_rows(out: str, count: int, shards: list[int], seed: int, cache: str | None = None) -> dict:
    """count judge rows over shards (in parallel), written to out without the "judge" bookkeeping field; returns the
    letter and option-count balance."""
    import json  # noqa: PLC0415
    from collections import Counter  # noqa: PLC0415
    from multiprocessing import Pool  # noqa: PLC0415

    per_shard = -(-count // len(shards))
    with Pool(len(shards)) as pool:
        lines = [
            line for part in pool.map(_rows_shard, [(s, per_shard, seed, cache) for s in shards]) for line in part
        ]
    lines = lines[:count]
    balance = Counter()
    with open(out, "w", encoding="utf-8") as handle:
        for line in lines:
            row = json.loads(line)
            meta = row.pop("judge")
            balance[f"{meta['options']}:{meta['answer']}"] += 1
            handle.write(json.dumps(row) + "\n")
    return {"rows": len(lines), "balance": dict(sorted(balance.items()))}


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 4 and sys.argv[1] == "pixels":
        sys.stdout.write(f"{build_pixels(sys.argv[3:], sys.argv[2])} designs\n")
    elif len(sys.argv) >= 6 and sys.argv[1] == "rows":
        import json

        shards = [int(s) for s in sys.argv[4].split(",")]
        cache = sys.argv[6] if len(sys.argv) > 6 else None
        sys.stdout.write(json.dumps(build_rows(sys.argv[2], int(sys.argv[3]), shards, int(sys.argv[5]), cache)) + "\n")
    else:
        sys.exit(
            "usage: python -m competition.sketch.judge pixels <out.json.gz> <episodes.jsonl>...\n"
            "       python -m competition.sketch.judge rows <out.jsonl> <count> <shard,shard,...> <seed> [wordbox cache]"
        )
