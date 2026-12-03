"""Generate original poster revision episodes and matched tool demonstrations."""

import json
import re
from collections.abc import Callable
from random import Random

from .episode import (
    BATCH_TOOLS,
    EDIT_TARGETS,
    TOOLS,
    Message,
    apply_patch,
    apply_patches,
    get_layer,
    grade_episode,
    layout_issues,
    play_episode,
    scripted_policy,
    tool_message,
)
from .scene import EVAL_FAMILIES, TRAIN_FAMILIES, build_scene

EDIT_SEQUENCES = {
    "train": (("move", "resize"), ("resize", "remove"), ("remove", "move")),
    "eval": (("move", "remove"), ("remove", "resize"), ("resize", "move")),
}
LAYOUT_FAMILIES = {"train": TRAIN_FAMILIES, "eval": EVAL_FAMILIES}
MULTI_MARKS = (1, 2, 3, 4)
NAMINGS = ("named", "marks", "mixed")
STYLES = ("exact", "loose")
LOOSE_REACH = 12
LOOSE_MARGIN = 12
LOOSE_RULES = (
    "Each mark has an id. An arrow moves a layer by the arrow's displacement, a circle shrinks a layer to 75% of "
    "its current size around its center, and a cross removes a layer. A mark the request assigns to a layer edits "
    "that layer. Any other mark edits the layer nearest its anchor: the arrow's start or the circle's or cross's "
    "center. A point inside a layer's bounds is at distance 0 from it."
)
MARK_RULES = (
    "Apply every mark in the sketch. An arrow moves the layer under its start point by the arrow's displacement. "
    "A circle shrinks the layer under its center to 75% of its current size, keeping its center. "
    "A cross removes the layer under its center."
)


def build_edit(scene: dict, target: str, op: str, rng: Random) -> dict | None:
    fixed = {"id": target, "op": op}
    if op != "move":
        return dict(fixed, percent=75) if op == "resize" else fixed
    offsets = [(28, 0), (-28, 0), (0, 28), (0, -28)]
    rng.shuffle(offsets)
    for dx, dy in offsets:
        patch = dict(fixed, dx=dx, dy=dy)
        if not layout_issues(apply_patch(scene, patch)):
            return patch
    return None


def build_request(scene: dict, patch: dict, turn: int, scrambled_mark: bool) -> dict:
    layer = get_layer(scene, patch["id"])
    assert layer is not None
    x, y = layer["x"] + layer["width"] // 2, layer["y"] + layer["height"] // 2
    # Distractor marks land between two layers. The user's description still identifies the intended layer.
    if scrambled_mark:
        other = min(
            (item for item in scene["layers"] if item["id"] not in ("background", layer["id"])),
            key=lambda item: (item["x"] + item["width"] / 2 - x) ** 2 + (item["y"] + item["height"] / 2 - y) ** 2,
        )
        other_x = other["x"] + other["width"] // 2
        other_y = other["y"] + other["height"] // 2
        x, y = ((x + 2 * other_x) // 3, (y + 2 * other_y) // 3)
    op, label = patch["op"], layer["label"]
    if op == "move":
        sketch = {"type": "arrow", "start": [x, y], "end": [x + patch["dx"], y + patch["dy"]]}
        instruction = f"Move the {label} by the arrow's displacement."
    elif op == "resize":
        sketch = {"type": "circle", "center": [x, y], "radius": max(18, min(layer["width"], layer["height"]) // 2)}
        instruction = f"Shrink the {label} to 75% of its current size while keeping its center."
    else:
        sketch = {"type": "cross", "center": [x, y], "radius": 16}
        instruction = f"Remove the {label}."
    preserve = " Keep everything else as it is." if turn == 0 else " Keep the previous edit and all unrelated layers."
    return {"instruction": instruction + preserve, "sketch": sketch, "coordinates": "pixels from top left"}


def _interior_point(layer: dict, rng: Random) -> tuple[int, int]:
    """A point inside the layer's box. Foreground layers never overlap, so the point names one layer."""
    margin_x, margin_y = min(8, layer["width"] // 4), min(8, layer["height"] // 4)
    return (
        rng.randint(layer["x"] + margin_x, layer["x"] + layer["width"] - 1 - margin_x),
        rng.randint(layer["y"] + margin_y, layer["y"] + layer["height"] - 1 - margin_y),
    )


def _mark(layer: dict, patch: dict, rng: Random) -> dict:
    x, y = _interior_point(layer, rng)
    if patch["op"] == "move":
        return {"type": "arrow", "start": [x, y], "end": [x + patch["dx"], y + patch["dy"]]}
    if patch["op"] == "resize":
        return {"type": "circle", "center": [x, y], "radius": max(18, min(layer["width"], layer["height"]) // 2)}
    return {"type": "cross", "center": [x, y], "radius": 16}


def _named_instruction(patch: dict, label: str) -> str:
    if patch["op"] == "move":
        return f"Move the {label} by its arrow's displacement."
    if patch["op"] == "resize":
        return f"Shrink the {label} to 75% of its current size while keeping its center."
    return f"Remove the {label}."


def box_distance(layer: dict, x: float, y: float) -> float:
    dx = max(layer["x"] - x, 0, x - (layer["x"] + layer["width"]))
    dy = max(layer["y"] - y, 0, y - (layer["y"] + layer["height"]))
    return (dx * dx + dy * dy) ** 0.5


def nearest_layer(scene: dict, x: float, y: float) -> tuple[str, float]:
    """The editable layer nearest a point, and how much farther the runner-up is."""
    ranked = sorted(
        (box_distance(layer, x, y), layer["id"]) for layer in scene["layers"] if layer["id"] in EDIT_TARGETS
    )
    gap = ranked[1][0] - ranked[0][0] if len(ranked) > 1 else float("inf")
    return ranked[0][1], gap


def _loose_anchor(scene: dict, layer: dict, named: bool, rng: Random) -> tuple[int, int]:
    """Unnamed: near the target, which stays clearly nearest. Named: between the target and its neighbor."""
    center_x, center_y = layer["x"] + layer["width"] / 2, layer["y"] + layer["height"] / 2
    if named:
        others = [item for item in scene["layers"] if item["id"] in EDIT_TARGETS and item["id"] != layer["id"]]
        if others:
            other = min(others, key=lambda item: box_distance(item, center_x, center_y))
            share = rng.uniform(0.45, 0.7)
            other_x, other_y = other["x"] + other["width"] / 2, other["y"] + other["height"] / 2
            return round(center_x + share * (other_x - center_x)), round(center_y + share * (other_y - center_y))
    for _ in range(200):
        x = rng.randint(layer["x"] - LOOSE_REACH, layer["x"] + layer["width"] + LOOSE_REACH)
        y = rng.randint(layer["y"] - LOOSE_REACH, layer["y"] + layer["height"] + LOOSE_REACH)
        target, gap = nearest_layer(scene, x, y)
        if target == layer["id"] and gap >= LOOSE_MARGIN and 0 <= x < scene["width"] and 0 <= y < scene["height"]:
            return x, y
    return round(center_x), round(center_y)


def _loose_mark(scene: dict, layer: dict, patch: dict, named: bool, rng: Random) -> dict:
    x, y = _loose_anchor(scene, layer, named, rng)
    if patch["op"] == "move":
        return {"type": "arrow", "start": [x, y], "end": [x + patch["dx"], y + patch["dy"]]}
    if patch["op"] == "resize":
        reach = ((layer["width"] / 2) ** 2 + (layer["height"] / 2) ** 2) ** 0.5
        return {"type": "circle", "center": [x, y], "radius": max(18, round(reach * rng.uniform(0.7, 1.1)))}
    return {"type": "cross", "center": [x, y], "radius": 16}


def _assigned_instruction(mark_id: str, patch: dict, label: str) -> str:
    verb = {"move": "move", "resize": "shrink", "remove": "remove"}[patch["op"]]
    return f"{mark_id}: {verb} the {label}."


def build_loose_request(scene: dict, patches: list[dict], turn: int, naming: str, rng: Random) -> dict:
    """Marks carry ids. Named marks sit between two layers, so their assignment decides the target."""
    marked = [(patch, get_layer(scene, patch["id"])) for patch in patches]
    rng.shuffle(marked)
    if naming == "named":
        assigned = [True] * len(marked)
    elif naming == "marks":
        assigned = [False] * len(marked)
    else:
        assigned = [rng.random() < 0.5 for _ in marked]
        if len(marked) > 1 and len(set(assigned)) == 1:
            assigned[rng.randrange(len(marked))] = not assigned[0]
    sketch = []
    lines = []
    for number, ((patch, layer), named) in enumerate(zip(marked, assigned, strict=True), start=1):
        mark_id = f"m{number}"
        sketch.append({"id": mark_id, **_loose_mark(scene, layer, patch, named, rng)})
        if named:
            lines.append(_assigned_instruction(mark_id, patch, layer["label"]))
    if not all(assigned):
        lines.append("Apply the other marks." if any(assigned) else "Apply every mark.")
    preserve = " Keep everything else as it is." if turn == 0 else " Keep the previous edits and all unrelated layers."
    return {
        "rules": LOOSE_RULES,
        "instruction": " ".join(lines) + preserve,
        "sketch": sketch,
        "coordinates": "pixels from top left",
    }


def build_multi_request(scene: dict, patches: list[dict], turn: int, naming: str, rng: Random) -> dict:
    """One request whose sketch carries a mark per edit, listed in shuffled order."""
    marked = [(patch, get_layer(scene, patch["id"])) for patch in patches]
    rng.shuffle(marked)
    sketch = [_mark(layer, patch, rng) for patch, layer in marked]
    if naming == "named":
        instruction = " ".join(_named_instruction(patch, layer["label"]) for patch, layer in marked)
    else:
        instruction = MARK_RULES
    preserve = " Keep everything else as it is." if turn == 0 else " Keep the previous edits and all unrelated layers."
    return {"instruction": instruction + preserve, "sketch": sketch, "coordinates": "pixels from top left"}


def _sample_turn(scene: dict, targets: list[str], count: int, rng: Random) -> list[dict] | None:
    """Pick distinct targets and operations whose combined result keeps a valid layout."""
    for _ in range(200):
        chosen = rng.sample(targets, count)
        patches = [build_edit(scene, target, rng.choice(("move", "resize", "remove")), rng) for target in chosen]
        if None not in patches and not layout_issues(apply_patches(scene, patches)):
            return patches
    return None


def build_multi_episode(split: str, index: int, seed: int, marks: int, naming: str, style: str = "exact") -> dict:
    """Turn one carries several marks; turn two adds one more edit that must not undo them.

    Scenes and reference edits depend on split, index, seed and mark count, not on naming, so the named and
    mark-only conditions compare the same edits."""
    if marks not in MULTI_MARKS or naming not in NAMINGS or style not in STYLES:
        raise ValueError("Unsupported multi-mark configuration.")
    if style == "exact" and naming == "mixed":
        raise ValueError("Mixed naming needs loose marks.")
    families = LAYOUT_FAMILIES[split]
    family = families[index % len(families)]
    episode_seed = Random(f"{seed}/multi/{split}/{marks}/{index}").getrandbits(32)
    rng = Random(episode_seed)
    scene = build_scene(family, episode_seed)
    if layout_issues(scene):
        raise ValueError(f"Invalid source layout for {family}.")
    first = _sample_turn(scene, list(EDIT_TARGETS), marks, rng)
    if first is None:
        raise ValueError(f"No valid {marks}-mark edit in {family}.")
    after_first = apply_patches(scene, first)
    untouched = [target for target in EDIT_TARGETS if target not in {patch["id"] for patch in first}]
    second = _sample_turn(after_first, untouched, 1, rng)
    if second is None:
        raise ValueError(f"No valid follow-up edit in {family}.")
    # Marks are placed on the scene each request sees. With exact marks only the instruction depends on naming.
    if style == "exact":
        requests = [
            build_multi_request(scene, first, 0, naming, Random(f"{episode_seed}/marks/0")),
            build_multi_request(after_first, second, 1, naming, Random(f"{episode_seed}/marks/1")),
        ]
    else:
        requests = [
            build_loose_request(scene, first, 0, naming, Random(f"{episode_seed}/loose/{naming}/0")),
            build_loose_request(after_first, second, 1, naming, Random(f"{episode_seed}/loose/{naming}/1")),
        ]
    prefix = "multi" if style == "exact" else "loose"
    return {
        "id": f"{prefix}{marks}-{naming}-{split}-{index:04}",
        "family": family,
        "scene": scene,
        "requests": requests,
        "edits": [first, second],
        "tools": "batch",
        "commit_on_reply": True,
        "call_budget": marks + 6,
    }


def build_episode(split: str, index: int, seed: int) -> dict:
    """Use disjoint layout families and ordered edit pairs for training and screening."""
    families = LAYOUT_FAMILIES[split]
    family = families[index % len(families)]
    episode_seed = Random(f"{seed}/{split}/{index}").getrandbits(32)
    rng = Random(episode_seed)
    scene = build_scene(family, episode_seed)
    if layout_issues(scene):
        raise ValueError(f"Invalid source layout for {family}.")
    draft = scene
    edits = []
    requests = []
    targets = list(EDIT_TARGETS)
    for turn, op in enumerate(EDIT_SEQUENCES[split][index % len(EDIT_SEQUENCES[split])]):
        rng.shuffle(targets)
        for target in targets:
            edit = build_edit(draft, target, op, rng)
            if edit is not None:
                updated = apply_patch(draft, edit)
                if not layout_issues(updated):
                    break
        else:
            raise ValueError(f"No valid {op} in {family}.")
        requests.append(build_request(draft, edit, turn, (index + turn) % 3 == 0))
        edits.append(edit)
        draft = updated
        targets.remove(target)
    return {"id": f"{split}-{index:04}", "family": family, "scene": scene, "requests": requests, "edits": edits}


_ASSIGNMENT = re.compile(r"\b(m\d+): (?:move|shrink|remove) the (.+?)\.(?= |$)")
_VERBS = {"move": "moved", "resize": "shrank", "remove": "removed"}


def resolve_marks(request: dict, inspected: dict) -> list[tuple[dict, str, str]]:
    """Map each mark to a layer ID from what the model sees: the request and the inspect_scene result."""
    by_label = {layer["label"]: layer["id"] for layer in inspected["layers"]}
    assigned = {mark_id: by_label[label] for mark_id, label in _ASSIGNMENT.findall(request["instruction"])}
    resolved = []
    for mark in request["sketch"]:
        if mark.get("id") in assigned:
            resolved.append((mark, assigned[mark["id"]], "assigned"))
        else:
            anchor = mark["start"] if mark["type"] == "arrow" else mark["center"]
            resolved.append((mark, nearest_layer(inspected, *anchor)[0], "nearest"))
    return resolved


def mark_patch(mark: dict, layer_id: str) -> dict:
    if mark["type"] == "arrow":
        dx, dy = (end - start for start, end in zip(mark["start"], mark["end"], strict=True))
        return {"id": layer_id, "op": "move", "dx": dx, "dy": dy}
    if mark["type"] == "circle":
        return {"id": layer_id, "op": "resize", "percent": 75}
    return {"id": layer_id, "op": "remove"}


def _describe(patch: dict) -> str:
    if patch["op"] == "move":
        return f"move by ({patch['dx']}, {patch['dy']})"
    return "shrink to 75%" if patch["op"] == "resize" else "remove"


def planned_policy() -> Callable[[list[Message], list[dict]], Message]:
    """Inspect, apply every mark in one call with a short plan, then reply. Uses only model-visible messages."""

    def respond(messages: list[Message], _tools: list[dict]) -> Message:
        last_user = max(index for index, message in enumerate(messages) if message["role"] == "user")
        since = messages[last_user + 1 :]
        call_id = f"call_{len(messages)}"
        if not since:
            return tool_message("inspect_scene", {}, call_id)
        if len(since) == 2:
            request = json.loads(messages[last_user]["content"])
            inspected = json.loads(since[-1]["content"])
            order = {layer["id"]: index for index, layer in enumerate(inspected["layers"])}
            resolved = resolve_marks(request, inspected)
            plan = []
            for number, (mark, layer_id, reason) in enumerate(resolved, start=1):
                name = mark.get("id", f"mark {number}")
                plan.append(
                    f"{name} ({mark['type']}, {reason}) -> {layer_id}: {_describe(mark_patch(mark, layer_id))}."
                )
            patches = sorted(
                (mark_patch(mark, layer_id) for mark, layer_id, _ in resolved), key=lambda p: order[p["id"]]
            )
            name, arguments = ("apply_patch", patches[0]) if len(patches) == 1 else ("apply_patches", {"ops": patches})
            message = tool_message(name, arguments, call_id)
            message["content"] = " ".join(plan)
            return message
        labels = {}
        for message in messages[:last_user]:
            if message["role"] == "tool" and message.get("name") == "inspect_scene":
                labels.update({layer["id"]: layer["label"] for layer in json.loads(message["content"])["layers"]})
        labels.update({layer["id"]: layer["label"] for layer in json.loads(since[1]["content"])["layers"]})
        call = since[2]["tool_calls"][0]["function"]
        arguments = json.loads(call["arguments"])
        patches = arguments["ops"] if call["name"] == "apply_patches" else [arguments]
        done = "; ".join(f"{_VERBS[p['op']]} the {labels[p['id']]}" for p in patches)
        return {"role": "assistant", "content": f"Done: {done}. Everything else is unchanged."}

    return respond


def demonstrate(episode: dict, policy: Callable[[list[Message], list[dict]], Message] | None = None) -> dict:
    result = play_episode(episode, policy or scripted_policy(episode["edits"]))
    if not grade_episode(episode, result)["success"]:
        raise ValueError(f"Demonstration failed on {episode['id']}.")
    # Preserve optional keys and tool-specific schemas through Arrow's column inference.
    tools = BATCH_TOOLS if episode.get("tools") == "batch" else TOOLS
    return {
        "messages": json.dumps(result["messages"], ensure_ascii=False),
        "tools": json.dumps(tools, ensure_ascii=False),
    }


# The multi-mark corpus cycles through these request styles and through one to four marks.
MULTI_CONFIGS = (("exact", "named"), ("exact", "marks"), ("loose", "named"), ("loose", "marks"), ("loose", "mixed"))


def build_multi_mix(split: str, index: int, seed: int) -> dict:
    style, naming = MULTI_CONFIGS[index % len(MULTI_CONFIGS)]
    marks = MULTI_MARKS[(index // len(MULTI_CONFIGS)) % len(MULTI_MARKS)]
    return build_multi_episode(split, index, seed, marks, naming, style)
