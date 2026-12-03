"""Generate original poster revision episodes and matched tool demonstrations."""

import json
from random import Random

from .episode import (
    EDIT_TARGETS,
    TOOLS,
    apply_patch,
    apply_patches,
    get_layer,
    grade_episode,
    layout_issues,
    play_episode,
    scripted_policy,
)
from .scene import EVAL_FAMILIES, TRAIN_FAMILIES, build_scene

EDIT_SEQUENCES = {
    "train": (("move", "resize"), ("resize", "remove"), ("remove", "move")),
    "eval": (("move", "remove"), ("remove", "resize"), ("resize", "move")),
}
LAYOUT_FAMILIES = {"train": TRAIN_FAMILIES, "eval": EVAL_FAMILIES}
MULTI_MARKS = (1, 2, 3, 4)
NAMINGS = ("named", "marks")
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


def build_multi_episode(split: str, index: int, seed: int, marks: int, naming: str) -> dict:
    """Turn one carries several marks; turn two adds one more edit that must not undo them.

    Scenes and reference edits depend on split, index, seed and mark count, not on naming, so the named and
    mark-only conditions compare the same edits."""
    if marks not in MULTI_MARKS or naming not in NAMINGS:
        raise ValueError("Unsupported multi-mark configuration.")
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
    # Marks are placed on the scene each request sees. Only the instruction text depends on naming.
    requests = [
        build_multi_request(scene, first, 0, naming, Random(f"{episode_seed}/marks/0")),
        build_multi_request(after_first, second, 1, naming, Random(f"{episode_seed}/marks/1")),
    ]
    return {
        "id": f"multi{marks}-{naming}-{split}-{index:04}",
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


def demonstrate(episode: dict) -> dict:
    result = play_episode(episode, scripted_policy(episode["edits"]))
    if not grade_episode(episode, result)["success"]:
        raise ValueError(f"Oracle failed on {episode['id']}.")
    # Preserve optional keys and tool-specific schemas through Arrow's column inference.
    return {
        "messages": json.dumps(result["messages"], ensure_ascii=False),
        "tools": json.dumps(TOOLS, ensure_ascii=False),
    }
