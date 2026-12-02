"""Generate original poster revision episodes and matched tool demonstrations."""

import json
from random import Random

from .episode import (
    EDIT_TARGETS,
    TOOLS,
    apply_patch,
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
