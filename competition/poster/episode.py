"""Execute and grade two-turn revisions of a layered poster."""

import json
from collections.abc import Callable
from copy import deepcopy
from itertools import combinations
from typing import Any

SYSTEM_PROMPT = (
    "You are revising a layered poster. The user's sketch is an instruction overlay. "
    "Arrow and region coordinates refer to the captioned canvas. Follow the current request, "
    "keep earlier edits and unrelated layers, and commit each revision with commit_edit. "
    "Never add the guide marks to the art. Make one tool call at a time."
)
EDIT_TARGETS = ("pet", "headline", "date", "badge", "paw")
CALLS_PER_REVISION = 8

TOOL_PARAMETERS = {
    "inspect_scene": ("Read all layer IDs, roles and geometry.", {}, []),
    "apply_patch": (
        "Apply one move, uniform centered resize, or removal. Offsets are in pixels.",
        {
            "id": {"type": "string"},
            "op": {"type": "string", "enum": ["move", "resize", "remove"]},
            "dx": {"type": "integer"},
            "dy": {"type": "integer"},
            "percent": {"type": "integer"},
        },
        ["id", "op"],
    ),
    "check_layout": ("Check for off-canvas layers or occluded content.", {}, []),
    "commit_edit": ("Save the current draft and finish this request.", {}, []),
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }
    for name, (description, properties, required) in TOOL_PARAMETERS.items()
]
PATCH_FIELDS = {
    "move": {"id", "op", "dx", "dy"},
    "resize": {"id", "op", "percent"},
    "remove": {"id", "op"},
}

type Scene = dict[str, Any]
type Message = dict[str, Any]
type Policy = Callable[[list[Message], list[dict]], Message]


def get_layer(scene: Scene, layer_id: str) -> dict | None:
    return next((layer for layer in scene["layers"] if layer["id"] == layer_id), None)


def layout_issues(scene: Scene) -> list[str]:
    layers = [layer for layer in scene["layers"] if layer["id"] != "background"]
    issues = [
        f"{layer['id']} is outside the canvas"
        for layer in layers
        if (
            layer["x"] < 0
            or layer["y"] < 0
            or layer["x"] + layer["width"] > scene["width"]
            or layer["y"] + layer["height"] > scene["height"]
        )
    ]
    for left, right in combinations(layers, 2):
        if (
            left["x"] < right["x"] + right["width"]
            and right["x"] < left["x"] + left["width"]
            and left["y"] < right["y"] + right["height"]
            and right["y"] < left["y"] + left["height"]
        ):
            issues.append(f"{left['id']} overlaps {right['id']}")
    return issues


def apply_patch(scene: Scene, patch: dict) -> Scene:
    """Return the edited scene, or raise ValueError without modifying the draft."""
    op, layer_id = patch.get("op"), patch.get("id")
    if not isinstance(op, str) or op not in PATCH_FIELDS or patch.keys() != PATCH_FIELDS[op]:
        raise ValueError("Use the fields for exactly one move, resize, or remove operation.")
    if not isinstance(layer_id, str) or layer_id not in EDIT_TARGETS or get_layer(scene, layer_id) is None:
        raise ValueError("Inspect the scene to choose an existing editable layer.")
    if any(type(patch[key]) is not int for key in PATCH_FIELDS[op] - {"id", "op"}):
        raise ValueError("Use integer offsets and integer scale percentages.")

    result = deepcopy(scene)
    layer = get_layer(result, layer_id)
    assert layer is not None
    if op == "remove":
        result["layers"].remove(layer)
    elif op == "move":
        layer["x"] += patch["dx"]
        layer["y"] += patch["dy"]
    else:
        percent = patch["percent"]
        if not 25 <= percent <= 200:
            raise ValueError("Use a resize percentage from 25 through 200.")
        for position, dimension in (("x", "width"), ("y", "height")):
            size = max(1, round(layer[dimension] * percent / 100))
            layer[position] += round((layer[dimension] - size) / 2)
            layer[dimension] = size
    return result


def inspect_scene(scene: Scene) -> dict:
    return {
        "width": scene["width"],
        "height": scene["height"],
        "layers": [
            {key: layer[key] for key in ("id", "kind", "label", "x", "y", "width", "height")}
            for layer in scene["layers"]
        ],
    }


def tool_message(name: str, arguments: dict, call_id: str) -> Message:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
            }
        ],
    }


def play_episode(episode: dict, policy: Policy) -> dict:
    """Run the policy against the same tool contract used for demonstrations and evaluation."""
    initial = deepcopy(episode["scene"])
    committed = initial
    transcript: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}]
    snapshots: list[Scene | None] = []
    calls = 0
    errors = 0
    for request in episode["requests"]:
        transcript.append({"role": "user", "content": json.dumps(request, ensure_ascii=False)})
        draft = committed
        revision = None
        for _ in range(CALLS_PER_REVISION):
            message = policy(transcript, TOOLS)
            transcript.append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                break
            for index, call in enumerate(tool_calls):
                calls += 1
                name = call["function"]["name"]
                raw = call["function"].get("arguments", {})
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else raw
                    if index or len(tool_calls) > 1:
                        raise ValueError("Send one tool call per assistant message.")
                    if not isinstance(arguments, dict):
                        raise ValueError("Use a JSON object for the tool arguments.")
                    if name == "apply_patch":
                        draft = apply_patch(draft, arguments)
                        observation = {"ok": True}
                    elif arguments:
                        raise ValueError("This tool takes no arguments.")
                    elif name == "inspect_scene":
                        observation = inspect_scene(draft)
                    elif name in {"check_layout", "commit_edit"}:
                        issues = layout_issues(draft)
                        observation = {"issues": issues}
                        if name == "commit_edit":
                            if issues:
                                raise ValueError("Fix the layout before committing: " + "; ".join(issues))
                            revision = committed = draft
                            observation = {"committed": True}
                    else:
                        raise ValueError("Choose one of the declared tools.")
                except ValueError as error:
                    observation = {"error": str(error)}
                    errors += 1
                transcript.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": name,
                        "content": json.dumps(observation, ensure_ascii=False),
                    }
                )
            if revision is not None:
                break
        snapshots.append(revision)
    return {"messages": transcript, "snapshots": snapshots, "calls": calls, "errors": errors, "scene": committed}


def grade_episode(episode: dict, played: dict) -> dict:
    """Score edits and collateral changes separately against each committed revision."""
    expected = episode["scene"]
    target_results = []
    collateral_results = []
    for patch, snapshot in zip(episode["edits"], played["snapshots"], strict=True):
        expected_before = expected
        expected = apply_patch(expected, patch)
        target_id = patch["id"]
        target_results.append(
            snapshot is not None and get_layer(snapshot, target_id) == get_layer(expected, target_id)
        )
        collateral_results.append(
            snapshot is not None
            and [layer for layer in snapshot["layers"] if layer["id"] != target_id]
            == [layer for layer in expected_before["layers"] if layer["id"] != target_id]
        )
    return {
        "success": all(target_results) and all(collateral_results),
        "requested_edits": target_results,
        "preserved_layers": collateral_results,
        "calls": played["calls"],
        "errors": played["errors"],
    }


def scripted_policy(patches: list[dict]) -> Policy:
    """Demonstrate inspect, patch, check and commit for each user request."""
    turns = iter(
        (name, args)
        for patch in patches
        for name, args in (("inspect_scene", {}), ("apply_patch", patch), ("check_layout", {}), ("commit_edit", {}))
    )

    def respond(messages: list[Message], _tools: list[dict]) -> Message:
        name, arguments = next(turns)
        return tool_message(name, arguments, f"call_{len(messages)}")

    return respond
