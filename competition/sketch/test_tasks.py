"""Regression checks for the sketch task on a synthetic design (no Crello download needed)."""

import io
import json
import unittest

from PIL import Image

from .tasks import apply_ops, build_episode, expand, get_layer, grade, inspect_scene, planned_policy, play


def _png(color):
    buffer = io.BytesIO()
    Image.new("RGBA", (40, 40), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _design():
    boxes = [
        ("L1", "background", 0, 0, 768, 768, False),
        ("L2", "text", 60, 60, 220, 70, True),
        ("L3", "text", 470, 80, 220, 70, True),
        ("L4", "photo", 80, 300, 200, 200, True),
        ("L5", "photo", 480, 320, 200, 190, True),
        ("L6", "graphic", 330, 620, 110, 90, True),
    ]
    layers = [
        {
            "id": i,
            "kind": k,
            "label": k,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "opacity": 1.0,
            "editable": e,
            "image": _png((40 * n, 90, 160, 255)),
        }
        for n, (i, k, x, y, w, h, e) in enumerate(boxes)
    ]
    return {"id": "synthetic", "title": "test", "width": 768, "height": 768, "layers": layers}


class SketchTaskTest(unittest.TestCase):
    def test_planned_policy_passes_every_generated_episode(self):
        design = _design()
        made = 0
        for index in range(30):
            episode = build_episode(design, index, 42)
            if episode is None:
                continue
            made += 1
            played = play(episode, planned_policy(episode))
            self.assertTrue(grade(episode, played["scene"])["success"], episode["edits"])
            self.assertEqual(played["calls"], 2)
        self.assertGreater(made, 20)

    def test_tolerance_and_collateral(self):
        episode = build_episode(_design(), 3, 42, edits=1)
        expected = apply_ops(episode["scene"], episode["edits"])
        self.assertTrue(grade(episode, expected)["success"])
        moved = apply_ops(
            expected, [{"op": "move", "id": "L6" if episode["edits"][0]["id"] != "L6" else "L2", "dx": 1, "dy": 0}]
        )
        self.assertFalse(grade(episode, moved)["unrelated_unchanged"])
        self.assertFalse(grade(episode, episode["scene"])["success"])

    def test_invalid_batch_changes_nothing(self):
        design = _design()
        with self.assertRaisesRegex(ValueError, "Edit 2: .*No edit was applied"):
            apply_ops(design, [{"op": "remove", "id": "L2"}, {"op": "remove", "id": "L1"}])
        self.assertIsNotNone(get_layer(design, "L2"))
        self.assertNotIn("L1", json.dumps(inspect_scene(design)))


if __name__ == "__main__":
    unittest.main()


def test_generator_v2_plans_name_the_drawn_points_and_the_reference_still_passes():
    seen = set()
    for index in range(40):
        episode = build_episode(_design(), index, 42, version=2)
        if episode is None:
            continue
        played = play(episode, planned_policy(episode))
        assert grade(episode, played["scene"])["success"]
        plan = next(m["content"] for m in played["messages"] if m["role"] == "assistant" and m.get("tool_calls")
                    and m["tool_calls"][0]["function"]["name"] == "apply_patches")  # fmt: skip
        for op in episode["edits"]:
            seen.add(op["op"])
            if op["op"] in ("move", "resize", "swap"):
                assert " from (" in plan and ") to (" in plan
    assert {"move", "resize"} <= seen


def test_generator_v3_draws_the_varied_marks_and_the_reference_still_passes():
    shapes, counts = set(), set()
    for index in range(120):
        episode = build_episode(_design(), index, 42, version=3)
        if episode is None:
            continue
        played = play(episode, planned_policy(episode))
        assert grade(episode, played["scene"])["success"], episode["edits"]
        shapes |= {mark["shape"] for mark in episode["marks"]}
        counts.add(len(episode["edits"]))
    assert {
        "curved arrow",
        "circle and arrow",
        "corner marks",
        "circle and note",
        "line through",
        "scribble",
    } <= shapes
    assert max(counts) >= 3


def test_generator_v3_group_gestures_edit_every_circled_layer():
    groups = 0
    for index in range(200):
        episode = build_episode(_design(), index, 7, version=3)
        if episode is None:
            continue
        assert [e for step in episode["steps"] for e in expand(step, episode["scene"])] == episode["edits"]
        for step in episode["steps"]:
            if step["op"] == "group":
                groups += 1
                assert len(step["ids"]) >= 2
        played = play(episode, planned_policy(episode))
        assert grade(episode, played["scene"])["success"]
    assert groups > 0
