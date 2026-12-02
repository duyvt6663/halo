"""Regression checks for the poster environment and strict evaluation."""

import json
import unittest
import xml.etree.ElementTree as ET
from copy import deepcopy

from .corpus import EDIT_SEQUENCES, LAYOUT_FAMILIES, build_episode, demonstrate
from .episode import apply_patch, get_layer, grade_episode, play_episode, scripted_policy, tool_message
from .scene import render_svg


class PosterEpisodeTest(unittest.TestCase):
    def setUp(self):
        self.episode = build_episode("train", 0, 42)

    def test_scripted_episode_passes_and_produces_matched_tool_messages(self):
        played = play_episode(self.episode, scripted_policy(self.episode["edits"]))
        self.assertEqual(grade_episode(self.episode, played)["requested_edits"], [True, True])
        self.assertTrue(grade_episode(self.episode, played)["success"])
        demo = demonstrate(self.episode)
        messages = json.loads(demo["messages"])
        self.assertEqual(sum(message["role"] == "user" for message in messages), 2)
        for assistant, tool in zip(messages, messages[1:], strict=False):
            if assistant["role"] == "assistant":
                self.assertEqual(tool["role"], "tool")
                self.assertEqual(tool["tool_call_id"], assistant["tool_calls"][0]["id"])

    def test_grader_rejects_loss_of_first_edit_and_collateral_changes(self):
        played = play_episode(self.episode, scripted_policy(self.episode["edits"]))
        first_target = self.episode["edits"][0]["id"]
        initial_layer = get_layer(self.episode["scene"], first_target)
        assert initial_layer is not None
        second_scene = played["snapshots"][1]
        old_layer = get_layer(second_scene, first_target)
        assert old_layer is not None
        old_layer.update(initial_layer)
        grade = grade_episode(self.episode, played)
        self.assertEqual(grade["requested_edits"], [True, True])
        self.assertEqual(grade["preserved_layers"], [True, False])
        self.assertFalse(grade["success"])

    def test_noop_is_not_a_success(self):
        def commit_only(messages, _tools):
            return tool_message("commit_edit", {}, f"call_{len(messages)}")

        grade = grade_episode(self.episode, play_episode(self.episode, commit_only))
        self.assertEqual(grade["requested_edits"], [False, False])
        self.assertFalse(grade["success"])

    def test_resizing_is_centered_and_preserves_original(self):
        scene = {
            "width": 512,
            "height": 512,
            "layers": [{"id": "badge", "x": 160, "y": 128, "width": 80, "height": 40}],
        }
        original = deepcopy(scene)
        resized = apply_patch(scene, {"op": "resize", "id": "badge", "percent": 75})
        self.assertEqual(scene, original)
        self.assertEqual(get_layer(resized, "badge"), {"id": "badge", "x": 170, "y": 133, "width": 60, "height": 30})
        with self.assertRaisesRegex(ValueError, "integer scale"):
            apply_patch(scene, {"op": "resize", "id": "badge", "percent": True})

    def test_layout_rejects_an_off_canvas_commit(self):
        def leave_canvas(messages, _tools):
            name, args = "commit_edit", {}
            if messages[-1]["role"] == "user":
                name, args = "apply_patch", {"op": "move", "id": "pet", "dx": 1000, "dy": 0}
            return tool_message(name, args, f"call_{len(messages)}")

        played = play_episode(self.episode, leave_canvas)
        self.assertEqual(played["snapshots"], [None, None])
        self.assertEqual(played["scene"], self.episode["scene"])
        self.assertGreater(played["errors"], 0)

    def test_layout_families_and_edit_orders_are_held_out(self):
        self.assertTrue(set(LAYOUT_FAMILIES["train"]).isdisjoint(LAYOUT_FAMILIES["eval"]))
        self.assertTrue(set(EDIT_SEQUENCES["train"]).isdisjoint(EDIT_SEQUENCES["eval"]))
        for index in range(36):
            episode = build_episode("eval", index, 42)
            self.assertEqual(episode, build_episode("eval", index, 42))
            self.assertTrue(
                grade_episode(episode, play_episode(episode, scripted_policy(episode["edits"])))["success"]
            )

    def test_renderer_removes_only_the_named_layer(self):
        scene = self.episode["scene"]
        removed = apply_patch(scene, {"op": "remove", "id": "paw"})
        before = {item.get("id") for item in ET.fromstring(render_svg(scene)).iter()}
        after = {item.get("id") for item in ET.fromstring(render_svg(removed)).iter()}
        self.assertIn("paw", before)
        self.assertEqual(after, before - {"paw"})


if __name__ == "__main__":
    unittest.main()
