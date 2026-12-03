"""Regression checks for the poster environment and strict evaluation."""

import json
import unittest
import xml.etree.ElementTree as ET
from copy import deepcopy

from .corpus import (
    EDIT_SEQUENCES,
    LAYOUT_FAMILIES,
    LOOSE_MARGIN,
    MULTI_CONFIGS,
    MULTI_MARKS,
    build_episode,
    build_multi_episode,
    build_multi_mix,
    demonstrate,
    nearest_layer,
    planned_policy,
)
from .episode import (
    apply_patch,
    apply_patches,
    get_layer,
    grade_episode,
    play_episode,
    scripted_policy,
    tool_message,
)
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


class LooseMarkEpisodeTest(unittest.TestCase):
    def test_every_mark_resolves_to_its_target_by_assignment_or_nearest_layer(self):
        for split in LAYOUT_FAMILIES:
            for naming in ("marks", "mixed", "named"):
                for marks in MULTI_MARKS:
                    for index in range(10):
                        episode = build_multi_episode(split, index, 42, marks, naming, "loose")
                        scene = episode["scene"]
                        for request, patches in zip(episode["requests"], episode["edits"], strict=True):
                            for mark in request["sketch"]:
                                anchor = mark.get("start", mark.get("center"))
                                assigned = f"{mark['id']}: " in request["instruction"]
                                target, gap = nearest_layer(scene, *anchor)
                                if not assigned:
                                    self.assertGreaterEqual(gap, LOOSE_MARGIN, episode["id"])
                                    self.assertIn(target, {patch["id"] for patch in patches}, episode["id"])
                            if naming == "mixed" and len(patches) > 1:
                                self.assertIn(": ", request["instruction"])
                                self.assertIn("Apply the other marks.", request["instruction"])
                            scene = apply_patches(scene, patches)
                        played = play_episode(episode, scripted_policy(episode["edits"]))
                        self.assertTrue(grade_episode(episode, played)["success"], episode["id"])

    def test_mixed_naming_needs_loose_marks(self):
        with self.assertRaisesRegex(ValueError, "loose"):
            build_multi_episode("eval", 0, 42, 2, "mixed")


class PlannedPolicyTest(unittest.TestCase):
    def test_visible_information_solves_every_style_and_mark_count(self):
        for split in LAYOUT_FAMILIES:
            for style, naming in MULTI_CONFIGS:
                for marks in MULTI_MARKS:
                    for index in range(8):
                        episode = build_multi_episode(split, index, 42, marks, naming, style)
                        grade = grade_episode(episode, play_episode(episode, planned_policy()))
                        self.assertTrue(grade["success"], episode["id"])
                        self.assertEqual(grade["calls"], 4)

    def test_demonstration_batches_edits_and_ends_with_a_reply(self):
        episode = build_multi_mix("train", 17, 42)
        messages = json.loads(demonstrate(episode, planned_policy())["messages"])
        calls = [m["tool_calls"][0]["function"]["name"] for m in messages if m.get("tool_calls")]
        self.assertEqual(calls, ["inspect_scene", "apply_patches", "inspect_scene", "apply_patch"])
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertTrue(messages[-1]["content"].startswith("Done: "))


class MultiMarkEpisodeTest(unittest.TestCase):
    def test_reference_solves_every_mark_count_and_split(self):
        for split in LAYOUT_FAMILIES:
            for marks in MULTI_MARKS:
                for index in range(12):
                    episode = build_multi_episode(split, index, 42, marks, "marks")
                    self.assertEqual(len(episode["edits"][0]), marks)
                    self.assertEqual(len(episode["requests"][0]["sketch"]), marks)
                    played = play_episode(episode, scripted_policy(episode["edits"]))
                    self.assertTrue(grade_episode(episode, played)["success"], episode["id"])

    def test_namings_share_scene_edits_and_marks(self):
        named = build_multi_episode("eval", 3, 42, 3, "named")
        marks = build_multi_episode("eval", 3, 42, 3, "marks")
        self.assertEqual(named["scene"], marks["scene"])
        self.assertEqual(named["edits"], marks["edits"])
        for left, right in zip(named["requests"], marks["requests"], strict=True):
            self.assertEqual(left["sketch"], right["sketch"])
        self.assertNotIn("Paw print", marks["requests"][0]["instruction"])

    def test_batch_is_atomic(self):
        scene = build_multi_episode("eval", 0, 42, 2, "marks")["scene"]
        good = {"op": "remove", "id": "paw"}
        with self.assertRaisesRegex(ValueError, "Operation 2: .*No operation was applied"):
            apply_patches(scene, [good, {"op": "remove", "id": "paw"}])
        self.assertIsNotNone(get_layer(scene, "paw"))
        with self.assertRaisesRegex(ValueError, "list of 1 to 8"):
            apply_patches(scene, [])

    def test_bare_operation_list_gets_an_actionable_error(self):
        episode = build_multi_episode("eval", 0, 42, 1, "named")

        def bare_list(messages, _tools):
            message = tool_message("apply_patches", {}, f"call_{len(messages)}")
            message["tool_calls"][0]["function"]["arguments"] = json.dumps(episode["edits"][0])
            return message

        played = play_episode(episode, bare_list)
        self.assertEqual(
            json.loads(played["messages"][3]["content"])["error"], 'Wrap the operations in an object: {"ops": [...]}.'
        )

    def test_a_final_reply_commits_a_valid_draft_in_the_multi_task(self):
        episode = build_multi_episode("eval", 2, 42, 2, "marks")
        turns = iter(
            [("apply_patches", {"ops": episode["edits"][0]}), None, ("apply_patch", episode["edits"][1][0]), None]
        )

        def reply_to_finish(messages, _tools):
            step = next(turns)
            if step is None:
                return {"role": "assistant", "content": "Done."}
            return tool_message(*step, f"call_{len(messages)}")

        grade = grade_episode(episode, play_episode(episode, reply_to_finish))
        self.assertTrue(grade["success"])
        self.assertEqual(grade["calls"], 2)

    def test_single_patches_also_pass_and_a_missed_mark_fails(self):
        episode = build_multi_episode("eval", 1, 42, 3, "marks")
        one_at_a_time = [patch for turn in episode["edits"] for patch in turn]
        calls = iter(
            [("inspect_scene", {})]
            + [("apply_patch", patch) for patch in one_at_a_time[:3]]
            + [("commit_edit", {}), ("apply_patch", one_at_a_time[3]), ("commit_edit", {})]
        )

        def single(messages, _tools):
            name, args = next(calls)
            return tool_message(name, args, f"call_{len(messages)}")

        grade = grade_episode(episode, play_episode(episode, single))
        self.assertTrue(grade["success"])
        self.assertEqual(grade["tool_counts"], {"inspect_scene": 1, "apply_patch": 4, "commit_edit": 2})

        missed = [episode["edits"][0][:2], episode["edits"][1]]
        grade = grade_episode(episode, play_episode(episode, scripted_policy(missed)))
        self.assertEqual(grade["requested_edits"], [True, True, False, True])
        self.assertFalse(grade["success"])


if __name__ == "__main__":
    unittest.main()
