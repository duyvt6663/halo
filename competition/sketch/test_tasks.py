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


def _rich_design():
    design = _design()
    texts = {"L2": "Summer sale starts today", "L3": "Fresh and local food"}
    for layer in design["layers"]:
        if layer["kind"] == "text":
            layer.update({"text": texts[layer["id"]], "color": "#112233", "bold": False, "italic": False,
                          "align": "left", "caps": False, "lines": 2})  # fmt: skip
            layer["label"] = f'text "{texts[layer["id"]]}"'
        if layer["kind"] == "graphic":
            layer["colors"] = ["#20a0e0"]
    return {**design, "rich": True}


def _api2(edits):
    return {"id": "t", "scene": _rich_design(), "edits": edits, "api": 2}


def test_api2_grades_text_colour_style_and_added_text():
    from .markup import apply_ops as apply2  # noqa: PLC0415

    episode = _api2([
        {"op": "text", "id": "L2", "text": "Summer sale starts now"},
        {"op": "color", "id": "L6", "color": "#ff0000"},
        {"op": "style", "id": "L3", "bold": True, "align": "center"},
        {"op": "add_text", "text": "50% OFF", "x": 400, "y": 560},
    ])  # fmt: skip
    scene = episode["scene"]
    exact = apply2(scene, episode["edits"])
    assert grade(episode, exact)["success"]
    close = apply2(scene, [
        {"op": "text", "id": "L2", "text": "summer  SALE starts now"},
        {"op": "color", "id": "L6", "color": "#f01010"},
        {"op": "style", "id": "L3", "align": "center", "bold": True},
        {"op": "add_text", "text": "50% off", "x": 420, "y": 575},
    ])  # fmt: skip
    assert grade(episode, close)["success"]
    for wrong in (
        {"op": "text", "id": "L2", "text": "Summer sale starts"},
        {"op": "color", "id": "L6", "color": "#0000ff"},
        {"op": "style", "id": "L3", "bold": True},
        {"op": "add_text", "text": "50% OFF", "x": 400, "y": 700},
    ):
        edits = [wrong if e["op"] == wrong["op"] else e for e in episode["edits"]]
        assert not grade(episode, apply2(scene, edits))["success"], wrong
    extra = apply2(exact, [{"op": "add_text", "text": "hello", "x": 100, "y": 700}])
    assert not grade(episode, extra)["unrelated_unchanged"]


def test_api2_keeps_api1_edits_and_rejects_malformed_ones():
    import pytest  # noqa: PLC0415

    from .markup import apply_ops as apply2  # noqa: PLC0415

    scene = _rich_design()
    ops = [{"op": "move", "id": "L4", "dx": 30, "dy": -10}, {"op": "resize", "id": "L5", "percent": 80}]
    assert apply2(scene, ops) == apply_ops(scene, ops)
    for bad in (
        {"op": "style", "id": "L2"},
        {"op": "color", "id": "L2", "color": "red"},
        {"op": "text", "id": "L4", "text": "x"},
        {"op": "color", "id": "L4", "color": "#000000"},
        {"op": "add_text", "text": "hi", "x": 5000, "y": 10},
        {"op": "style", "id": "L2", "case": "title"},
    ):
        with pytest.raises(ValueError, match="No edit was applied"):
            apply2(scene, [bad])


def test_generator_v4_reference_passes_and_plays_under_api2():
    from . import markup  # noqa: PLC0415

    kinds = set()
    for index in range(150):
        episode = build_episode(_rich_design(), index, 3, version=4)
        if episode is None:
            continue
        assert episode["api"] == 2
        played = play(episode, planned_policy(episode))
        assert played["messages"][0]["content"] == markup.SYSTEM_PROMPT
        assert grade(episode, played["scene"])["success"], episode["edits"]
        kinds |= {step.get("kind", step["op"]) for step in episode["steps"]}
    assert {"color", "add_text", "bold", "case"} <= kinds


def test_generator_v5_draws_v4_marks_with_more_swaps_and_its_references_pass(tmp_path, monkeypatch):
    _word_cache(tmp_path, monkeypatch)
    swaps = {4: 0, 5: 0}
    for version in (4, 5):
        for index in range(200):
            episode = build_episode(_rich_design(), index, 3, version=version)
            if episode is None:
                continue
            assert episode["api"] == 2
            if version == 5:
                assert grade(episode, play(episode, planned_policy(episode))["scene"])["success"], episode["edits"]
            swaps[version] += sum(op["op"] == "swap" for op in episode["edits"])
    assert swaps[5] > swaps[4]


def _word_cache(tmp_path, monkeypatch):
    """A word cache for the rich fixture's two texts, with OCR switched off, isolated from other tests."""
    import hashlib  # noqa: PLC0415

    from . import markup  # noqa: PLC0415

    design = _rich_design()
    cache = {}
    for layer in design["layers"]:
        if layer["kind"] != "text":
            continue
        cursor, words = 4.0, []
        for word in layer["text"].split():
            width = 9.0 * len(word)
            words.append([word, cursor, 20.0, cursor + width, 48.0, 101])
            cursor += width + 6
        cache[hashlib.sha1(layer["image"] + f"{layer['width']}x{layer['height']}".encode()).hexdigest()] = words
    (tmp_path / "wordboxes.json").write_text(json.dumps(cache))
    monkeypatch.setattr(markup, "_WORDS_CACHE", None)
    monkeypatch.setattr(markup, "_SAVE_PATH", None)
    markup.use_word_cache(tmp_path / "wordboxes.json", tmp_path / "saved.json")

    def no_ocr(_layer):
        raise OSError("no Tesseract in this test")

    monkeypatch.setattr(markup, "_ocr", no_ocr)
    return design, cache


def test_word_edits_mark_the_words_they_change(tmp_path, monkeypatch):
    design, cache = _word_cache(tmp_path, monkeypatch)
    seen = set()
    for index in range(400):
        episode = build_episode(_rich_design(), index, 11, version=4)
        if episode is None:
            continue
        for step in episode["steps"]:
            if step["op"] != "markup" or not step["kind"].startswith("text_"):
                continue
            seen.add(step["kind"])
            layer = get_layer(design, step["id"])
            tokens = layer["text"].split()
            boxes = [(layer["x"] + w[1], layer["y"] + w[2], layer["x"] + w[3], layer["y"] + w[4])
                     for w in next(v for k, v in cache.items() if [x[0] for x in v] == tokens)]  # fmt: skip
            got = " ".join(step["edits"][0]["text"].split())
            if step["kind"] == "text_insert":
                k = tokens.index(step["after"])
                want = tokens[: k + 1] + step["new"].split() + tokens[k + 1 :]
                right = boxes[k + 1][0] if k + 1 < len(boxes) else boxes[k][2] + 100
                assert boxes[k][2] <= step["at"][0] <= right
            else:
                old = step["old"].split()
                i = next(i for i in range(len(tokens)) if tokens[i : i + len(old)] == old)
                span = boxes[i : i + len(old)]
                assert step["box"] == (span[0][0], min(b[1] for b in span), span[-1][2], max(b[3] for b in span))
                middle = [] if step["kind"] == "text_delete" else step["new"].split()
                want = tokens[:i] + middle + tokens[i + len(old) :]
            assert got == " ".join(want), (step, got)
    assert seen == {"text_delete", "text_replace", "text_insert"}


def test_word_cache_miss_fails_loudly_and_empty_reads_are_kept(tmp_path, monkeypatch):
    import pytest  # noqa: PLC0415

    from . import markup  # noqa: PLC0415

    monkeypatch.setattr(markup, "_WORDS_CACHE", None)
    markup.use_word_cache(tmp_path / "none.json", tmp_path / "saved.json")
    layer = next(lay for lay in _rich_design()["layers"] if lay["kind"] == "text")

    def broken(_layer):
        raise RuntimeError("tesseract timed out")

    monkeypatch.setattr(markup, "_ocr", broken)
    with pytest.raises(RuntimeError, match="wordboxes.json"):
        markup.word_boxes(layer)
    calls = []
    monkeypatch.setattr(markup, "_ocr", lambda _layer: calls.append(1) or [])
    assert markup.word_boxes(layer) is None and markup.word_boxes(layer) is None
    assert calls == [1]


def test_added_text_ids_are_never_reused():
    from .markup import apply_ops as apply2  # noqa: PLC0415

    scene = _rich_design()
    for op in (
        {"op": "add_text", "text": "a", "x": 100, "y": 600},
        {"op": "add_text", "text": "b", "x": 300, "y": 600},
    ):
        scene = apply2(scene, [op])
    scene = apply2(scene, [{"op": "remove", "id": "T1"}])
    scene = apply2(scene, [{"op": "add_text", "text": "c", "x": 500, "y": 600}])
    ids = [layer["id"] for layer in scene["layers"] if layer["id"].startswith("T")]
    assert ids == ["T2", "T3"]
    moved = apply2(scene, [{"op": "move", "id": "T2", "dx": 10, "dy": 0}])
    assert get_layer(moved, "T3") == get_layer(scene, "T3")


def test_malformed_op_is_refused_not_crashed():
    import pytest  # noqa: PLC0415

    from .markup import apply_ops as apply2  # noqa: PLC0415

    scene = _rich_design()
    good = {"op": "move", "id": "L4", "dx": 10, "dy": 0}
    for apply in (apply_ops, apply2):
        for bad in ({"op": []}, {"op": {}}, {"op": None}):
            with pytest.raises(ValueError, match="Edit 2"):
                apply(scene, [good, bad])


def test_v4_drops_requests_with_a_mark_that_left_no_ink(monkeypatch):
    from . import markup  # noqa: PLC0415

    monkeypatch.setattr(markup, "draw", lambda *_args: {"shape": "nothing"})
    for index in range(150):
        episode = build_episode(_rich_design(), index, 3, version=4)
        assert episode is None or not any(step["op"] == "markup" for step in episode["steps"])


def test_v4_group_circle_holds_the_group_and_nothing_else():
    from .tasks import _ring_holds  # noqa: PLC0415

    scene = _rich_design()
    a, b, c = (get_layer(scene, i) for i in ("L2", "L3", "L6"))
    between = {**c, "x": 300, "y": 80, "width": 120, "height": 50}
    assert not _ring_holds({**scene, "layers": [a, b, between]}, [a, b])
    assert _ring_holds({**scene, "layers": [a, b, {**c, "y": 700}]}, [a, b])


def test_build_data_refuses_v4_under_api1_and_publishes_atomically(tmp_path, monkeypatch):
    import sys  # noqa: PLC0415

    import pytest  # noqa: PLC0415

    from . import build_data  # noqa: PLC0415

    sentinel = tmp_path / "eval-v4.jsonl"
    sentinel.write_text("kept\n")
    monkeypatch.setattr(
        sys, "argv", ["build_data", "--out", str(tmp_path), "--eval-only", "--eval-version", "4", "--eval-api", "1"]
    )
    with pytest.raises(SystemExit):
        build_data.main()
    assert sentinel.read_text() == "kept\n"

    def failing():
        yield "first\n"
        raise RuntimeError("build failed")

    with pytest.raises(RuntimeError):
        build_data._publish(sentinel, failing())
    assert sentinel.read_text() == "kept\n" and list(tmp_path.glob(".*.tmp")) == []


def test_mix_keeps_an_unterminated_last_replay_row():
    from . import build_data  # noqa: PLC0415

    row = json.dumps({"id": "r", "messages": json.dumps([]), "tools": "[]"}) + "\n"
    mix = build_data._mix([row], '{"id": "a"}\n{"id": "b"}', 0)
    assert len(mix) == 3 and all(json.loads(line) for line in mix)
