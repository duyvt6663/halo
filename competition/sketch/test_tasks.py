"""Regression checks for the sketch task on a synthetic design (no Crello download needed)."""

import io
import json
import math
import unittest

import pytest
from PIL import Image

from .scene import CLEAN, NoRoom, _box, _note_spot
from .strokes import swap_ends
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


# ---------------------------------------------------------------- generator v6 (grammar.py)

# Training rows of generators 1 to 5 on the synthetic designs (seed 5, requests 0 to 39), images left out, as they were
# before generator v6 existed: v6 must not change a byte of them.
V1_TO_V5_ROWS = {
    1: "2d606e8b3d92b562",
    2: "be0f47363d1c39db",
    3: "d8e9b545ea59ff5c",
    4: "63b47a7f32026e0e",
    5: "efd99855d029d0e5",
}


def _rows_digest(version: int) -> str:
    import hashlib  # noqa: PLC0415

    from .tasks import training_row  # noqa: PLC0415

    digest = hashlib.sha256()
    for index in range(40):
        episode = build_episode(_rich_design() if version >= 4 else _design(), index, 5, version=version)
        if episode is None:
            digest.update(b"-")
            continue
        messages = json.loads(training_row(episode)["messages"])
        messages[1]["content"] = [part for part in messages[1]["content"] if part["type"] != "image"]
        digest.update(json.dumps(messages).encode())
    return digest.hexdigest()[:16]


def test_generators_1_to_5_are_unchanged(tmp_path, monkeypatch):
    _word_cache(tmp_path, monkeypatch)
    assert {version: _rows_digest(version) for version in V1_TO_V5_ROWS} == V1_TO_V5_ROWS


def _one_step_episode(scene, step, seed=0):
    """A request holding one v6 gesture, drawn (every mark must leave ink) and ready to play."""
    from random import Random  # noqa: PLC0415

    from .tasks import _draw_v3  # noqa: PLC0415

    image, notes, marks = _draw_v3(scene, [step], Random(seed), check_ink=True)
    return {"id": "t", "design": "synthetic", "title": "t", "scene": scene, "image": image, "api": 2,
            "instruction": "Apply my sketch.", "edits": step["edits"], "steps": [step], "gestures": notes,
            "marks": marks}  # fmt: skip


def _plays(episode) -> str:
    """Play the reference trajectory; assert it passes and return its plan."""
    played = play(episode, planned_policy(episode))
    assert grade(episode, played["scene"])["success"], episode["edits"]
    return next(m.get("content") for m in played["messages"] if m["role"] == "assistant" and m.get("tool_calls")
                and m["tool_calls"][0]["function"]["name"] == "apply_patches")  # fmt: skip


def _forms(action, layer_id, force, scene=None, tries=60, exact=False):
    """Steps of one action and forced form on the rich fixture, over many seeds."""
    from random import Random  # noqa: PLC0415

    from . import grammar  # noqa: PLC0415

    scene = scene or _rich_design()
    layer = get_layer(scene, layer_id)
    pool = [lay for lay in scene["layers"] if lay["editable"]]
    steps = [grammar.sample(scene, layer, action, pool, Random(seed), [], exact, dict(force)) for seed in range(tries)]
    return [step for step in steps if step is not None]


def _written_size(text: str) -> int:
    if text.endswith("%"):
        return 100 + int(text[:-1]) if text[0] in "+-" else int(text[:-1])
    return round(float(text.strip("x")) * 100)


def test_v6_remove_signs_at_either_end_of_the_arrow_or_beside_remove_the_layer():
    seen = set()
    for link in ("to", "from", None):
        for sign in ("X", "delete", "del", "remove", "cross"):
            steps = _forms("remove", "L6", {"link": link, "sign": sign}, tries=12)
            assert steps, (link, sign)
            for step in steps[:3]:
                assert step["edits"] == [{"op": "remove", "id": "L6"}]
                assert bool(step.get("tail")) == bool(link)
                plan = _plays(_one_step_episode(_rich_design(), step))
                assert "picks the layer" in plan and "remove the graphic (L6)" in plan
                seen.add((link, step["sign"]["kind"]))
    assert len(seen) == 6


def test_v6_arrow_ends_touch_the_layer_and_the_sign():
    for link in ("to", "from"):
        for step in _forms("remove", "L4", {"link": link, "ref": "arrow" if link == "to" else "box"}, tries=20):
            spot = step["spot"]
            at_sign = step["tail"] if link == "to" else step["head"]
            at_layer = step["head"] if link == "to" else step["tail"]
            sign_center = ((spot[0] + spot[2]) / 2, (spot[1] + spot[3]) / 2)
            assert math.dist(at_sign, sign_center) < math.dist(at_layer, sign_center)
            assert math.dist(step["tail"], step["head"]) >= 0.06 * 768  # grammar.MIN_ARROW of the long side
            x0, y0, x1, y1 = step["referent"]["bbox"]
            assert (
                x0 - 12 <= at_layer[0] <= x1 + 12 and y0 - 12 <= at_layer[1] <= y1 + 12
            )  # on or just off the outline


def test_v6_written_sizes_match_the_reference_percent():
    texts = set()
    for layer_id in ("L4", "L6", "L2"):
        for step in _forms("resize", layer_id, {"rays": False, "link": None}, tries=80):
            sign, percent = step["sign"], step["edits"][0]["percent"]
            texts.add(sign["text"][-1] + ("arrow" if sign.get("arrow") else ""))
            if sign.get("noteless"):
                assert percent == {"shrink": 75, "grow": 130}[sign["noteless"]]
                continue
            assert _written_size(sign["text"]) == percent, sign
            if sign.get("arrow"):
                assert (sign["arrow"] == "down") == (percent < 100)
    assert {"%", "%arrow", "x"} <= texts


def test_v6_short_arrows_shrink_inward_and_grow_outward():
    for way in ("shrink", "grow"):
        for noted in (True, False):
            steps = _forms("resize", "L4", {"rays": True, "way": way, "noted": noted}, tries=20)
            assert steps
            for step in steps:
                percent = step["edits"][0]["percent"]
                assert (percent < 100) == (way == "shrink")
                assert len(step["rays"]) >= 3
                cx, cy = 180, 400  # L4's center
                for tail, head in step["rays"]:
                    assert math.dist(tail, head) >= 0.03 * 768  # grammar.MIN_RAY
                    inward = math.dist(head, (cx, cy)) < math.dist(tail, (cx, cy))
                    assert inward == (way == "shrink")
                if noted:
                    assert _written_size(step["sign"]["text"]) == percent
                else:
                    assert step["sign"] is None and percent == {"shrink": 75, "grow": 130}[way]
            _plays(_one_step_episode(_rich_design(), steps[0]))


def test_v6_colour_signs_give_the_colour_they_show():
    from .markup import CSS_COLORS  # noqa: PLC0415

    for layer_id in ("L2", "L6"):
        for how in ("hex", "name", "dot", "scribble", "this"):
            steps = _forms("color", layer_id, {"sign": how}, tries=10)
            assert steps, (layer_id, how)
            for step in steps:
                edit, sign = step["edits"][0], step["sign"]
                assert edit["op"] == "color" and edit["id"] == layer_id
                shown = {"hex": sign.get("text", "").lower(), "name": CSS_COLORS.get(sign.get("text")),
                         "dot": sign.get("color"), "scribble": sign.get("color"), "this": sign.get("pen")}[how]  # fmt: skip
                assert shown == edit["color"], (how, sign, edit)
            _plays(_one_step_episode(_rich_design(), steps[0]))


def test_v6_style_signs_give_their_style():
    caps = _rich_design()
    get_layer(caps, "L3")["caps"] = True
    cases = [
        ("bold", "bold", {"bold": True}), ("bold", "B", {"bold": True}),
        ("bold", "thick underline", {"bold": True}), ("italic", "italic", {"italic": True}),
        ("italic", "ital", {"italic": True}), ("italic", "slant", {"italic": True}),
        ("upper", "CAPS", {"case": "upper"}), ("upper", "ABC", {"case": "upper"}),
        ("lower", "lower", {"case": "none"}), ("align", "icon", None), ("align", "note", None),
    ]  # fmt: skip
    for style, sign, fields in cases:
        steps = _forms(
            "style", "L3", {"style": style, "sign": sign}, scene=caps if style == "lower" else None, tries=10
        )
        assert steps, (style, sign)
        edit = steps[0]["edits"][0]
        assert edit["op"] == "style" and edit["id"] == "L3"
        if fields:
            assert {k: v for k, v in edit.items() if k not in ("op", "id")} == fields
        else:
            assert edit["align"] in ("center", "right")
            if sign == "icon":
                assert steps[0]["sign"]["align"] == edit["align"]
        _plays(_one_step_episode(caps if style == "lower" else _rich_design(), steps[0]))


def test_v6_moves_bare_here_and_target_box():
    scene = _rich_design()
    others = [lay for lay in scene["layers"] if lay["editable"] and lay["id"] != "L6"]
    for form in ("bare", "here", "target box"):
        steps = _forms("move", "L6", {"move": form}, tries=10)
        assert steps, form
        for step in steps:
            edit = step["edits"][0]
            moved = get_layer(apply_ops(scene, step["edits"]), "L6")
            if form == "target box":
                t = step["target"]
                center = (moved["x"] + moved["width"] / 2, moved["y"] + moved["height"] / 2)
                assert math.dist(center, ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2)) <= 1
            else:
                assert round(step["head"][0] - step["tail"][0]) == edit["dx"]
                assert round(step["head"][1] - step["tail"][1]) == edit["dy"]
                assert not any(lay["x"] <= step["head"][0] <= lay["x"] + lay["width"]
                               and lay["y"] <= step["head"][1] <= lay["y"] + lay["height"] for lay in others)  # fmt: skip
                assert (form == "here") == bool(step.get("sign"))
        _plays(_one_step_episode(scene, steps[0]))


def test_v6_swaps():
    for form in ("circles and two-headed arrow", "circles and line", "two-headed arrow"):
        steps = _forms("swap", "L4", {"swap": form}, tries=10)
        assert steps, form
        assert steps[0]["edits"] == [{"op": "swap", "id": "L4", "with": "L5"}]
        if form == "circles and line":
            assert all(step.get("sign") for step in steps)  # a bare line between circles always says "swap"
        _plays(_one_step_episode(_rich_design(), steps[0]))


def test_v6_requests_mix_marks_contrast_arrows_and_pass(tmp_path, monkeypatch):
    from . import grammar  # noqa: PLC0415

    _word_cache(tmp_path, monkeypatch)
    actions, contrast, noteless = set(), 0, 0
    for index in range(150):
        episode = build_episode(_rich_design(), index, 3, version=6)
        if episode is None:
            continue
        plan = _plays(episode)
        marks = [step for step in episode["steps"] if step["op"] == "mark"]
        actions |= {step["action"] for step in marks}
        contrast += any(map(grammar.has_arrow, marks)) and any(step.get("form") == "bare" for step in marks)
        noteless += any((step.get("sign") or {}).get("noteless") or (step.get("rays") and not step.get("sign"))
                        for step in marks)  # fmt: skip
        assert all(step["op"] != "mark" or "picks the layer" in plan or step["action"] in ("move", "swap")
                   or step.get("rays") or step["sign"]["kind"] == "thick underline" for step in marks)  # fmt: skip
    assert actions == set(grammar.ACTIONS)
    assert contrast >= 5 and noteless > 0


def test_v6_exact_leaves_out_noteless_resizes(tmp_path, monkeypatch):
    _word_cache(tmp_path, monkeypatch)
    resizes = 0
    for index in range(150):
        episode = build_episode(_rich_design(), index, 9, version=6, exact=True)
        if episode is None:
            continue
        for step in episode["steps"]:
            if step["op"] == "mark" and step["action"] == "resize":
                resizes += 1
                assert step["sign"] and not step["sign"].get("noteless")
    assert resizes > 0


def test_build_data_mix_weights():
    import pytest  # noqa: PLC0415

    from . import build_data  # noqa: PLC0415

    assert build_data._weights("6=0.6,4=0.4") == {6: 0.6, 4: 0.4}
    assert build_data._weights("6=0.6,4=0.25,5=0.15") == {6: 0.6, 4: 0.25, 5: 0.15}
    for bad in ("4=1", "6=0.5,2=0.5", "6=0"):
        with pytest.raises(ValueError):
            build_data._weights(bad)


def test_prompt_6_changes_only_the_system_message(tmp_path, monkeypatch):
    import pytest  # noqa: PLC0415

    from . import build_data, markup  # noqa: PLC0415
    from .tasks import eval_record, training_row  # noqa: PLC0415

    _word_cache(tmp_path, monkeypatch)
    checked = 0
    for version in (4, 5, 6):
        for index in range(6):
            episode = build_episode(_rich_design(), index, 3, version=version)
            if episode is None:
                continue
            old, new = training_row(episode), training_row({**episode, "prompt": 6})
            before, after = json.loads(old["messages"]), json.loads(new["messages"])
            assert before[0]["content"] == markup.SYSTEM_PROMPT and after[0]["content"] == markup.SYSTEM_PROMPT_V6
            assert before[1:] == after[1:] and old["tools"] == new["tools"] and old["id"] == new["id"]
            assert "prompt" not in eval_record(episode) and eval_record({**episode, "prompt": 6})["prompt"] == 6
            checked += 1
    assert checked >= 10
    with pytest.raises(ValueError, match="API 2 prompt"):
        play({**build_episode(_design(), 0, 42), "prompt": 6}, lambda *_: {"role": "assistant", "content": "x"})
    sketch = json.dumps({"id": "s", "messages": json.dumps([{"role": "system", "content": markup.SYSTEM_PROMPT}])})
    chat = json.dumps({"id": "c", "messages": json.dumps([{"role": "user", "content": "hi"}])})
    assert (
        json.loads(json.loads(build_data._replay_prompt(sketch, 6))["messages"])[0]["content"]
        == markup.SYSTEM_PROMPT_V6
    )
    assert build_data._replay_prompt(chat, 6) == chat and build_data._replay_prompt(sketch, None) == sketch


def test_v6_pen_stands_out_from_what_lies_under_the_mark():
    from random import Random  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    from . import grammar, markup, strokes  # noqa: PLC0415

    for under in ("#101010", "#e0262f", "#1d5bd8", "#f4f4f4"):
        backdrop = Image.new("RGB", (200, 200), under)
        for pen in strokes.PENS:
            for seed in range(5):
                chosen = grammar.contrast_pen(backdrop, (20, 20, 120, 120), pen, Random(seed))
                assert markup.color_distance(chosen, under) >= grammar.PEN_CONTRAST
                if markup.color_distance(pen, under) >= grammar.PEN_CONTRAST:
                    assert chosen == pen  # a pen that already stands out is kept


def test_v42_mix_splits_sketch_rows_by_share_and_takes_v5_focus_rows(monkeypatch):
    from . import build_data  # noqa: PLC0415

    def row(version, seed, number, op):
        call = {"function": {"name": "apply_patches", "arguments": json.dumps({"ops": [{"op": op, "id": "L1"}]})}}
        messages = [{"role": "assistant", "tool_calls": [call]}]
        return json.dumps({"id": f"v{version}-s{seed}-{number}", "messages": json.dumps(messages)}) + "\n"

    built = []

    def fake_build(per, seed, version, api, cache, prompt=None, clean=False):
        built.append((version, seed, per, prompt))
        ops = ("move", "swap", "text", "color")
        return [row(version, seed, n, ops[n % 4]) for n in range(1000 * per)]

    monkeypatch.setattr(build_data, "_build", fake_build)
    v6 = [row(6, 42, n, "remove") for n in range(3000)]
    rows, counts = build_data._mix_v6(v6, {6: 0.55, 4: 0.30, 5: 0.15}, 3, 42, None, 6, 2000)
    assert counts == {6: 1100, 4: 600, 5: 300} and len(rows) == 2000
    focus = [json.loads(r)["id"] for r in rows if json.loads(r)["id"].startswith("v5")]
    assert all(r.startswith("v5-s43-") for r in focus)
    assert all(build_data._focus(r) for r in rows if json.loads(r)["id"].startswith("v5"))
    assert {(v, s, p) for v, s, _, p in built} == {(4, 42, 6), (5, 43, 6)}


def test_swap_heads_stay_on_their_layers():
    """A swap between two small layers far apart: the heads stay inside each layer's box (before 9 December 2026 they
    stopped 18% of the way along, off both layers; eval-v1-api2's striped corners 700 px apart)."""
    boxes = ((40, 0, 150, 100), (270, 640, 390, 740))
    first, second = (95, 50), (330, 690)
    a, b = swap_ends(first, second, boxes)
    for (x, y), (x0, y0, x1, y1) in zip((a, b), boxes, strict=True):
        assert x0 <= x <= x1 and y0 <= y <= y1
    # large layers close together keep the old 18%
    assert swap_ends((0, 0), (100, 0), ((-200, -50, 200, 50), (-100, -50, 300, 50))) == ((18.0, 0.0), (82.0, 0.0))


def test_clean_build_skips_hidden_layers_but_keeps_twins():
    """Clean builds (9 December 2026) never edit a layer that doesn't show (here L6, painted the background's colour);
    the old build does, and stays as it was. A layer under a stacked twin (here L2, with a copy on top) stays a
    target in both: the answer key takes the edit on either copy (owner, decisions/v43-fixes)."""
    design = _design()
    design["layers"][5] = {**design["layers"][5], "image": design["layers"][0]["image"]}
    design["layers"][1] = {**design["layers"][1], "image": _png((250, 250, 250, 255))}  # stands out from L1
    design["layers"].append({**design["layers"][1], "id": "L7", "editable": False})
    touched = {False: set(), True: set()}
    for clean in (False, True):
        for index in range(40):
            episode = build_episode(design, index, 42, version=3, clean=clean)
            if episode is not None:
                touched[clean] |= {edit.get(key) for edit in episode["edits"] for key in ("id", "with")} - {None}
    assert {"L2", "L6"} <= touched[False]
    assert "L6" not in touched[True]
    assert "L2" in touched[True]


def test_clean_note_needs_a_clear_spot():
    """A clean build's note never lands on another layer: on a canvas tiled with small graphics there is no spot, and
    the request gives way to another (NoRoom); the old build writes it over them."""
    tiles = [
        {"id": f"T{i}", "kind": "graphic", "label": "graphic", "x": 96 * (i % 8), "y": 96 * (i // 8), "width": 90,
         "height": 90, "opacity": 1.0, "editable": False, "image": _png((200, 0, 0, 255))}
        for i in range(64)
    ]  # fmt: skip
    crowded = {"id": "tiled", "title": "test", "width": 768, "height": 768, "layers": tiles}
    assert _note_spot(crowded, _box(tiles[27]), 120, 30, [])
    token = CLEAN.set(True)
    try:
        with pytest.raises(NoRoom):
            _note_spot(crowded, _box(tiles[27]), 120, 30, [])
    finally:
        CLEAN.reset(token)


def test_clean_build_is_deterministic_and_draws_per_generator():
    """The same seed gives the same clean request; generators 3 and 4's streams differ (v4.2's mix held 787 rows that
    two generators drew alike)."""
    design = _design()
    first = [build_episode(design, index, 42, version=3, clean=True) for index in range(5)]
    again = [build_episode(design, index, 42, version=3, clean=True) for index in range(5)]
    assert [e and e["edits"] for e in first] == [e and e["edits"] for e in again]
    plain = [build_episode(design, index, 42, version=3) for index in range(5)]
    assert [e and e["edits"] for e in first] != [e and e["edits"] for e in plain]


def test_human_page_names_a_recoloured_graphic_and_shows_its_colour():
    """human-marks-4 p4-08: "Recolour graphic to #a52a2a" named no graphic and the after picture showed no change."""
    from . import human, markup, showcase  # noqa: PLC0415

    def layer(i, kind, x, y, w, h, **more):
        return {"id": i, "kind": kind, "label": kind, "x": x, "y": y, "width": w, "height": h, "opacity": 1.0,
                "editable": True, "image": _png((70, 185, 233, 255)), **more}  # fmt: skip

    scene = {"id": "d", "width": 400, "height": 300, "layers": [
        layer("L1", "graphic", 200, 150, 150, 100, colors=["#46b9e9"]),
        layer("L2", "graphic", 20, 150, 120, 120, colors=["#46b9e9"]),
        layer("L3", "text", 30, 180, 100, 30, text="Free Exam", color="#ffffff", label='text "Free Exam"'),
        layer("L4", "text", 210, 20, 150, 40, text="Jarrell", color="#144b7d", label='text "Jarrell"'),
    ]}  # fmt: skip
    edits = [{"op": "color", "id": "L2", "color": "#a52a2a"}, {"op": "color", "id": "L1", "color": "#ec407a"}]
    lines = human.changes(scene, edits)
    assert lines[0] == '- Recolour the blue square graphic behind "Free Exam" to brown (#a52a2a)'
    assert lines[1] == '- Recolour the blue graphic at the bottom right, near "Jarrell" to #ec407a (a pink)'
    assert human._color_words("#fb8c00") == "#fb8c00 (an orange)"
    assert human.pens(edits)[:5] == ["#e5484d", "#1f6feb", "#111111", "#a52a2a", "#ec407a"]
    assert "#ffa500" in human.pens([])
    after = showcase.compose(showcase._shown(scene, markup.apply_ops(scene, edits)))
    assert after.getpixel((25, 155))[:3] == (165, 42, 42)  # L2's own pixels, now brown
    assert after.getpixel((345, 245))[:3] == (236, 64, 122)


def test_answer_key_takes_an_edit_on_either_stacked_copy():
    """Two identical layers on top of each other read as one, so a move asked of L2 passes when the model moves its
    twin L7 instead; moving both, or moving L7 along with L2's edit elsewhere, still fails."""
    from .scene import twins  # noqa: PLC0415

    design = _design()
    design["layers"].append({**design["layers"][1], "id": "L7"})
    episode = {"scene": design, "edits": [{"op": "move", "id": "L2", "dx": 120, "dy": 40}]}
    assert twins(design, "L2") == ["L7"] and twins(design, "L3") == []
    asked = apply_ops(design, episode["edits"])
    on_twin = apply_ops(design, [{"op": "move", "id": "L7", "dx": 120, "dy": 40}])
    both = apply_ops(asked, [{"op": "move", "id": "L7", "dx": 120, "dy": 40}])
    assert grade(episode, asked)["success"] and "twin" not in grade(episode, asked)
    assert grade(episode, on_twin) == {**grade(episode, asked), "twin": True}
    assert not grade(episode, both)["success"]
    assert not grade(episode, design)["success"]
    api2 = {**episode, "api": 2}
    assert grade(api2, on_twin)["success"] and not grade(api2, both)["success"]


def test_judge_variants_cover_drop_layer_and_amount():
    from .judge import variants  # noqa: PLC0415

    scene = {"width": 400, "height": 300, "layers": [
        {"id": f"L{k}", "kind": "text", "label": f"t{k}", "x": 40 + 90 * k, "y": 40, "width": 80, "height": 30,
         "opacity": 1.0, "editable": True, "text": f"t{k}", "color": "#000000", "bold": False, "italic": False,
         "align": "center", "caps": False, "lines": 1}
        for k in range(4)
    ]}  # fmt: skip
    ops = [{"op": "move", "id": "L1", "dx": 40, "dy": 80}, {"op": "resize", "id": "L2", "percent": 80}]
    got = variants(scene, ops)
    families = [family for family, _ in got]
    assert got[0] == ("own", ops)
    assert families.count("drop") == 2
    assert ("layer", [{"op": "move", "id": "L0", "dx": 40, "dy": 80}, ops[1]]) in got
    assert ("amount", [{"op": "move", "id": "L1", "dx": 30, "dy": 60}, ops[1]]) in got
    assert ("amount", [ops[0], {"op": "resize", "id": "L2", "percent": 125}]) in got  # the opposite direction
    assert len({repr(candidate) for _, candidate in got}) == len(got)


def test_added_text_takes_the_nearest_texts_style():
    """human-marks-3 p3-19: "Only $19" was added in plain black beside white display type. An added text now takes the
    nearest text's colour, weight, slant, capitals and line height; with no text on the design it stays plain black."""
    from . import markup  # noqa: PLC0415

    design = _design()
    design["layers"][1].update(text="VIDEO", color="#fff8e7", bold=True, italic=False, caps=True, lines=1)
    design["layers"][2].update(text="far away", color="#123456", bold=False, italic=True, caps=False, lines=2)
    added = markup.apply_ops(design, [{"op": "add_text", "text": "Only $19", "x": 150, "y": 160}])["layers"][-1]
    assert (added["color"], added["bold"], added["italic"], added["caps"]) == ("#fff8e7", True, False, True)
    assert added["height"] == 70  # L2's one line of 70 px
    bare = {**design, "layers": [layer for layer in design["layers"] if layer["kind"] != "text"]}
    plain = markup.apply_ops(bare, [{"op": "add_text", "text": "hi", "x": 100, "y": 700}])["layers"][-1]
    assert (plain["color"], plain["bold"], plain["height"]) == ("#000000", False, round(0.045 * 768))


def test_clean_build_asks_for_italic_or_bold_only_when_it_would_show():
    """human-marks-4 p4-20 asked for italic on "London", set in a script face that already slants (its italic flag is
    off), and p1-24 for bold on a heavy face. looks_italic and looks_bold read the text's own picture."""
    from PIL import ImageDraw  # noqa: PLC0415

    from . import markup  # noqa: PLC0415

    def text_layer(slant: float, stroke: int) -> dict:
        image = Image.new("RGBA", (240, 60), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        for x in range(20, 220, 24):  # vertical strokes, sheared by slant
            draw.line([(x + slant * 25, 5), (x - slant * 25, 55)], fill=(0, 0, 0, 255), width=stroke)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return {"id": "L2", "kind": "text", "image": buffer.getvalue(), "lines": 1, "bold": False, "italic": False}

    upright, slanted, heavy = text_layer(0.0, 3), text_layer(0.3, 3), text_layer(0.0, 12)
    assert not markup.looks_italic(upright) and markup.looks_italic(slanted)
    assert not markup.looks_bold(upright) and markup.looks_bold(heavy)
