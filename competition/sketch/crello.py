"""Real layered designs from Crello (cyberagent/crello, CDLA-Permissive-2.0), loaded and recomposited with Pillow."""

import io
import re
from collections import Counter
from collections.abc import Iterator

from PIL import Image

KINDS = ("graphic", "text", "photo", "background", "masked graphic")
LONG_SIDE = 768
COLUMNS = [
    "id",
    "title",
    "category",
    "canvas_width",
    "canvas_height",
    "type",
    "left",
    "top",
    "width",
    "height",
    "angle",
    "opacity",
    "image",
    "text",
]
# Generator v4 also reads each layer's colours and type style (rich designs).
RICH_COLUMNS = ["color", "font_bold", "font_italic", "text_line", "text_color", "text_align", "capitalize"]
ALIGN = {1: "left", 2: "center", 3: "right"}


def _label(kind: str, text: str) -> str:
    if kind == "text":
        first = " ".join(text.split())[:32]
        return f'text "{first}"' if first else "text"
    return kind


def _inside_share(x, y, w, h, cw, ch) -> float:
    ix = max(0.0, min(x + w, cw) - max(x, 0.0))
    iy = max(0.0, min(y + h, ch) - max(y, 0.0))
    return (ix * iy) / max(1.0, w * h)


def _hex(rgba: str) -> str | None:
    match = re.match(r"rgba?\(\s*(\d+),\s*(\d+),\s*(\d+)", rgba or "")
    return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in match.groups())) if match else None


def _rich(row: dict, index: int, kind: str) -> dict:
    """A text layer's full text, colour (the most common character colour), bold and italic (most characters),
    alignment, capitals flag and line count; a graphic's fill colours."""
    if kind == "text":
        colors = [c for c in (_hex(v) for v in row["text_color"][index] or []) if c]
        bold, italic = row["font_bold"][index] or [], row["font_italic"][index] or []
        return {
            "text": row["text"][index] or "",
            "color": Counter(colors).most_common(1)[0][0] if colors else "#000000",
            "bold": sum(bold) * 2 > len(bold),
            "italic": sum(italic) * 2 > len(italic),
            "align": ALIGN.get(row["text_align"][index], "left"),
            "caps": bool(row["capitalize"][index]),
            "lines": max(row["text_line"][index] or [0]) + 1,
        }
    if kind == "graphic":
        colors = [c for c in (_hex(v) for v in row["color"][index] or []) if c]
        return {"colors": list(dict.fromkeys(colors))} if colors else {}
    return {}


def design_from_row(row: dict, rich: bool = False) -> dict | None:
    """A design with integer layer boxes on a canvas whose long side is 768 px, or None when unsuitable. Rich designs
    also carry each layer's text, colours and type style (generator v4)."""
    cw, ch = float(row["canvas_width"]), float(row["canvas_height"])
    if not 0.5 <= cw / ch <= 2.0 or any(abs(a or 0) > 0.5 for a in row["angle"]):
        return None
    scale = LONG_SIDE / max(cw, ch)
    width, height = round(cw * scale), round(ch * scale)
    layers = []
    editable = 0
    for index, kind_code in enumerate(row["type"]):
        x, y = row["left"][index] * scale, row["top"][index] * scale
        w, h = max(1.0, row["width"][index] * scale), max(1.0, row["height"][index] * scale)
        kind = KINDS[kind_code]
        area_share = (w * h) / (width * height)
        background = kind == "background" or area_share > 0.9
        movable = not background and 0.015 <= area_share <= 0.45 and _inside_share(x, y, w, h, width, height) >= 0.85
        image = row["image"][index]
        if not image or not image.get("bytes"):
            return None
        layers.append(
            {
                "id": f"L{index + 1}",
                "kind": kind,
                "label": _label(kind, row["text"][index] or ""),
                "x": round(x),
                "y": round(y),
                "width": max(1, round(w)),
                "height": max(1, round(h)),
                "opacity": float(row["opacity"][index] if row["opacity"][index] is not None else 1.0),
                "editable": movable,
                "image": image["bytes"],
                **(_rich(row, index, kind) if rich else {}),
            }
        )
        editable += movable
    if not 3 <= editable <= 12:
        return None
    design = {"id": row["id"], "title": row["title"], "width": width, "height": height, "layers": layers}
    return {**design, "rich": True} if rich else design


def iter_designs(path: str, limit: int | None = None, rich: bool = False) -> Iterator[dict]:
    # Only data preparation reads parquet; the vLLM evaluation image has no pyarrow.
    import pyarrow.parquet as pq  # noqa: PLC0415

    count = 0
    columns = COLUMNS + RICH_COLUMNS if rich else COLUMNS
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
        for row in batch.to_pylist():
            design = design_from_row(row, rich)
            if design is None:
                continue
            yield design
            count += 1
            if limit is not None and count >= limit:
                return


_CACHE: dict[int, Image.Image] = {}


def _element(data: bytes) -> Image.Image:
    key = hash(data)
    if key not in _CACHE:
        if len(_CACHE) > 4096:
            _CACHE.clear()
        _CACHE[key] = Image.open(io.BytesIO(data)).convert("RGBA")
    return _CACHE[key]


def compose(scene: dict) -> Image.Image:
    """Paste every layer's own image at its box, in paint order, onto a white canvas."""
    canvas = Image.new("RGBA", (scene["width"], scene["height"]), (255, 255, 255, 255))
    for layer in scene["layers"]:
        art = _element(layer["image"]).resize((layer["width"], layer["height"]), Image.LANCZOS)
        if layer["opacity"] < 1:
            alpha = art.getchannel("A").point(lambda value, o=layer["opacity"]: round(value * o))
            art.putalpha(alpha)
        # alpha_composite refuses negative offsets; paste with the alpha mask handles layers that bleed off the canvas.
        canvas.paste(art, (layer["x"], layer["y"]), art)
    return canvas.convert("RGB")
