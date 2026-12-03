"""Real layered designs from Crello (cyberagent/crello, CDLA-Permissive-2.0), loaded and recomposited with Pillow."""

import io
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


def _label(kind: str, text: str) -> str:
    if kind == "text":
        first = " ".join(text.split())[:32]
        return f'text "{first}"' if first else "text"
    return kind


def _inside_share(x, y, w, h, cw, ch) -> float:
    ix = max(0.0, min(x + w, cw) - max(x, 0.0))
    iy = max(0.0, min(y + h, ch) - max(y, 0.0))
    return (ix * iy) / max(1.0, w * h)


def design_from_row(row: dict) -> dict | None:
    """A design with integer layer boxes on a canvas whose long side is 768 px, or None when unsuitable."""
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
            }
        )
        editable += movable
    if not 3 <= editable <= 12:
        return None
    return {"id": row["id"], "title": row["title"], "width": width, "height": height, "layers": layers}


def iter_designs(path: str, limit: int | None = None) -> Iterator[dict]:
    # Only data preparation reads parquet; the vLLM evaluation image has no pyarrow.
    import pyarrow.parquet as pq  # noqa: PLC0415

    count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=COLUMNS):
        for row in batch.to_pylist():
            design = design_from_row(row)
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
