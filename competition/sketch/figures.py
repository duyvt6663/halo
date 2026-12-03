"""Figures for the writeup: a gallery of generated requests, drawn as SVG with embedded JPEG tiles."""

import base64
import io
from html import escape

from .tasks import build_episode

FONT = "Geist, 'Helvetica Neue', Arial, sans-serif"
GLYPH = {"move": "arrow: move", "resize": "box: resize", "remove": "cross: remove", "swap": "two-headed arrow: swap"}


def _jpeg(image, height: int) -> tuple[str, int]:
    width = round(image.width * height / image.height)
    buffer = io.BytesIO()
    image.resize((width * 2, height * 2)).save(buffer, format="JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode(), width


def pick_gallery(designs, count: int, seed: int) -> list[dict]:
    """Requests that together show every gesture, preferring two gestures per request."""
    chosen, seen = [], set()
    for design in designs:
        episode = build_episode(design, 0, seed, edits=2)
        if episode is None:
            continue
        kinds = {op["op"] for op in episode["edits"]}
        if kinds <= seen and len(chosen) < count - 1:
            continue
        chosen.append(episode)
        seen |= kinds
        if len(chosen) == count:
            break
    return chosen


def gallery_svg(episodes: list[dict], title: str, note: str, height: int = 300) -> str:
    tiles, x = [], 16
    for episode in episodes:
        data, width = _jpeg(episode["image"], height)
        tiles.append(
            f'<image x="{x}" y="70" width="{width}" height="{height}" href="data:image/jpeg;base64,{data}"/>'
            f'<rect x="{x}" y="70" width="{width}" height="{height}" fill="none" stroke="#d9dce3"/>'
        )
        for line, op in enumerate(episode["edits"]):
            label = GLYPH[op["op"]]
            tiles.append(
                f'<text x="{x}" y="{70 + height + 22 + 18 * line}" font-family="{FONT}" font-size="13" fill="#1d1f24">'
                f"{escape(label)}</text>"
            )
        x += width + 16
    total = x
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="{70 + height + 64}" '
        f'viewBox="0 0 {total} {70 + height + 64}"><rect width="100%" height="100%" fill="#fff"/>'
        f'<text x="16" y="30" font-family="{FONT}" font-size="18" font-weight="700" fill="#1d1f24">{escape(title)}</text>'
        f'<text x="16" y="52" font-family="{FONT}" font-size="13" fill="#5b6270">{escape(note)}</text>'
        + "".join(tiles)
        + "</svg>"
    )
