"""Check the deployed demo end to end: start the GPU server, send one drawn mark, and print what the model did.

    python -m competition.sketch.demo.smoke [--url https://duy-le--halo-sketch-demo.us-east.modal.run] [--design ID]

Exits 1 when the model returned no edit or a call failed. Run it after every deploy: a deploy replaces the GPU
container, so the first request after it waits for a cold start (about 3.5 to 5 minutes, weights from the volume).

A request that takes longer than 150 s gets Modal's 303 redirect to a result URL, to be fetched with GET; urllib's
redirect handler does exactly that (curl needs -L and --data without -X POST, or it re-sends the POST and gets a 400).
"""

import argparse
import json
import sys
import time
import urllib.request

URL = "https://duy-le--halo-sketch-demo.us-east.modal.run"


def _call(url: str, body: dict | None = None, timeout: float = 900) -> dict | list:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default=URL)
    parser.add_argument("--design", help="a design id from /api/designs (default: the first)")
    args = parser.parse_args()
    designs = _call(f"{args.url}/api/designs")
    design = next((d for d in designs if d["id"] == args.design), None) if args.design else designs[0]
    if design is None:
        print(f"no design {args.design}; the demo has {len(designs)}", file=sys.stderr)  # noqa: T201
        return 1
    _call(f"{args.url}/api/warm", {})
    # A cross in the middle of the upper third, drawn on the poster shown 768 px wide, as the page sends it.
    w, h = 768, 768 * design["height"] / design["width"]
    cx, cy, d = w / 2, h / 3, w * 0.06
    strokes = [{"pen": "#e0262f", "width": 6, "points": [[cx - d, cy - d, 0, 0.5], [cx + d, cy + d, 120, 0.5]]},
               {"pen": "#e0262f", "width": 6, "points": [[cx + d, cy - d, 0, 0.5], [cx - d, cy + d, 120, 0.5]]}]  # fmt: skip
    started = time.time()
    result = _call(f"{args.url}/api/edit", {"design": design["id"], "strokes": strokes, "shown_width": w})
    summary = {"design": design["id"], "ops": result["ops"], "calls": result["calls"], "errors": result["errors"],
               "model_seconds": result["seconds"], "wall_seconds": round(time.time() - started, 1)}  # fmt: skip
    print(json.dumps(summary))  # noqa: T201
    return 0 if result["ops"] and not result["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
