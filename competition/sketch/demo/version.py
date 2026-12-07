"""A hash of the demo's own files. For a minute after a deploy the previous web container still answers, so smoke.py
compares the deployed hash (GET /api/version) with the local files' and waits."""

import hashlib
from pathlib import Path


def code_version(demo: Path) -> str:
    digest = hashlib.sha256()
    for name in ("app.py", "index.html"):
        digest.update((demo / name).read_bytes())
    return digest.hexdigest()[:12]
