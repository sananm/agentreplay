"""Content-addressed blob store: each payload lives at root/<sha256 hex>."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

_REF = re.compile(r"[0-9a-f]{64}")


class CorruptBlob(Exception):
    pass


class BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def put(self, data: bytes) -> str:
        ref = hashlib.sha256(data).hexdigest()
        path = self.root / ref
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            # write then rename, so a crash never leaves a truncated blob under a valid ref
            fd, tmp = tempfile.mkstemp(dir=self.root)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        return ref

    def get(self, ref: str) -> bytes:
        # refs are read from journals that may come from someone else; never let one name another path
        if not _REF.fullmatch(ref):
            raise ValueError(f"invalid blob ref {ref!r}: expected a sha256 hex digest")
        data = (self.root / ref).read_bytes()
        if hashlib.sha256(data).hexdigest() != ref:  # truncated or edited: never serve it as the recording
            raise CorruptBlob(f"blob {ref} in {self.root} does not match its content hash")
        return data
