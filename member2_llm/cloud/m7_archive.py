"""Validate a bounded M7 package before writing anything from the ZIP."""

import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath


MANIFEST = "m7_package_manifest.json"
MAX_FILE = 8 * 2**20
MAX_TOTAL = 16 * 2**20


def safe_member(name):
    path = PurePosixPath(name)
    reserved = {"con", "prn", "aux", "nul"} | {
        f"{prefix}{index}" for prefix in ("com", "lpt") for index in range(1, 10)
    }
    return (
        name == path.as_posix() and not path.is_absolute() and bool(path.parts)
        and not any(part in ("..", ".") for part in path.parts)
        and not any(character in name for character in ("\\", ":", "\x00"))
        and not any(part.endswith((".", " ")) or part.split(".")[0].casefold() in reserved
                    for part in path.parts)
    )


def checked_members(payload):
    if len(payload) > MAX_TOTAL:
        raise ValueError("ZIP exceeds the package limit.")
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        entries = bundle.infolist()
        names = [entry.filename for entry in entries]
        folded = {name.casefold() for name in names}
        if (len(entries) > 100 or len(folded) != len(names) or MANIFEST not in names
            or sum(entry.file_size for entry in entries) > MAX_TOTAL):
            raise ValueError("Invalid package directory.")
        for entry in entries:
            if (not safe_member(entry.filename) or entry.file_size > MAX_FILE
                or stat.S_IFMT(entry.external_attr >> 16) != stat.S_IFREG
                or entry.flag_bits & 1
                or any(parent.as_posix().casefold() in folded for parent in PurePosixPath(entry.filename).parents)):
                raise ValueError("Unsafe ZIP member.")
        manifest_raw = bundle.read(MANIFEST)
        manifest = json.loads(manifest_raw)
        expected = manifest["files"]
        if set(expected) != set(names) - {MANIFEST}:
            raise ValueError("ZIP names differ from the manifest allowlist.")
        contents = {name: bundle.read(name) for name in expected}
    for name, value in contents.items():
        if hashlib.sha256(value).hexdigest() != expected[name]:
            raise ValueError(f"Package checksum mismatch: {name}")
    return {**contents, MANIFEST: manifest_raw}


def extract_package(payload, destination):
    members = checked_members(payload)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, value in members.items():
        target = destination.joinpath(*PurePosixPath(name).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(value)
    return destination
