"""Where the model files live, and how to download them.

All models are plain ONNX files hosted on GitHub releases (k2-fsa/sherpa-onnx),
so no account, token or PyTorch install is needed.
"""
from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List

from .config import MODELS_DIR, SPEAKER_MODELS, WHISPER_MODELS

SPEAKER_DIR = MODELS_DIR / "speaker"
WHISPER_DIR = MODELS_DIR / "whisper"


def speaker_model_path(name: str) -> Path:
    if name not in SPEAKER_MODELS:
        raise KeyError(f"Unknown speaker model '{name}'. Options: {list(SPEAKER_MODELS)}")
    return SPEAKER_DIR / SPEAKER_MODELS[name]["file"]


def whisper_paths(name: str) -> Dict[str, Path]:
    if name not in WHISPER_MODELS:
        raise KeyError(f"Unknown Whisper model '{name}'. Options: {list(WHISPER_MODELS)}")
    folder = WHISPER_DIR / WHISPER_MODELS[name]["dir"]
    return {
        "dir": folder,
        "encoder": folder / f"{name}-encoder.onnx",
        "decoder": folder / f"{name}-decoder.onnx",
        "tokens": folder / f"{name}-tokens.txt",
    }


def speaker_ready(name: str) -> bool:
    return speaker_model_path(name).exists()


def whisper_ready(name: str) -> bool:
    paths = whisper_paths(name)
    return all(paths[k].exists() for k in ("encoder", "decoder", "tokens"))


class ModelMissing(RuntimeError):
    """Raised when a model file has not been downloaded yet."""


def require_speaker(name: str) -> Path:
    if not speaker_ready(name):
        raise ModelMissing(
            f"Speaker model '{name}' is not downloaded. "
            f"Run:  python scripts/download_models.py --speaker {name}"
        )
    return speaker_model_path(name)


def require_whisper(name: str) -> Dict[str, Path]:
    if not whisper_ready(name):
        raise ModelMissing(
            f"Whisper model '{name}' is not downloaded. "
            f"Run:  python scripts/download_models.py --whisper {name}"
        )
    return whisper_paths(name)


# ------------------------------------------------------------------ download
def _fetch(url: str, dest: Path, expected_bytes: int) -> None:
    """Download url to dest with a progress line; verifies the file size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "voice-lock"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or expected_bytes or 0)
        done = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r  {dest.name}: {done / 1e6:6.1f} / {total / 1e6:.1f} MB")
                sys.stdout.flush()
    sys.stdout.write("\n")
    size = part.stat().st_size
    if expected_bytes and size != expected_bytes:
        part.unlink(missing_ok=True)
        raise IOError(
            f"{dest.name}: downloaded {size} bytes, expected {expected_bytes}. "
            "The download was cut off; run the command again."
        )
    part.replace(dest)


def download_speaker(name: str) -> Path:
    info = SPEAKER_MODELS[name]
    dest = speaker_model_path(name)
    if dest.exists() and dest.stat().st_size == info["bytes"]:
        print(f"  {dest.name}: already present")
        return dest
    _fetch(info["url"], dest, info["bytes"])
    return dest


def download_whisper(name: str) -> Path:
    info = WHISPER_MODELS[name]
    paths = whisper_paths(name)
    if whisper_ready(name):
        print(f"  {info['dir']}: already present")
        return paths["dir"]
    archive = WHISPER_DIR / f"{info['dir']}.tar.bz2"
    _fetch(info["url"], archive, info["bytes"])
    print(f"  unpacking {archive.name} ...")
    with tarfile.open(archive, "r:bz2") as tar:
        root = WHISPER_DIR.resolve()
        for member in tar.getmembers():  # refuse paths that escape the folder
            target = (WHISPER_DIR / member.name).resolve()
            if root not in target.parents and target != root:
                raise IOError(f"Unsafe path in archive: {member.name}")
        try:
            tar.extractall(WHISPER_DIR, filter="data")
        except TypeError:   # Python older than 3.11.4 has no filter argument
            tar.extractall(WHISPER_DIR)
    archive.unlink(missing_ok=True)
    # The quantised copies are not used; drop them to save ~160 MB.
    for extra in paths["dir"].glob("*.int8.onnx"):
        extra.unlink(missing_ok=True)
    if not whisper_ready(name):
        raise IOError(f"{info['dir']}: archive did not contain the expected files.")
    return paths["dir"]


def download(speaker: List[str], whisper: List[str]) -> None:
    for name in speaker:
        download_speaker(name)
    for name in whisper:
        download_whisper(name)
