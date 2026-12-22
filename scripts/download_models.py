"""Download the model files (about 235 MB, one time).

    python scripts/download_models.py                 # what the lock needs
    python scripts/download_models.py --all           # plus the extra models
                                                      # used for the comparison
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, models  # noqa: E402


def main() -> int:
    config.safe_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speaker", nargs="*", choices=list(config.SPEAKER_MODELS),
                        help="speaker models to fetch (default: the active one)")
    parser.add_argument("--whisper", nargs="*", choices=list(config.WHISPER_MODELS),
                        help="Whisper models to fetch (default: the active one)")
    parser.add_argument("--all", action="store_true",
                        help="fetch every speaker model (for the model comparison)")
    args = parser.parse_args()

    settings = config.load_settings()
    speaker = args.speaker or [settings["speaker_model"]]
    whisper = args.whisper or [settings["whisper_model"]]
    if args.all:
        speaker = list(config.SPEAKER_MODELS)

    config.ensure_dirs()
    print("Downloading models into", config.MODELS_DIR)
    try:
        models.download(speaker, whisper)
    except Exception as exc:
        print(f"\nDownload failed: {exc}")
        print("Check the internet connection and run this command again.")
        return 1
    print("Models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
