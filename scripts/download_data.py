"""Download the challenge frames and unpack them into ``data/frames``.

The clips are the 33-class subset of Something-Something v2 prepared for the
"What Happens Next?" challenge (4 JPEG frames per clip). They are not
redistributed here: this script fetches the archive the course provides.

    python scripts/download_data.py            # from the repository root
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

DRIVE_ID = "1h2tliUjXkpmuRIoJkUdv9Qz-zTdIkf1F"  # frames.zip, linked from the course repository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()

    import gdown  # imported here so the rest of the repo does not depend on it

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "frames.zip"
    if not archive.exists():
        gdown.download(id=DRIVE_ID, output=str(archive), quiet=False)

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(args.out)

    # The archive unpacks to a folder whose name changed between releases;
    # normalise it to data/frames/{train,val,test}.
    target = args.out / "frames"
    if not target.exists():
        for candidate in args.out.iterdir():
            if candidate.is_dir() and (candidate / "train").exists():
                shutil.move(str(candidate), str(target))
                break
    print(f"Frames ready in {target}")


if __name__ == "__main__":
    main()
