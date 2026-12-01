"""Assemble and verify the exact 2026-11-24 one-block inputs and reference logits."""
import argparse
import errno
from pathlib import Path
import os
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from plan_set import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path, help="original full Small fixture, or original one-block fixture")
    parser.add_argument("references", type=Path, help="directory with the two archived A100 .npy references")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"fixture directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).with_name("one-block-fixture.sha256")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "fixture"
        for line in manifest.read_text().splitlines():
            expected, name = line.split()
            src = (args.references if name.startswith("ref") else args.small) / name
            dst = staged / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(src, dst)
            if digest(dst).hex() != expected:
                raise ValueError(f"{src} differs from the original one-block artifact")
        staged.rename(args.output)


if __name__ == "__main__":
    main()
