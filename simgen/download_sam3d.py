"""Download the official ModelScope snapshot with resumable, verified files."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "https://www.modelscope.cn"
MODEL = "facebook/sam-3d-objects"


def download(out):
    url = f"{HOST}/api/v1/models/{MODEL}/repo/files?Revision=master&Recursive=true"
    entries = json.loads(subprocess.check_output(["curl", "-fsSL", url]))["Data"][
        "Files"
    ]
    names = {"LICENSE", "checkpoints/pipeline.yaml"}
    for name in (
        "ss_generator",
        "slat_generator",
        "ss_decoder",
        "slat_decoder_mesh",
        "slat_decoder_gs",
        "slat_decoder_gs_4",
    ):
        names.update(f"checkpoints/{name}.{ext}" for ext in ("yaml", "ckpt"))
    files = {item["Path"]: item for item in entries if item["Path"] in names}
    if files.keys() != names:
        raise ValueError(f"Missing files: {names - files.keys()}")

    def fetch(name):
        item = files[name]
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        src = path if path.exists() else part
        if not path.exists() and (
            not part.exists() or part.stat().st_size < item["Size"]
        ):
            subprocess.run(
                [
                    "curl",
                    "--retry",
                    "3",
                    "-fsSL",
                    "-C",
                    "-",
                    "-o",
                    str(part),
                    f"{HOST}/models/{MODEL}/resolve/master/{name}",
                ],
                check=True,
            )
        digest = hashlib.sha256()
        with src.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                digest.update(chunk)
        if src.stat().st_size != item["Size"] or digest.hexdigest() != item["Sha256"]:
            raise ValueError(f"Checksum mismatch: {src}")
        if src != path:
            part.rename(path)
        print(name, item["Size"], flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))
    (out / "manifest.json").write_text(json.dumps(files, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path(".models/sam-3d-objects"))
    download(p.parse_args().output)
