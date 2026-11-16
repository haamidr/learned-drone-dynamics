"""Replace a served model folder without readers ever finding no model.

A directory cannot be swapped atomically everywhere (Windows will not rename over a
non-empty folder), so the swap is two renames, and readers cover the gap:

    write <dir>.tmp  ->  rename <dir> to <dir>.old  ->  rename <dir>.tmp to <dir>  ->  delete <dir>.old

At every moment a complete model exists at <dir> or <dir>.old. `open_model_dir` reads
from whichever is complete, retrying briefly if a swap happens in the middle of a read.
If the writer crashes between the renames, <dir>.old is still served, and the next swap
cleans it up. Only depends on the standard library (the API image has no MLflow).
"""
import shutil
import time
from pathlib import Path

REQUIRED = ("model.pt", "config.json")


def staging_dir(out):
    """A fresh, empty <out>.tmp to write the new model into."""
    tmp = Path(out).with_name(Path(out).name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    return tmp


def swap_in(tmp, out):
    """Make the complete folder `tmp` the model at `out`."""
    tmp, out = Path(tmp), Path(out)
    old = out.with_name(out.name + ".old")
    if out.exists():
        if old.exists():  # left by a crashed swap; `out` is the newer complete model
            shutil.rmtree(old)
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)


def open_model_dir(path, load, attempts=20, wait=0.1):
    """Call load(folder) on `path`, or on `path`.old during a swap; retries for ~2 s."""
    path = Path(path)
    old = path.with_name(path.name + ".old")
    err = None
    for _ in range(attempts):
        for d in (path, old):
            if all((d / f).exists() for f in REQUIRED):
                try:
                    return load(d)
                except OSError as e:  # renamed away while reading
                    err = e
        time.sleep(wait)
    raise FileNotFoundError(f"no complete model in {path} (or {old}): {err}")
