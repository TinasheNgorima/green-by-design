"""Download the public source files and rebuild the chapter's input data.

The repository holds no data (FRED-MD may not be redistributed; see data/README.md).
This script fetches each input, checks it against data/inputs.lock.json, and writes the
three inputs that Experiments 1 and 2 read:

    data/inputs/fred_md.csv            FRED-MD 2026-03 vintage, downloaded from the St. Louis Fed
                                       unchanged (Exp 1 applies the McCracken & Ng tcodes)
    data/inputs/superconductivity.npz  rebuilt from Matasov & Krasavina sc_mean.csv:
                                       81 features, target critical_temp
    data/inputs/tcga_ksaai.npz         the chapter's exact TCGA matrix (9,310 x 500), downloaded
                                       from its Zenodo data record (see data/README.md for how
                                       it was made from the KsaaiP2 Zarr store)

Each input is checked against a fingerprint of the file used in the chapter (a hash of its
X and y arrays, so it does not depend on zip timestamps). Run from anywhere:

    python tools/fetch_inputs.py                          # download, verify, build, verify
    python tools/fetch_inputs.py --raw-dir <folder>       # use fred_md.csv / sc_mean.csv already
                                                          # downloaded (e.g. ksaai_scalability/data/raw)

One-time setup by the author:

    python tools/fetch_inputs.py --raw-dir <ksaai>/data/raw --tcga-file <chapter tcga_ksaai.npz> \
        --compare <chapter superconductivity.npz> <chapter fred_md.csv> --write-lock
    # after uploading tcga_ksaai.npz to Zenodo:
    python tools/fetch_inputs.py --set-tcga-url https://zenodo.org/records/<id>/files/tcga_ksaai.npz

--write-lock writes data/inputs.lock.json only if every --compare file matches the rebuild.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "inputs"
RAW = INPUTS / "raw"
LOCK = ROOT / "data" / "inputs.lock.json"

# Source files: same URLs as KsaaiP2 config.yaml; Matasov's file is pinned to its commit.
SOURCES = {
    "fred_md.csv": {
        "url": "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2026-03-md.csv",
        "aliases": ["fred_md.csv", "2026-03-md.csv"],
    },
    "sc_mean.csv": {
        "url": "https://raw.githubusercontent.com/matasovav/DATA_SC/034bbb806b2893889f313a4db6816a9d16c9bd37/sc_mean.csv",
        "aliases": ["sc_mean.csv"],
    },
}

SC_TARGET, SC_DROP = "critical_temp", ["material"]


# --------------------------------------------------------------------------- #
#  Hashing                                                                    #
# --------------------------------------------------------------------------- #
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def content_sha256(X: np.ndarray, y: np.ndarray) -> str:
    """Fingerprint of the data itself: shapes plus X and y as C-ordered float64."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(np.ravel(y), dtype=np.float64)
    h = hashlib.sha256(f"X{X.shape}y{y.shape}".encode())
    h.update(X.tobytes())
    h.update(y.tobytes())
    return h.hexdigest()


def fingerprint(path: Path) -> dict:
    """What the lock file records for one input."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as d:
            X, y = d["X"], d["y"]
            return {"content_sha256": content_sha256(X, y), "shape": list(np.shape(X))}
    return {"sha256": file_sha256(path)}


def same(a: dict, b: dict) -> bool:
    key = "content_sha256" if "content_sha256" in a else "sha256"
    return a.get(key) is not None and a.get(key) == b.get(key)


# --------------------------------------------------------------------------- #
#  Step 1: source files                                                       #
# --------------------------------------------------------------------------- #
def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"  downloading {dest.name} ...", flush=True)
    t0 = time.time()
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    part.replace(dest)
    print(f"  {dest.name}: {dest.stat().st_size / 2**20:.1f} MB in {time.time() - t0:.0f} s")


def get_sources(raw_dir: Path | None, lock: dict, strict: bool) -> dict[str, Path]:
    paths, problems = {}, []
    for name, src in SOURCES.items():
        path = None
        if raw_dir is not None:
            path = next((raw_dir / a for a in src["aliases"] if (raw_dir / a).is_file()), None)
            if path is None:
                problems.append(f"{name}: not found in {raw_dir} (looked for {src['aliases']})")
                continue
        else:
            path = RAW / name
            if not path.is_file():
                download(src["url"], path)
        got = file_sha256(path)
        want = lock.get("sources", {}).get(name, {}).get("sha256")
        if want is None:
            msg = f"{name}: no SHA-256 in the lock file yet (got {got[:12]}...)"
            if strict:
                problems.append(msg)
            else:
                print("  note: " + msg)
        elif got != want:
            problems.append(f"{name}: SHA-256 {got[:12]}... does not match the lock file "
                            f"({want[:12]}...). The source may have changed since the chapter.")
        else:
            print(f"  {name}: SHA-256 OK")
        paths[name] = path
    if problems:
        sys.exit("Source files:\n  " + "\n  ".join(problems))
    return paths


# --------------------------------------------------------------------------- #
#  Step 2: rebuild the inputs                                                 #
# --------------------------------------------------------------------------- #
def build_fredmd(src: Path) -> Path:
    out = INPUTS / "fred_md.csv"
    if src.resolve() != out.resolve():
        shutil.copyfile(src, out)
    print(f"  fred_md.csv: copied unchanged")
    return out


def build_supercond(src: Path) -> Path:
    df = pd.read_csv(src)
    df = df.drop(columns=[c for c in SC_DROP if c in df.columns])   # chemical formula is not a feature
    y = df.pop(SC_TARGET).to_numpy(dtype=np.float64)
    X = df.to_numpy(dtype=np.float64)
    out = INPUTS / "superconductivity.npz"
    np.savez_compressed(out, X=X, y=y, names=np.array(df.columns, dtype=str), task="regression")
    print(f"  superconductivity.npz: X={X.shape}")
    return out


def get_tcga(lock: dict, local: Path | None) -> Path:
    """The chapter's TCGA matrix is published as-is (see data/README.md): copy it from a
    local file (author setup) or download it from the URL in the lock file."""
    out = INPUTS / "tcga_ksaai.npz"
    if local is not None:
        if local.resolve() != out.resolve():
            shutil.copyfile(local, out)
        print("  tcga_ksaai.npz: copied from the given file")
        return out
    entry = lock.get("inputs", {}).get("tcga_ksaai.npz", {})
    url, want = entry.get("url"), entry.get("sha256")
    if not url:
        sys.exit("tcga_ksaai.npz: no download URL in data/inputs.lock.json yet "
                 "(the author sets it with --set-tcga-url after the Zenodo upload).")
    if not (out.is_file() and want and file_sha256(out) == want):
        download(url, out)
    if want and file_sha256(out) != want:
        sys.exit(f"tcga_ksaai.npz: SHA-256 does not match the lock file; the download may be damaged.")
    print("  tcga_ksaai.npz: SHA-256 OK")
    return out


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, help="folder with the source files already downloaded")
    ap.add_argument("--compare", type=Path, nargs="*", default=[],
                    help="the chapter's original input files, matched by file name")
    ap.add_argument("--write-lock", action="store_true",
                    help="record source and input fingerprints in data/inputs.lock.json")
    ap.add_argument("--only", nargs="*", choices=["fredmd", "supercond", "tcga"],
                    help="rebuild only these inputs")
    ap.add_argument("--tcga-file", type=Path, help="author setup: the chapter's tcga_ksaai.npz")
    ap.add_argument("--set-tcga-url", help="author setup: record the Zenodo URL of tcga_ksaai.npz")
    a = ap.parse_args()

    lock = json.loads(LOCK.read_text()) if LOCK.is_file() else {}
    if a.set_tcga_url:
        if "tcga_ksaai.npz" not in lock.get("inputs", {}):
            sys.exit("Run the setup with --tcga-file ... --write-lock first.")
        lock["inputs"]["tcga_ksaai.npz"]["url"] = a.set_tcga_url
        LOCK.write_text(json.dumps(lock, indent=2) + "\n")
        print(f"Recorded the TCGA URL in {LOCK.relative_to(ROOT).as_posix()}")
        return 0
    strict = not a.write_lock          # the normal run needs a complete lock file
    INPUTS.mkdir(parents=True, exist_ok=True)

    print("1. Source files")
    src = get_sources(a.raw_dir.expanduser().resolve() if a.raw_dir else None, lock, strict)

    print("2. Rebuilding inputs")
    todo = set(a.only or ["fredmd", "supercond", "tcga"])
    built = {}
    if "fredmd" in todo:
        built["fred_md.csv"] = build_fredmd(src["fred_md.csv"])
    if "supercond" in todo:
        built["superconductivity.npz"] = build_supercond(src["sc_mean.csv"])
    if "tcga" in todo:
        built["tcga_ksaai.npz"] = get_tcga(lock, a.tcga_file)
    fps = {name: fingerprint(path) for name, path in built.items()}
    if "tcga_ksaai.npz" in built:                  # downloaded as-is, so also keep the file hash
        fps["tcga_ksaai.npz"]["sha256"] = file_sha256(built["tcga_ksaai.npz"])
        old = lock.get("inputs", {}).get("tcga_ksaai.npz", {})
        if old.get("url"):
            fps["tcga_ksaai.npz"]["url"] = old["url"]

    print("3. Checking the inputs")
    ok = True
    if a.compare:
        for old in a.compare:
            name = old.name
            if name not in fps:
                print(f"  {name}: not one of {sorted(fps)}; skipped")
                continue
            match = same(fps[name], fingerprint(old))
            ok &= match
            print(f"  {name}: {'matches' if match else 'DIFFERS FROM'} the chapter's file")
    else:
        for name, fp in fps.items():
            want = lock.get("inputs", {}).get(name)
            if want is None:
                print(f"  {name}: no fingerprint in the lock file yet")
                ok &= not strict
            elif same(fp, want):
                print(f"  {name}: matches the inputs used in the chapter")
            else:
                print(f"  {name}: DIFFERS from the inputs used in the chapter")
                ok = False

    if a.write_lock:
        if not ok:
            print("Lock file not written: fix the differences above first.")
            return 1
        if not a.compare:
            print("  warning: writing the lock without --compare, so nothing was checked "
                  "against the chapter's original files")
        new = {
            "note": "Written by tools/fetch_inputs.py --write-lock. Do not edit by hand.",
            "sources": {n: {"url": SOURCES[n]["url"], "sha256": file_sha256(p)} for n, p in src.items()},
            "inputs": {**lock.get("inputs", {}), **fps},
        }
        LOCK.write_text(json.dumps(new, indent=2) + "\n")
        print(f"Wrote {LOCK.relative_to(ROOT).as_posix()}")

    print("Done." if ok else "Finished with differences (see above).")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
