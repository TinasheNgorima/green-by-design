"""Check that the repository is portable and holds no data, before every release.

    python tools/check_portability.py          # exit code 1 if anything needs fixing

Checks
  1. No data files. In a git repository this covers every file that is tracked, staged, or
     new and not ignored (so it would be picked up by the next `git add .`); outside git,
     every file in the folder. A data file is:
       - anything under data/ except README.md, .gitkeep and inputs.lock.json
       - anything with a data extension (.npz, .npy, .zarr, .gz, .parquet, .h5, .pkl, ...)
       - a known source file name (fred_md.csv, 2026-03-md.csv, sc_mean.csv, *geneExp*, ...)
       - an MLflow tracking database (mlflow.db) or mlruns/ folder
     Summary CSVs under results/ are allowed.
  2. .gitignore covers data/inputs/, *.npz, mlflow.db and mlruns/.
  3. No machine-specific paths in text files: drive letters (C:\\ or C:/), user folders
     (/Users/..., /home/..., \\Users\\...), your user name, Desktop, OneDrive. Results and
     provenance files are scanned too, since they often record where a file was read from.
  4. Every path in configs/*.yaml is relative. Paths under data/ must point to data/inputs/
     or data/processed/ (made by tools/fetch_inputs.py and the scripts, so they need not exist);
     any other path must exist in the repository.
  5. No file over 50 MB (GitHub warns at 50 MB and refuses 100 MB).
"""
from __future__ import annotations

import fnmatch
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".venv", "venv", "env", ".pytest_cache", ".dvc"}
TEXT_EXT = {".py", ".yaml", ".yml", ".json", ".jsonl", ".csv", ".md", ".txt", ".cfg", ".toml",
            ".ini", ".ps1", ".bat", ".sh", ".cff", ".tex", ".ipynb", ".dvc", ".lock"}
MAX_MB = 50

# ---- what counts as data -------------------------------------------------- #
DATA_DIR_ALLOWED = {"data/README.md", "data/.gitkeep", "data/inputs.lock.json",
                    "data/inputs/.gitkeep", "data/inputs/README.md"}
DATA_EXT = {".npz", ".npy", ".zarr", ".gz", ".bz2", ".xz", ".zip", ".7z", ".tar", ".parquet",
            ".feather", ".h5", ".hdf5", ".pkl", ".pickle", ".joblib", ".rds", ".rdata",
            ".xena", ".tsv", ".arff", ".db", ".sqlite", ".sqlite3"}
DATA_NAMES = ["fred_md*.csv", "*-md.csv", "current.csv", "sc_mean.csv", "sc_min.csv", "sc_max.csv",
              "train.csv", "unique_m.csv", "*geneexp*", "*tcga*.csv", "*pancan*",
              "superconductivity*.csv"]
DATA_DIRS = {"mlruns", "mlartifacts"}                  # any file inside these folders
REQUIRED_IGNORES = ["data/inputs/", "*.npz", "mlflow.db", "mlruns/"]

# ---- machine paths -------------------------------------------------------- #
PATTERNS = [
    (re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"), "Windows drive path"),
    (re.compile(r"[\\/]Users[\\/][^\\/\s\"']+", re.I), "user folder"),
    (re.compile(r"/home/[^/\s\"']+"), "user folder"),
    (re.compile(r"tngorima", re.I), "user name"),
    (re.compile(r"[\\/]Desktop[\\/]", re.I), "Desktop folder"),
    (re.compile(r"OneDrive", re.I), "OneDrive folder"),
]
ALLOW = [re.compile(r"https?://\S+"), re.compile(r"sqlite:///[^/]")]
PATH_KEYS = {"path", "data_path", "labels_path", "checksums_json", "processed_dir", "out", "dir"}


# --------------------------------------------------------------------------- #
def git_files() -> list[str] | None:
    """Tracked + staged + untracked-but-not-ignored files, or None if not a git repo."""
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted({f for f in out.decode("utf-8", "replace").split("\0") if f and (ROOT / f).is_file()})


def all_files() -> list[str]:
    files = git_files()
    if files is None:
        files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                 if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)]
    self_rel = SELF.relative_to(ROOT).as_posix()
    return [f for f in files if f != self_rel]


def is_data(rel: str) -> str | None:
    p = PurePosixPath(rel)
    name = p.name.lower()
    if name == "mlflow.db" or set(p.parts[:-1]) & DATA_DIRS:
        return "MLflow tracking store"
    if any(part.endswith(".zarr") for part in p.parts):
        return "Zarr store"
    if p.parts[0] == "data" and rel not in DATA_DIR_ALLOWED:
        return "file under data/"
    if p.parts[0] == "results" and p.suffix.lower() in {".csv", ".json", ".jsonl", ".md"}:
        return None                                        # summary results are allowed
    if any(fnmatch.fnmatch(name, pat) for pat in DATA_NAMES):
        return "source data file name"
    if p.suffix.lower() in DATA_EXT:
        return f"data file ({p.suffix})"
    return None


def check_data(files, problems):
    for rel in files:
        why = is_data(rel)
        if why:
            problems.append(f"{rel}: {why}; must not be committed")


def check_gitignore(problems):
    gi = ROOT / ".gitignore"
    lines = {l.strip() for l in gi.read_text(encoding="utf-8").splitlines()} if gi.is_file() else set()
    for pat in REQUIRED_IGNORES:
        if pat not in lines and pat.rstrip("/") not in lines:
            problems.append(f".gitignore: missing '{pat}'")


def check_paths_in_text(files, problems):
    for rel in files:
        p = ROOT / rel
        if p.suffix.lower() not in TEXT_EXT or is_data(rel):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            clean = line
            for a in ALLOW:
                clean = a.sub(" ", clean)
            for rx, what in PATTERNS:
                if rx.search(clean):
                    problems.append(f"{rel}:{i}: {what}: {line.strip()[:110]}")
                    break


def walk_yaml(node, trail=""):
    if isinstance(node, dict):
        for k, v in node.items():
            t = f"{trail}.{k}" if trail else str(k)
            if k in PATH_KEYS and isinstance(v, str):
                yield t, v
            else:
                yield from walk_yaml(v, t)


def check_configs(problems):
    for cfg in sorted((ROOT / "configs").glob("*.y*ml")):
        rel_cfg = cfg.relative_to(ROOT).as_posix()
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        for key, val in walk_yaml(doc):
            v = val.replace("\\", "/")
            if Path(val).is_absolute() or re.match(r"^[A-Za-z]:", val) or v.startswith("~"):
                problems.append(f"{rel_cfg}: {key} is absolute: {val}")
            elif v.startswith("data/"):
                if not v.startswith(("data/inputs", "data/processed")):
                    problems.append(f"{rel_cfg}: {key} should be under data/inputs/ or data/processed/: {val}")
            elif key.endswith(("processed_dir", ".out", ".dir")):
                continue
            elif not (ROOT / v).exists():
                problems.append(f"{rel_cfg}: {key} not found in repo: {val}")


def check_sizes(files, problems):
    for rel in files:
        mb = (ROOT / rel).stat().st_size / 2**20
        if mb > MAX_MB:
            problems.append(f"{rel}: {mb:.0f} MB (over {MAX_MB} MB)")


def main() -> int:
    files = all_files()
    in_git = git_files() is not None
    problems: list[str] = []
    check_data(files, problems)
    check_gitignore(problems)
    check_paths_in_text(files, problems)
    check_configs(problems)
    check_sizes(files, problems)
    scope = "files git would commit" if in_git else "all files (not a git repository yet)"
    if problems:
        print(f"{len(problems)} problem(s) in {scope}:")
        print("\n".join(f"  {s}" for s in problems))
        return 1
    print(f"OK ({len(files)} {scope}): no data files, no machine paths, "
          f"config paths relative, no oversized files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
