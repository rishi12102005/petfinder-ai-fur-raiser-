"""Build a clean, self-contained, publish-ready submission bundle at dist-submission/.

Copies only open-source code, public documentation, exported models, tests, tools,
notebooks, and demo media. Strictly excludes private data/, .venv/, Kaggle/, .git/,
and local caches.
"""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "dist-submission"

ROOT_FILES = (
    ".gitattributes",
    ".gitignore",
    "LICENSE",
    "LICENSE-DOCS",
    "README.md",
    "HANDOFF.md",
    "PROGRESS.md",
    "RESULTS.md",
    "requirements.txt",
)

TREE_DIRS = (
    ".github",
    "app",
    "docs",
    "notebooks",
    "submission",
    "tests",
    "tools",
)


def ignore_patterns(_dir, names):
    return {
        n
        for n in names
        if n in {"__pycache__", ".pytest_cache", ".pytest_tmp", ".ipynb_checkpoints"}
        or n.endswith(".pyc")
        # Copies Kaggle's own page text, so it stays local.
        or n == "KAGGLE_COMPETITION_FULL.md"
    }


def main():
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)

    count = 0
    for name in ROOT_FILES:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, DEST / name)
            count += 1

    for folder in TREE_DIRS:
        src_dir = ROOT / folder
        if src_dir.exists():
            shutil.copytree(src_dir, DEST / folder, ignore=ignore_patterns)
            count += sum(1 for p in (DEST / folder).rglob("*") if p.is_file())

    # Sanity check: ensure zero private/excluded folders leaked into dist-submission
    for forbidden in ("data", "Kaggle", ".git", ".venv", ".gravitas"):
        assert not (DEST / forbidden).exists(), f"Forbidden path present: {forbidden}"

    print(f"Exported {count} clean files to {DEST}")


if __name__ == "__main__":
    main()
