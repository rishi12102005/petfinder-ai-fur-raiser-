"""Acquire only public VizWiz quality/object annotations for a pet-subset feasibility audit."""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "vizwiz_quality_metadata_v1"
SOURCES = {
    "classification_categories.json": "https://storage.googleapis.com/vw-c/annotations.json",
    "classification_ground_truth.json": "https://vizwiz.cs.colorado.edu/VizWiz_all_answers/classification_gt.json",
    "quality_vote_table.csv": "https://vizwiz.cs.colorado.edu/VizWiz_all_answers/VizWiz_quality_issues_train_val_test.csv",
    "quality_annotations.zip": "https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    records = {}
    for name, url in SOURCES.items():
        path = OUT / name
        request = urllib.request.Request(url, headers={"User-Agent": "AI-Fur-Good-competition-research/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as target:
            expected = int(response.headers.get("Content-Length", "0"))
            size = 0
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                size += len(chunk)
        if expected and size != expected:
            raise IOError(f"Incomplete {name}: got {size}, expected {expected}")
        records[name] = {"url": url, "bytes": size, "sha256": sha256(path)}
        print(json.dumps({"downloaded": name, "bytes": size}), flush=True)
    extracted = OUT / "quality_annotations"
    extracted.mkdir()
    with zipfile.ZipFile(OUT / "quality_annotations.zip") as archive:
        for item in archive.infolist():
            p = Path(item.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"Unsafe ZIP entry: {item.filename}")
        archive.extractall(extracted)
    (OUT / "acquisition_manifest.json").write_text(json.dumps({
        "dataset": "VizWiz Quality Issues and Classification metadata",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "records": records,
        "scope": "Metadata/annotations only; no VizWiz images downloaded.",
        "license_review": {
            "classification_page": "official VizWiz Classification page states CC BY 4.0",
            "quality_issues_page": "page publicly exposes annotations but does not display a specific data license",
            "use_gate": "Do not use the quality annotations for training or redistribution until the data owner clarifies license scope; use this copy only for feasibility audit.",
        },
        "privacy_note": "Do not download or redistribute photos for this exploratory audit; source images may contain sensitive personal scenes.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved annotations-only feasibility bundle at {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
