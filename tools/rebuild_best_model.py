"""Sort BEST_MODEL into what the app ships and what is offline research, and label both honestly.

Usage: python tools/rebuild_best_model.py
The previous folder is copied to data/review/best_model_backup_2026-12-30 first and checked byte for byte.
"""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'BEST_MODEL'
BACKUP = ROOT / 'data/review/best_model_backup_2026-12-30'
# Shipped files are copied from app/models, the only copy the website loads.
SHIPPED = {'adoption_risk_model.json': 'models/adoption_risk_model.json', 'labels.json': 'models/labels.json',
           'photo_model.json': 'models/photo_model.json', 'photo_model.onnx': 'models/photo_model.onnx'}
REPLACED = ('adoption_production.json', 'photo_model.json', 'photo_model.onnx')

README = '''# BEST_MODEL

Private: the research files hold listing and photo identifiers. Do not publish or commit this folder.

## shipped/
What the website runs today. 30-day risk: ROC-AUC 0.694 (profile), 0.712 with the small photo network and
0.719 with the optional closer check, on 12,760 rescuer-grouped development listings.

## research/
Offline experiments. None of them is deployed, and none is complete enough to deploy from this folder.

* `adoption_v6_oof_predictions.npz`, `adoption_v7_oof_predictions.npz`: predictions on 10,122 listings
  (ROC-AUC 0.7355 and 0.7357). The final ranking and calibration layers were never saved.
* `tabular_corrected_1..4.cbm`: the four tabular fold models only.
* `adoption_metrics.json`: the figures for those predictions. It does not describe `shipped/`.
* `paw_*`: kernel photo-popularity study. RMSE 17.55 on 797 photos and 15.54 on 2,644 come from different
  test sets, so the gap between them is not a gain.

Compare adoption models only through `python tools/canonical_metrics.py` (same rows, target and folds).
On the same 10,122 rows the V9 gallery model scores 0.7376, above V7.
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (HOME / 'shipped').exists():
        raise SystemExit('BEST_MODEL has already been rebuilt')
    old = [p for p in sorted(HOME.iterdir()) if p.is_file()]
    BACKUP.mkdir(parents=True, exist_ok=False)
    for path in old:
        shutil.copy2(path, BACKUP / path.name)
        assert sha(path) == sha(BACKUP / path.name), path.name
    for name in REPLACED:
        source = ROOT / 'app/models' / ('adoption_risk_model.json' if name == 'adoption_production.json' else name)
        assert sha(HOME / name) == sha(source), f'{name} differs from the shipped file: not removing it'
        (HOME / name).unlink()
    (HOME / 'MANIFEST.json').unlink()
    research = HOME / 'research'
    research.mkdir()
    for path in sorted(HOME.iterdir()):
        if path.is_file():
            path.rename(research / path.name)
    (HOME / 'shipped').mkdir()
    for name, source in SHIPPED.items():
        shutil.copy2(ROOT / 'app' / source, HOME / 'shipped' / name)
    (HOME / 'README.md').write_text(README, encoding='utf-8', newline='\n')
    files = {p.relative_to(HOME).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(HOME.rglob('*')) if p.is_file()}
    (HOME / 'MANIFEST.json').write_text(json.dumps(dict(
        status='shipped/ is live in app/models; research/ is offline and not deployed', backup=BACKUP.relative_to(ROOT).as_posix(),
        files=files), indent=2), encoding='utf-8', newline='\n')
    print(f'{len(files)} files; backup of {len(old)} in {BACKUP.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
