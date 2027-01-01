"""Gate for the frozen PE-Core photo risk, scored from the browser file itself. Rules fixed before the run.

  Features come from data/review/encoders/pe.onnx on every first photo, with the app's resize. The head is the
  one in tools/screen_encoders.py (fitted on listings with a photo; no photo means no shift).
  Passes only if all hold on the 12,760 development rows:
    ROC-AUC at least 0.005 above the shipped photo predictions, with the 99% interval (1,000 rescuer
    bootstraps) above zero; expected calibration error (the notebook's measure) at most 0.015.
  A second check repeats the fit on the other rescuer split saved by tools/confirm_splits.py. No shipped-model
  photo predictions exist there, so it compares with the profile alone and must have its interval above zero.
  PE-Core was chosen among four encoders on these rows, which have been reused many times. The rescuer
  holdout is not read.

Usage: python tools/gate_encoder.py
"""
import json

import numpy as np
import onnxruntime as ort
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from export_encoder import TARGET
from screen_distil import expected_calibration_error
from screen_encoders import OUT, join, pixels_of
from verify_run import DATA, development_rows


def features(rows, have, pixels, target=TARGET, directory=OUT):
    path = directory / 'pe_browser.npy'
    part = directory / 'pe_browser.part.npz'  # progress, so a stopped run carries on
    if path.exists():
        return np.load(path)
    done, out = 0, np.zeros((len(have), 768), 'float32')
    if part.exists():
        saved = np.load(part)
        done, out = int(saved['done']), saved['out']
    session = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    for i in range(done, len(have)):
        out[i] = session.run(None, {'pixels': pixels[i:i + 1].astype('float32')})[0][0]
        if (i + 1) % 1000 == 0:
            np.savez(part, done=i + 1, out=out)
            print(i + 1, 'photos', flush=True)
    full = np.zeros((len(rows), 768), 'float32')
    full[have] = out
    np.save(path, full)
    part.unlink(missing_ok=True)
    return full


def main(target=TARGET, directory=OUT):
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    have, pixels = pixels_of(rows)
    x = features(rows, have, pixels, target, directory)
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    rng = np.random.default_rng(1224)
    weights = [np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
               for _ in range(1000)]

    def compare(new, old):
        draws = [roc_auc_score(y, new, sample_weight=w) - roc_auc_score(y, old, sample_weight=w) for w in weights]
        return dict(old=roc_auc_score(y, old), new=roc_auc_score(y, new),
                    gain=roc_auc_score(y, new) - roc_auc_score(y, old),
                    interval_99=np.quantile(draws, [0.005, 0.995]).tolist(),
                    ece=expected_calibration_error(new, y))

    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        profile, shipped = saved['profile'], saved['with_photo']
        shipped = np.where(rows.PhotoAmt.to_numpy() > 0, shipped, profile)
    folds = list(GroupKFold(5).split(rows, y, rows.RescuerID))
    main_split = compare(join(x, rows, y, np.log(profile / (1 - profile)), folds), shipped)
    with np.load(DATA / 'review/confirm/splits.npz') as saved:
        assert (saved['pet_id'].astype(str) == rows.PetID.to_numpy(str)).all()
        other_profile, fold = saved['profile'], saved['adopt_fold']
    other_folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5)]
    other = compare(join(x, rows, y, np.log(other_profile / (1 - other_profile)), other_folds), other_profile)
    passes = bool(main_split['gain'] >= 0.005 and main_split['interval_99'][0] > 0 and main_split['ece'] <= 0.015
                  and other['interval_99'][0] > 0)
    result = dict(shipped_split=main_split, other_split_vs_profile=other, passes=passes)
    (directory / 'gate.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
