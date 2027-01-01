"""Paired grouped comparison of a staged photo model with the deployed full2 run."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/review/full2'


def split_predictions(folder, n):
    pred = np.full(n, np.nan)
    groups = np.full(n, -1)
    fold_rmse = []
    truth = pd.read_csv(ROOT / 'data/petfinder-pawpularity-score/train.csv').Pawpularity.to_numpy()
    for fold in range(5):
        data = np.load(folder / f'split_{fold}.npz')
        ix = data['idx']
        pred[ix] = data['pred'][:, 0] * 100
        groups[ix] = data['groups']
        fold_rmse.append(float(np.sqrt(mean_squared_error(truth[ix], pred[ix]))))
    assert np.isfinite(pred).all() and (groups >= 0).all()
    return pred, groups, fold_rmse


def main():
    challenger = (ROOT / sys.argv[1]).resolve()
    y = pd.read_csv(ROOT / 'data/petfinder-pawpularity-score/train.csv').Pawpularity.to_numpy()
    base, groups, base_folds = split_predictions(BASE, len(y))
    trial, trial_groups, trial_folds = split_predictions(challenger, len(y))
    assert np.array_equal(groups, trial_groups)
    rng = np.random.default_rng(20261218)
    owners = np.unique(groups)
    draws = []
    for _ in range(1000):
        selected = rng.choice(owners, len(owners), replace=True)
        counts = pd.Series(selected).value_counts()
        weights = pd.Series(groups).map(counts).fillna(0).to_numpy()
        draws.append(np.sqrt(np.average((trial - y) ** 2, weights=weights)) -
                     np.sqrt(np.average((base - y) ** 2, weights=weights)))
    base_rmse = float(np.sqrt(mean_squared_error(y, base)))
    trial_rmse = float(np.sqrt(mean_squared_error(y, trial)))
    report = {'base_rmse': base_rmse, 'challenger_rmse': trial_rmse,
              'rmse_difference': trial_rmse - base_rmse,
              'rmse_difference_interval_95': np.percentile(draws, [2.5, 97.5]).tolist(),
              'base_fold_rmse': base_folds, 'challenger_fold_rmse': trial_folds,
              'onnx_bytes': (challenger / 'models/photo_model.onnx').stat().st_size}
    source = pd.read_csv(ROOT / 'data/petfinder-adoption-prediction/train/train.csv')
    dev, _ = next(GroupShuffleSplit(1, test_size=.15, random_state=20270228)
                  .split(source, groups=source.RescuerID))
    risk_y = (source.iloc[dev].AdoptionSpeed >= 3).astype(int).to_numpy()
    for label, folder in [('base', BASE), ('challenger', challenger)]:
        risk = np.load(folder / 'photo_risk.npz')
        report[label + '_photo_risk_auc'] = roc_auc_score(risk_y, risk['with_photo'])
        report[label + '_photo_risk_brier'] = brier_score_loss(risk_y, risk['with_photo'])
    old = np.load(BASE / 'photo_risk.npz')['with_photo']
    new = np.load(challenger / 'photo_risk.npz')['with_photo']
    risk_groups = source.iloc[dev].RescuerID.astype(str).to_numpy()
    owners = np.unique(risk_groups)
    risk_draws = []
    for _ in range(1000):
        selected = rng.choice(owners, len(owners), replace=True)
        counts = pd.Series(selected).value_counts()
        weights = pd.Series(risk_groups).map(counts).fillna(0).to_numpy()
        risk_draws.append(roc_auc_score(risk_y, new, sample_weight=weights) -
                          roc_auc_score(risk_y, old, sample_weight=weights))
    report['photo_risk_auc_gain_interval_95'] = np.percentile(risk_draws, [2.5, 97.5]).tolist()
    report['passes_rmse_gate'] = bool(report['rmse_difference'] <= -.3 and
                                      report['rmse_difference_interval_95'][1] < 0)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
