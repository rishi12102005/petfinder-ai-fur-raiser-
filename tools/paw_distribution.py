"""Photo-only distributional stacking screen. The reused test split is exploratory."""
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from tools.verify_gold_scores import DATA, REVIEW


def design(x):
    mean = x.mean(1)
    spread = x.std(1)
    return np.column_stack([x, mean, spread, mean * spread, mean**2,
                            np.maximum(0, mean[:, None] - [20, 35, 50, 65])])


def predict(bundle, x):
    z = design(x)
    probs = np.column_stack([m.predict_proba(z)[:, 1] for m in bundle["thresholds"]])
    # Sum the estimated survival curve, using five-point bins.
    expectation = 2.5 + 5 * probs.sum(1)
    ridge = bundle["ridge"].predict(z)
    return np.clip(.5 * expectation + .5 * ridge, 1, 100), probs[:, 13]


def score(y, p, tail):
    err = p - y
    return dict(rmse=np.sqrt(np.mean(err**2)), mae=np.mean(abs(err)),
                spearman=spearmanr(y, p).statistic, high_ap=average_precision_score(y >= 70, tail),
                high_rmse=np.sqrt(np.mean(err[y >= 70]**2)), low_rmse=np.sqrt(np.mean(err[y < 70]**2)),
                bias=err.mean(), high_bias=err[y >= 70].mean())


def main():
    folder = REVIEW / "paw_gold_push"
    out = REVIEW / "paw_distribution"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "petfinder-pawpularity-score/train.csv").set_index("Id")
    assert df.index.is_unique
    parts = []
    for split in ("val", "test"):
        with np.load(REVIEW / f"verified_photo_tips_v2/{split}_predictions.npz") as s:
            parts.append([str(i).removeprefix("paw_") for i in s["sample_id"][s["source"] == "pawpularity"]])
    val, test = parts
    used = set(val + test)
    ids = [i for i in df.index if i not in used] + val + test
    assert len(ids) == len(set(ids)) == len(df)
    with np.load(folder / "master_gold_paw_oofs.npz") as a:
        keys = sorted(k[4:] for k in a.files if k.startswith("oof_") and
                      k[4:] not in ("meta_ridge", "nested_slsqp", "full_slsqp"))
        x, t = [np.column_stack([a[prefix + k] for k in keys]) for prefix in ("oof_", "te_")]
        train, y, ref = a["y_cv"], a["y_te"], a["te_meta_ridge"]
    np.testing.assert_array_equal(df.loc[ids].Pawpularity, np.r_[train, y])
    assert len(y) == len(test) and len(x) == len(train)
    student = np.full(len(df), np.nan)
    groups = np.full(len(df), -1)
    for i in range(5):
        with np.load(REVIEW / f"student_run/split_{i}.npz") as s:
            student[s["idx"]] = s["pred"][:, 0] * 100
            groups[s["idx"]] = s["groups"]
    assert np.isfinite(student).all()
    order = df.index.get_indexer(ids)
    g = groups[order]
    overlap = np.isin(g[len(x):], g[:len(x)])
    z = design(x)
    bundle = dict(keys=keys, ridge=make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(z, train),
                  thresholds=[make_pipeline(StandardScaler(), LogisticRegression(C=.03, max_iter=500))
                              .fit(z, train >= cut) for cut in range(5, 100, 5)])
    joblib.dump(bundle, out / "stack.joblib")
    p, tail = predict(joblib.load(out / "stack.joblib"), t)
    np.testing.assert_allclose(p, predict(bundle, t)[0])
    preds = dict(student_oof=student[order[len(x):]], teacher=ref, distribution=p,
                 blend=.5 * (ref+p))
    report = dict(n=len(y), overlapping_group_rows=int(overlap.sum()), streams=len(keys))
    for k, v in preds.items():
        report[k] = score(y, v, v)
    report["threshold70_ap"] = average_precision_score(y>=70, tail)
    keep = ~overlap
    _, idx = np.unique(g[len(x):][keep], return_inverse=True)
    rng = np.random.default_rng(29)
    size = idx.max()+1
    for k in ("distribution", "blend"):
        deltas = []
        for _ in range(1000):
            w = np.bincount(rng.integers(size, size=size), minlength=size)[idx]
            deltas.append(np.sqrt(np.average((preds[k][keep]-y[keep])**2,weights=w)) -
                          np.sqrt(np.average((ref[keep]-y[keep])**2,weights=w)))
        report[k]["paired_rmse_interval"] = np.percentile(deltas, [2.5,97.5]).tolist()
    report["excluding_overlap"] = {k:score(y[keep], v[keep], v[keep])["rmse"] for k,v in preds.items()}
    np.savez_compressed(out/"predictions.npz", ids=np.array(test), y=y, overlap=overlap, tail=tail, **preds)
    (out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
