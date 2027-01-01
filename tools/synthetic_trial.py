"""Private experiments only. Never export these rows to the app or pilot."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score, brier_score_loss, f1_score)
from threadpoolctl import threadpool_limits
from tools.day7_engagement import design
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def metrics(y, p):
    h = p >= .5
    return dict(auc=roc_auc_score(y, p), accuracy=accuracy_score(y, h),
                precision=precision_score(y, h), recall=recall_score(y, h),
                f1=f1_score(y, h), brier=brier_score_loss(y, p))


def augment(d, rng):
    # Swap media counts between training profiles within a target and life stage.
    s = d.copy()
    cols = ["PhotoAmt", "VideoAmt"]
    for ids in d.groupby(["Type", "target", pd.cut(d.Age, [-1, 6, 24, 96, np.inf])],
                         observed=True).groups.values():
        s.loc[ids, cols] = d.loc[rng.permutation(ids), cols].to_numpy()
    changed = s[cols].ne(d[cols]).any(axis=1)
    return s.loc[changed]


def real(out):
    a = np.load("data/review/v9/routes/oof.npz")
    d = pd.read_csv("data/petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[a["pet"]]
    y = d.AdoptionSpeed.ge(3).astype(int)
    x = d.drop(columns=["Name", "Description", "RescuerID", "AdoptionSpeed"])
    pred = {"v9": a["gallery_gallery"], "profile": np.zeros(len(y)),
            "augmented": np.zeros(len(y))}
    counts = []
    for fold in np.unique(a["folds"]):
        test = a["folds"] == fold
        assert not set(d.RescuerID[test]).intersection(d.RescuerID[~test])
        train = x[~test].assign(target=y[~test])
        extra = augment(train, np.random.default_rng(29 + int(fold)))
        counts.append(len(extra))
        for name, data in [("profile", train), ("augmented", pd.concat([train, extra]))]:
            clf = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                early_stopping=False, random_state=29)
            clf.fit(data[x.columns], data.target)
            pred[name][test] = clf.predict_proba(x[test])[:, 1]
    for name in ("profile", "augmented"):
        pred["blend_" + name] = .9 * pred["v9"] + .1 * pred[name]
    np.savez_compressed(out / "real_oof.npz", pet=a["pet"], folds=a["folds"], y=y, **pred)
    return dict(synthetic_rows_per_fold=counts, scores={k: metrics(y, v) for k, v in pred.items()})


def simulate(seed, strength):
    # A latent demand factor drives activity and, by assumption, placement.
    rng = np.random.default_rng(seed)
    n = 8000
    score = expit(rng.normal(.65, .8, n))
    demand = rng.normal(size=n)
    shown = rng.poisson(rng.lognormal(5, .8, n))
    visits = rng.binomial(shown, expit(-2 + .6 * demand))
    visitors = rng.binomial(visits, .8)
    inquiries = rng.binomial(visitors, expit(-2.5 + .6 * demand))
    replies = rng.binomial(inquiries, .75)
    y = rng.binomial(1, expit(logit(score) - strength * demand))
    return pd.DataFrame(dict(score=score, impression=shown, visit=visits,
                             unique_visitors=visitors, inquiry=inquiries, reply=replies, y=y))


def scenarios(out):
    rows = []
    for seed in range(10):
        for strength in (0, .5, 1, 2):
            d = simulate(seed, strength)
            if seed == 0:
                d.to_csv(out / f"simulated_only_{strength}.csv", index=False)
            x = design(d.to_dict("records"))
            for k in (1, x.shape[1]):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
                model.fit(x[:6000, :k], d.y[:6000])
                p = model.predict_proba(x[6000:, :k])[:, 1]
                rows.append(dict(seed=seed, strength=strength, features=k, **metrics(d.y[6000:], p)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "simulation_runs.csv", index=False)
    return frame.drop(columns="seed").groupby(["strength", "features"]).mean().reset_index().to_dict("records")


if __name__ == "__main__":
    out = Path("data/review/synthetic_trial")
    out.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        report = dict(real=real(out), simulated_only=scenarios(out))
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    for r in [*report["real"]["scores"].values(), *report["simulated_only"]]:
        print(*(round(v, 5) for v in r.values()))
