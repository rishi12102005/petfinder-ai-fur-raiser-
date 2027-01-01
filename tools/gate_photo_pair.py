"""Decide whether two averaged photo networks, or one network that imitates them, replace today's photo model.

These rules were committed before any network was trained on the new splits. Every arm goes through the same code:
the photo-risk term is refitted here from saved shifts, and tip cut-offs are chosen on the other folds.

    pair      passes if the 95% interval of its RMSE change lies below zero, its photo-risk ROC-AUC is not more than
              0.003 worse (lower bound), and all REQUIRED_TIPS are at least 0.80 precise without losing over 0.03
              recall against today's recipe under the same cut-off rule
    student   passes on the same rules if its RMSE is also within 0.05 of the pair's
    decision  student if it passes, otherwise pair if it passes, otherwise today's model
A tip outside REQUIRED_TIPS is shown only if it reaches 0.80 precision; otherwise it is switched off.

Usage: python tools/gate_photo_pair.py            new splits, data/review/confirm
       python tools/gate_photo_pair.py --replay   the screen that suggested the pair, to check this code
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from gate_photo_arm import FLAGS, RISK_MARGIN, ROOT, TIP_PRECISION, core4_ap, group_weights

REQUIRED_TIPS = ["Collage", "Info", "Occlusion", "Near", "Eyes"]
OPTIONAL_TIPS = ["Face", "Blur"]
BAD_VALUE = {"Eyes": 0, "Face": 0, "Near": 0, "Occlusion": 1, "Collage": 1, "Info": 1, "Blur": 1}
CUT_OFF_AIM = 0.82
RECALL_LOSS = 0.03
STUDENT_RMSE_GAP = 0.05


def load_arm(folder, n):
    pred, fold, groups = np.full((n, 13), np.nan), np.full(n, -1), np.full(n, -1)
    for i in range(5):
        part = np.load(folder / f"split_{i}.npz")
        pred[part["idx"]], fold[part["idx"]], groups[part["idx"]] = part["pred"], i, part["groups"]
    assert np.isfinite(pred).all() and (fold >= 0).all()
    return {"pred": pred, "fold": fold, "groups": groups, "shift": np.load(folder / "photo_risk.npz")["shift"]}


def average(a, b):
    assert np.array_equal(a["fold"], b["fold"]) and np.array_equal(a["groups"], b["groups"])
    return {**a, "pred": (a["pred"] + b["pred"]) / 2, "shift": (a["shift"] + b["shift"]) / 2}


def risk_with_photo(profile, shift, fold, y):
    """The notebook's two-number model: profile logit and clipped photo shift."""
    low, high = np.percentile(shift[shift != 0], [1, 99])
    X = np.column_stack([np.log(profile / (1 - profile)), np.clip(shift, low, high)])
    out = np.zeros(len(y))
    for i in np.unique(fold):
        tr, va = fold != i, fold == i
        out[va] = LogisticRegression(C=1e6).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return out


def tip_table(pred, flags, fold):
    table = {}
    for name in REQUIRED_TIPS + OPTIONAL_TIPS:
        p = pred[:, 1 + FLAGS.index(name)]
        truth = flags[name].to_numpy() == BAD_VALUE[name]
        p = p if BAD_VALUE[name] else 1 - p
        warned = np.zeros(len(p), bool)
        for i in np.unique(fold):
            tr, va = fold != i, fold == i
            precision, recall, cut = precision_recall_curve(truth[tr], p[tr])
            usable = np.flatnonzero(precision[:-1] >= CUT_OFF_AIM)
            if len(usable):
                warned[va] = p[va] >= cut[usable[np.argmax(recall[usable])]]
        table[name] = {"precision": float(truth[warned].mean()) if warned.any() else 0.0, "recall": float(warned[truth].mean())}
        table[name]["shown"] = table[name]["precision"] >= TIP_PRECISION
    return table


def interval(draws):
    return np.percentile(draws, [2.5, 97.5]).round(5).tolist()


def judge(arms, profile, adopt_fold, y_risk, rescuers, paw):
    """Report for every arm against arms['today']."""
    y = paw["Pawpularity"].to_numpy(float)
    rmse = lambda p, w=None: float(np.sqrt(np.average((np.clip(p[:, 0] * 100, 1, 100) - y) ** 2, weights=w)))
    risk = {k: risk_with_photo(profile, a["shift"], adopt_fold, y_risk) for k, a in arms.items()}
    today, report = arms["today"], {"profile_auc": roc_auc_score(y_risk, profile)}
    for name, arm in arms.items():
        assert np.array_equal(arm["fold"], today["fold"]) and np.array_equal(arm["groups"], today["groups"])
        tips = tip_table(arm["pred"], paw, arm["fold"])
        report[name] = {"rmse": rmse(arm["pred"]), "spearman": spearmanr(y, arm["pred"][:, 0]).statistic,
                        "photo_risk_auc": roc_auc_score(y_risk, risk[name]), "core4_ap": core4_ap(paw, arm["pred"]), "tips": tips}
        if name == "today":
            continue
        d_rmse = [rmse(arm["pred"], w) - rmse(today["pred"], w) for w in group_weights(today["groups"])]
        d_risk = [roc_auc_score(y_risk, risk[name], sample_weight=w) - roc_auc_score(y_risk, risk["today"], sample_weight=w)
                  for w in group_weights(rescuers)]
        old = report["today"]["tips"]
        rules = {
            "rmse_interval_below_zero": interval(d_rmse)[1] < 0,
            "photo_risk_not_worse": interval(d_risk)[0] > RISK_MARGIN,
            "required_tips_precise": all(tips[t]["precision"] >= TIP_PRECISION for t in REQUIRED_TIPS),
            "required_tips_keep_recall": all(tips[t]["recall"] >= old[t]["recall"] - RECALL_LOSS for t in REQUIRED_TIPS),
        }
        if name == "student":
            rules["close_to_pair"] = report[name]["rmse"] <= report["pair"]["rmse"] + STUDENT_RMSE_GAP
        report[name].update(rmse_interval=interval(d_rmse), photo_risk_interval=interval(d_risk), rules=rules, passes=all(rules.values()))
    report["decision"] = next((k for k in ("student", "pair") if report.get(k, {}).get("passes")), "today")
    return report


def main():
    paw = pd.read_csv(ROOT / "data/petfinder-pawpularity-score/train.csv")
    source = pd.read_csv(ROOT / "data/petfinder-adoption-prediction/train/train.csv")
    dev, _ = next(GroupShuffleSplit(1, test_size=0.15, random_state=20270228).split(source, groups=source.RescuerID))
    dev = source.iloc[dev]
    y_risk, rescuers = (dev.AdoptionSpeed >= 3).to_numpy(int), dev.RescuerID.astype(str).to_numpy()
    if "--replay" in sys.argv:
        from sklearn.model_selection import GroupKFold
        folders = {"today": ROOT / "data/review/final_v5", "v4": ROOT / "data/review/unified_v4/no_external"}
        profile, adopt_fold = np.load(folders["today"] / "photo_risk.npz")["profile"], np.zeros(len(dev), int)
        for i, (_, va) in enumerate(GroupKFold(5).split(dev, y_risk, rescuers)):
            adopt_fold[va] = i
    else:
        base = ROOT / "data/review/confirm"
        folders = {k: base / k for k in ("today", "v4", "student") if (base / k / "photo_risk.npz").exists()}
        saved = np.load(base / "splits.npz")
        assert np.array_equal(saved["pet_id"], dev.PetID.astype(str).to_numpy(str))
        profile, adopt_fold = saved["profile"], saved["adopt_fold"]
    arms = {k: load_arm(f, len(paw)) for k, f in folders.items()}
    if "--replay" not in sys.argv:
        assert all(np.array_equal(a["fold"], saved["paw_fold"]) for a in arms.values())
    pair = average(arms["today"], arms["v4"])
    arms = {"today": arms["today"], "pair": pair, **({"student": arms["student"]} if "student" in arms else {})}
    text = json.dumps(judge(arms, profile, adopt_fold, y_risk, rescuers, paw), indent=2, default=lambda v: v.item())
    if "--replay" not in sys.argv:
        (ROOT / "data/review/confirm/gate.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
