"""Check whether distributional prediction transfers to a single frozen photo encoder."""
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from tools.paw_distribution import REVIEW, score


def fit(x, y, teacher, reg):
    cuts = np.arange(5, 100, 5)
    truth = (y[:, None] >= cuts).astype(float)
    target = .45 * truth + .55 * expit((teacher[:, None]-cuts)/9)
    def obj(flat):
        w = flat.reshape(x.shape[1]+1, -1)
        z = x @ w[:-1] + .05*w[-1]
        loss = (np.logaddexp(0, z)-target*z).sum() + .5*reg*(w[:-1]**2).sum()
        err = expit(z)-target
        grad = np.vstack([x.T @ err + reg*w[:-1], .05*err.sum(0)])
        return loss, grad.ravel()
    res = minimize(obj, np.zeros((x.shape[1]+1)*len(cuts)), jac=True,
                   method="L-BFGS-B", options={"maxiter":1800})
    if not res.success:
        raise ValueError(res.message)
    weights = res.x.reshape(x.shape[1]+1, -1)
    weights[-1] *= .05
    return weights


def predict(x, w):
    return 2.5 + 5 * expit(x @ w[:-1] + w[-1]).sum(1)


def main():
    root = REVIEW/"paw_gold_push"
    out = REVIEW/"paw_distribution"
    out.mkdir(exist_ok=True)
    with np.load(root/"unified_browser_gold_student/paw_gold_student_1view_embs.npz") as z:
        x = z["emb"].astype(float)
        cut, n = int(z["n_train"]), int(z["n_train"]+z["n_val"])
    with np.load(root/"master_gold_paw_oofs.npz") as z:
        y, teacher, test = z["y_cv"], z["oof_meta_ridge"], z["y_te"]
    assert n == len(y) and len(x) == n + len(test)
    val = {}
    for reg in (.2, 1., 5., 20.):
        w = fit(x[:cut], y[:cut], teacher[:cut], reg)
        val[reg] = float(np.sqrt(np.mean((predict(x[cut:n], w) - y[cut:])**2)))
    best = min(val, key=val.get)
    w = fit(x[:n], y, teacher, best).astype("f")
    config = json.loads(next((REVIEW/"best_model_2026-12-29_gold_apache2").rglob("photo_model.json")).read_text(encoding="utf8"))
    h = config["pecore_heads"]
    orig = 100 * expit(x[n:] @ h["weights"][0]+h["biases"][0])
    p = predict(x[n:], w)
    np.savez_compressed(out/"compact.npz", w=w, p=p, orig=orig)
    report = dict(validation=val, selected=best, original=score(test, orig, orig),
                  candidate=score(test, p, p))
    (out/"compact.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
