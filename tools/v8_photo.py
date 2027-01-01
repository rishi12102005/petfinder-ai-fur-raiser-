"""Gradual unfreezing of PE-Core from its fitted frozen head. Protocol: docs/V8_PHOTO.md.

python tools/v8_photo.py --check    # baseline and head agreement
python tools/v8_photo.py --time     # seconds and memory, no scores
python tools/v8_photo.py            # three seeds, five folds, resumes
"""
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

import finetune_encoder as old
from ceiling_test import linear
from screen_encoders import CS, OUT, encoder, join
from verify_run import DATA, development_rows

RUN = DATA / 'review/v8_photo'
SEEDS, BATCH, STAGES = (0, 1, 2), 64, (2, 4, 6)
TOP_LR, DECAY, HEAD_LR = 1e-5, .7, 1e-4


def stage0(features, y, speed, rescuers, tr):
    """Risk and five-category heads on standardised frozen features, as raw network weights."""
    x, label = features[tr], y[tr]
    inner = list(GroupKFold(4).split(x, label, rescuers[tr]))
    score = {}
    for c in CS:
        oof = np.zeros(len(tr))
        for a, b in inner:
            oof[b] = linear(features, y, tr[a], tr[b], c)
        score[c] = roc_auc_score(label, oof)
    c = max(score, key=score.get)
    scale = StandardScaler().fit(x)
    z = scale.transform(x)
    risk = LogisticRegression(C=c, max_iter=3000).fit(z, label)
    five = LogisticRegression(C=c, max_iter=3000).fit(z, speed[tr])
    assert list(five.classes_) == [0, 1, 2, 3, 4]
    weight = np.vstack([risk.coef_, five.coef_]) / scale.scale_
    bias = np.concatenate([risk.intercept_, five.intercept_]) - weight @ scale.mean_
    return weight.astype('float32'), bias.astype('float32')


class Network(nn.Module):
    def __init__(self, body, weight, bias):
        super().__init__()
        self.body = body
        self.head = nn.Linear(768, 6)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(weight))
            self.head.bias.copy_(torch.from_numpy(bias))

    def forward(self, x):
        return self.head(self.body(x))


def unfreeze(net, depth):
    """Make the last depth blocks trainable and return the optimiser groups."""
    body = net.body
    body.requires_grad_(False)
    final = [m for name, m in body.named_children() if name in ('norm', 'fc_norm', 'attn_pool')]
    groups = [{'params': list(net.head.parameters()), 'lr': HEAD_LR},
              {'params': [p for m in final for p in m.parameters()], 'lr': TOP_LR}]
    for i in range(depth):
        groups.append({'params': list(body.blocks[-1 - i].parameters()), 'lr': TOP_LR * DECAY ** i})
    for group in groups:
        for p in group['params']:
            p.requires_grad_(True)
    return groups


@torch.inference_mode()
def logits(net, pixels, index):
    net.eval()
    out = []
    for i in range(0, len(index), 96):
        with torch.autocast('cuda'):
            batch = torch.from_numpy(np.array(pixels[index[i:i + 96]]))
            out.append(net(old.normalise(batch))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def prefetch(pool, load, plan, ahead=4):
    """Read batches ahead of the GPU without holding a whole epoch in memory."""
    waiting = deque()
    for item in plan:
        waiting.append(pool.submit(load, item))
        if len(waiting) > ahead:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def run(seed, fold, data, tr, va, probe=0):
    """Train one seed and fold. With probe, time that many steps per stage and save nothing."""
    rows, y, speed, features, pixels, owner, first = data
    torch.manual_seed(2027 + 100 * seed + fold)
    rng = np.random.default_rng(2027 + 100 * seed + fold)
    rescuers = rows.RescuerID.to_numpy()
    fit, hold = next(GroupShuffleSplit(1, test_size=.15, random_state=seed).split(tr, groups=rescuers[tr]))
    fit, hold = tr[fit], tr[hold]
    has = first >= 0
    fit, hold, va = fit[has[fit]], hold[has[hold]], va[has[va]]
    net = Network(encoder('pe')[0], *stage0(features, y, speed, rescuers, fit)).cuda()

    photos = np.flatnonzero(np.isin(owner, fit))
    weight = 1 / rows.PhotoAmt.to_numpy()[owner[photos]]
    weight = torch.from_numpy((weight / weight.mean()).astype('float32'))
    target = torch.from_numpy(y.astype('float32'))
    category = torch.from_numpy(speed.astype('int64'))

    def holdout():
        z = logits(net, pixels, first[hold])
        return float(np.mean(np.logaddexp(0, z) - y[hold] * z))

    def scores():
        centre = logits(net, pixels, first[fit]).mean()
        return logits(net, pixels, first[va]) - centre

    if probe:
        best, frozen, history = 0.0, None, []
    else:
        frozen = scores()
        history = [holdout()]
        best = history[0]
    chosen, kept = 0, frozen

    def load(picked):
        return picked, torch.from_numpy(np.array(pixels[photos[picked]]))

    steps = len(photos) // BATCH
    with ThreadPoolExecutor(2) as pool:
        for stage, depth in enumerate(STAGES):
            groups = unfreeze(net, depth)
            opt = torch.optim.AdamW(groups, weight_decay=.05)
            warm = max(1, steps // 10)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: n / warm if n < warm else
                                                      .5 * (1 + math.cos(math.pi * (n - warm) / (steps - warm))))
            scaler = torch.amp.GradScaler()
            order = rng.permutation(len(photos))
            plan = [np.sort(order[k * BATCH:(k + 1) * BATCH]) for k in range(probe or steps)]
            net.train()
            start = time.time()
            for step, (picked, batch) in enumerate(prefetch(pool, load, plan), 1):
                listing = torch.from_numpy(owner[photos[picked]])
                with torch.autocast('cuda'):
                    out = net(old.augment(old.normalise(batch))).float()
                    loss = nn.functional.binary_cross_entropy_with_logits(out[:, 0], target[listing].cuda(),
                                                                          reduction='none')
                    loss = loss + .5 * nn.functional.cross_entropy(out[:, 1:], category[listing].cuda(),
                                                                   reduction='none')
                    loss = (loss * weight[picked].cuda()).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                if not probe and step in (steps // 2, steps):
                    history.append(holdout())
                    if history[-1] < best:
                        best, chosen, kept = history[-1], len(history) - 1, scores()
                    net.train()
            if probe:
                print(f'depth {depth}: {(time.time() - start) / probe:.2f} s per step, {steps} steps per epoch, '
                      f'peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    if probe:
        return
    part = RUN / f'seed{seed}_fold{fold}.part.npz'
    np.savez(part, listing=va, shift=kept, frozen=frozen, chosen=chosen, holdout=history)
    part.replace(RUN / f'seed{seed}_fold{fold}.npz')
    print(time.strftime('%T'), f'seed {seed} fold {fold} saved, checkpoint {chosen} of {len(history) - 1}', flush=True)


def joined_scores(rows, y, odds, folds, term):
    """The second half of screen_encoders.join: clip the photo term and fit it beside the profile."""
    has = rows.PhotoAmt.to_numpy() > 0
    low, high = np.percentile(term[term != 0], [1, 99])
    stack = np.column_stack([odds, np.clip(term, low, high)])
    joined = np.zeros(len(y))
    for tr, va in folds:
        joined[va] = LogisticRegression(C=1e6).fit(stack[tr], y[tr]).predict_proba(stack[va])[:, 1]
    joined[~has] = 1 / (1 + np.exp(-odds[~has]))
    return joined


def report(rows, y, odds, folds, features):
    baseline = join(features, rows, y, odds, folds)
    scores, chosen = {'fine': [], 'frozen_control': []}, []
    for seed in SEEDS:
        terms = {'fine': np.zeros(len(y)), 'frozen_control': np.zeros(len(y))}
        for fold in range(5):
            with np.load(RUN / f'seed{seed}_fold{fold}.npz') as z:
                terms['fine'][z['listing']] = z['shift']
                terms['frozen_control'][z['listing']] = z['frozen']
                chosen.append(int(z['chosen']))
        for key in scores:
            scores[key].append(joined_scores(rows, y, odds, folds, terms[key]))
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    members = np.split(np.argsort(groups, kind='stable'), np.cumsum(np.bincount(groups))[:-1])
    rng = np.random.default_rng(42)
    change = []
    for _ in range(2000):
        at = np.concatenate([members[i] for i in rng.integers(len(owners), size=len(owners))])
        base = roc_auc_score(y[at], baseline[at])
        change.append(np.mean([roc_auc_score(y[at], p[at]) for p in scores['fine']]) - base)
    brier = lambda p: float(np.mean((p - y) ** 2))
    result = {'frozen_pe': dict(auc=roc_auc_score(y, baseline), brier=brier(baseline))}
    for key, group in scores.items():
        auc = [roc_auc_score(y, p) for p in group]
        average = np.mean(group, axis=0)
        result[key] = dict(seed_auc=auc, mean_auc=float(np.mean(auc)), mean_brier=float(np.mean([brier(p) for p in group])),
                           three_seed_average_auc=roc_auc_score(y, average), three_seed_average_brier=brier(average))
    interval = np.quantile(change, [.005, .995]).tolist()
    result['change_99'] = interval
    result['chosen_checkpoints'] = chosen
    result['gate'] = dict(auc=result['fine']['mean_auc'] >= .7218, interval=interval[0] > 0,
                          brier=result['fine']['mean_brier'] <= result['frozen_pe']['brier'])
    result['gate'] = {k: bool(v) for k, v in result['gate'].items()}
    result['passed'] = all(result['gate'].values())
    (RUN / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    speed = rows.AdoptionSpeed.to_numpy(int)
    folds = list(GroupKFold(5).split(rows, y, rows.RescuerID))
    features = np.load(OUT / 'pe.npy')
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        odds = np.log(saved['profile'] / (1 - saved['profile']))
    old.RUN = RUN  # keep the earlier experiment's folder untouched
    pixels, owner, number = old.all_pixels(rows)
    first = np.full(len(rows), -1)
    first[owner[number == 1]] = np.flatnonzero(number == 1)
    data = rows, y, speed, features, pixels, owner, first
    print(time.strftime('%T'), len(pixels), 'photos ready', flush=True)

    if '--check' in sys.argv:
        print('frozen PE-Core joined AUC', round(roc_auc_score(y, join(features, rows, y, odds, folds)), 4))
        tr = folds[0][0]
        tr = tr[first[tr] >= 0]
        weight, bias = stage0(features, y, speed, rows.RescuerID.to_numpy(), tr)
        net = Network(encoder('pe')[0], weight, bias).cuda()
        sample = tr[:128]
        gap = np.abs(logits(net, pixels, first[sample]) - (features[sample] @ weight[0] + bias[0]))
        print('network against head, max logit gap', round(float(gap.max()), 4))
    elif '--time' in sys.argv:
        run(0, 0, data, *folds[0], probe=40)
    else:
        for seed in SEEDS:
            for fold, (tr, va) in enumerate(folds):
                if not (RUN / f'seed{seed}_fold{fold}.npz').exists():
                    run(seed, fold, data, tr, va)
        report(rows, y, odds, folds, features)


if __name__ == '__main__':
    main()
