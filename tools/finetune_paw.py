"""Test only: does fine-tuning PE-Core's last blocks improve the photo score? Rules fixed before training.

  Same five splits as the notebook (near-duplicate photos together). In each split the popularity head starts as
  the ridge fit on frozen features, then the last 4 transformer blocks, final norm, pooling and the heads train for
  3 epochs (batch 64, AdamW, blocks 1e-5, popularity head 1e-4, label head 1e-3, weight decay 0.05, one cycle).
  Loss: squared error of Pawpularity / 100 plus 0.01 x the photo labels. No early stopping or checkpoint choice:
  only the last epoch counts. It is worth taking further only if RMSE falls by at least 0.2 against the frozen head
  and the 95% bootstrap interval of the fall is above zero. Nothing in app/ is read or written.

Usage: python tools/finetune_paw.py
"""
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from finetune_encoder import augment, normalise
from photo_preprocess import prepare
from screen_encoders import encoder
from verify_run import DATA

RUN = DATA / 'review/finetune_paw'
EPOCHS, BATCH, BLOCKS, PENALTY, NEEDED = 3, 64, 4, 3000, 0.2


def photos(table):
    cache = RUN / 'pixels.npy'
    if not cache.exists():
        paths = [str(DATA / f'petfinder-pawpularity-score/train/{i}.jpg') for i in table.Id]
        with Pool(4) as pool:
            np.save(cache, np.stack([p for p, _ in pool.map(prepare, paths, chunksize=32)]))
    return np.load(cache)


def splits(table, X):
    """The notebook's photo folds, checked against the saved run."""
    thumbs = X[:, ::14, ::14].mean(axis=3).reshape(len(X), -1).astype(np.float32)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-6
    groups = np.arange(len(X))
    for i, j in np.argwhere(np.triu(thumbs @ thumbs.T > 0.97, 1)):
        groups[groups == groups[j]] = groups[i]
    bins = np.minimum(table.Pawpularity.to_numpy() // 10, 9)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, bins, groups))
    saved = []
    for k, (_, va) in enumerate(folds):
        part = np.load(DATA / f'review/pe_run/split_{k}.npz')
        assert np.array_equal(part['idx'], va), 'folds differ from the shipped run'
        saved.append(part['pred'][:, 0] * 100)
    return folds, saved


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = encoder('pe')[0]
        self.register_buffer('mu', torch.zeros(768))
        self.register_buffer('sd', torch.ones(768))
        self.score = nn.Linear(768, 1)
        self.labels = nn.Linear(768, 12)
        nn.init.zeros_(self.labels.weight)
        nn.init.zeros_(self.labels.bias)
        self.body.requires_grad_(False)
        self.trained = [self.body.blocks[-BLOCKS:]] + [m for name, m in self.body.named_children()
                                                       if name in ('norm', 'fc_norm', 'attn_pool')]
        for module in self.trained:
            module.requires_grad_(True)

    def unit(self, x):
        return nn.functional.normalize(self.body(x).float(), dim=1)

    def forward(self, x):
        z = (self.unit(x) - self.mu) / self.sd
        return self.score(z)[:, 0], self.labels(z)


@torch.inference_mode()
def run(net, X, rows, part):
    net.eval()
    out = []
    for i in range(0, len(rows), 128):
        with torch.autocast('cuda'):
            out.append(part(normalise(torch.from_numpy(X[rows[i:i + 128]]))).float().cpu())
    return torch.cat(out)


def train(fold, X, y, flags, tr, va):
    torch.manual_seed(101 + fold)
    rng = np.random.default_rng(101 + fold)
    net = Network().cuda()
    F = run(net, X, tr, net.unit).double()
    net.mu.copy_(F.mean(0))
    net.sd.copy_(F.std(0) + 1e-6)
    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    t = torch.from_numpy(y[tr] / 100)
    w = torch.linalg.solve(Z.T @ Z + PENALTY * torch.eye(768, dtype=torch.float64), Z.T @ (t - t.mean()))
    with torch.no_grad():
        net.score.weight.copy_(w[None])
        net.score.bias.fill_(float(t.mean()))
    score_of = lambda: run(net, X, va, lambda x: net(x)[0]).numpy().clip(0.01, 0.99) * 100
    rmse = lambda p: float(np.sqrt(np.mean((p - y[va]) ** 2)))
    frozen = score_of()
    print(time.strftime('%T'), f'fold {fold} frozen RMSE {rmse(frozen):.3f}', flush=True)

    lrs = [1e-5, 1e-4, 1e-3]
    params = [[p for m in net.trained for p in m.parameters()], list(net.score.parameters()), list(net.labels.parameters())]
    opt = torch.optim.AdamW([{'params': p, 'lr': lr} for p, lr in zip(params, lrs)], weight_decay=0.05)
    steps = len(tr) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=steps * EPOCHS, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    target, tags = torch.from_numpy((y / 100).astype('float32')), torch.from_numpy(flags)
    for epoch in range(EPOCHS):
        net.train()
        order = rng.permutation(tr)
        for k in range(steps):
            picked = order[k * BATCH:(k + 1) * BATCH]
            with torch.autocast('cuda'):
                score, labels = net(augment(normalise(torch.from_numpy(X[picked]))))
            loss = nn.functional.mse_loss(score.float(), target[picked].cuda())
            loss = loss + 0.01 * nn.functional.binary_cross_entropy_with_logits(labels.float(), tags[picked].cuda())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        tuned = score_of()
        print(time.strftime('%T'), f'fold {fold} epoch {epoch + 1} held RMSE {rmse(tuned):.3f}', flush=True)
    np.savez(RUN / f'fold_{fold}.npz', idx=va, frozen=frozen, tuned=tuned)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(DATA / 'petfinder-pawpularity-score/train.csv')
    y = table.Pawpularity.to_numpy(float)
    flags = table.drop(columns=['Id', 'Pawpularity']).to_numpy('float32')
    assert flags.shape[1] == 12
    X = photos(table)
    folds, shipped = splits(table, X)
    print(time.strftime('%T'), len(X), 'photos ready; folds match the shipped run', flush=True)
    for fold, (tr, va) in enumerate(folds):
        if not (RUN / f'fold_{fold}.npz').exists():
            train(fold, X, y, flags, tr, va)
    pred = {k: np.zeros(len(y)) for k in ('shipped', 'frozen', 'tuned')}
    for fold, (_, va) in enumerate(folds):
        part = np.load(RUN / f'fold_{fold}.npz')
        pred['shipped'][va], pred['frozen'][va], pred['tuned'][va] = shipped[fold], part['frozen'], part['tuned']
    errors = {k: (v - y) ** 2 for k, v in pred.items()}
    result = {f'rmse_{k}': float(np.sqrt(e.mean())) for k, e in errors.items()}
    rng = np.random.default_rng(42)
    draws = [rng.integers(len(y), size=len(y)) for _ in range(2000)]
    gain = [np.sqrt(errors['frozen'][d].mean()) - np.sqrt(errors['tuned'][d].mean()) for d in draws]
    result['gain'] = result['rmse_frozen'] - result['rmse_tuned']
    result['gain_95'] = [float(v) for v in np.percentile(gain, [2.5, 97.5])]
    result['worth_taking_further'] = bool(result['gain'] >= NEEDED and result['gain_95'][0] > 0)
    (RUN / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
