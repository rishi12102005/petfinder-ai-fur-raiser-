"""Fine-tune PE-Core's last blocks on the adoption question, one fixed config. Rules fixed before training.

  Config: last 4 transformer blocks, final norm, pooling and a new head are trained for 3 epochs, batch 64,
  AdamW (blocks 1e-5, head 1e-3, weight decay 0.05), one-cycle schedule. Loss: wait over 30 days, plus 0.5 x the
  five adoption-speed classes. All photos of the training rescuers' listings, each listing weighing the same;
  no early stopping and no checkpoint choice. Only the first photo of unseen rescuers is scored, with the
  shift centred on the training listings' first photos and 0 without a photo, joined as the notebook does.
  The popularity and tip heads of the plan are left out: the current 6 MB network stays for those jobs.
  The fine-tuned network replaces the frozen one only if, scored from its browser file, it reaches 0.003 above
  the frozen browser score of 0.7188 (tools/gate_encoder.py). This float screen runs first; browser files are
  made only if it reaches that mark.

Each fold is saved, so a stopped run carries on. Usage: python tools/finetune_encoder.py [--fold0]
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn

from photo_preprocess import prepare
from screen_encoders import HALF, OUT, encoder
from verify_run import DATA, development_rows

RUN = OUT / 'finetune'
EPOCHS, BATCH, BLOCKS, BLOCK_LR, HEAD_LR = 3, 64, 4, 1e-5, 1e-3
NEEDED = 0.7188 + 0.003


def all_pixels(rows):
    """Every listing photo as the app resizes it, cached once. Returns (pixels, listing row, photo number)."""
    owner = np.repeat(np.arange(len(rows)), rows.PhotoAmt.astype(int))
    number = np.concatenate([np.arange(1, int(n) + 1) for n in rows.PhotoAmt])
    cache = RUN / 'all_pixels.npy'
    if not cache.exists():
        folder = DATA / 'petfinder-adoption-prediction/train_images'
        pets = rows.PetID.to_numpy()
        paths = [str(folder / f'{pets[i]}-{k}.jpg') for i, k in zip(owner, number)]
        part = RUN / 'all_pixels.part.npy'
        out = np.lib.format.open_memmap(part, mode='w+', dtype=np.uint8, shape=(len(paths), 224, 224, 3))
        with Pool(4) as pool:
            for i, (picture, _) in enumerate(pool.imap(prepare, paths, chunksize=32)):
                out[i] = picture
        out.flush()
        del out
        part.replace(cache)
    return np.load(cache, mmap_mode='r'), owner, number


def normalise(batch):
    return (batch.cuda().permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5


def augment(x):
    """Flip, small shift and brightness change; the pet stays in the frame."""
    n = len(x)
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    theta = torch.zeros(n, 2, 3, device=x.device)
    scale = 1 - 0.15 * torch.rand(n, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = scale
    theta[:, :, 2] = (torch.rand(n, 2, device=x.device) * 2 - 1) * (1 - scale)[:, None]
    grid = nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    x = nn.functional.grid_sample(x, grid, align_corners=False)
    return (x + 0.2 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)).clamp(-1, 1)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = encoder('pe')[0]
        self.head = nn.Linear(768, 1 + 5)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.body.requires_grad_(False)
        self.trained = [self.body.blocks[-BLOCKS:]] + [m for name, m in self.body.named_children()
                                                       if name in ('norm', 'fc_norm', 'attn_pool')]
        for module in self.trained:
            module.requires_grad_(True)

    def forward(self, x):
        return self.head(self.body(x))


@torch.inference_mode()
def risk_logits(net, pixels, index):
    net.eval()
    out = []
    for i in range(0, len(index), 128):
        with torch.autocast('cuda'):
            out.append(net(normalise(torch.from_numpy(np.array(pixels[index[i:i + 128]]))))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def train(fold, rows, y, pixels, owner, first, tr, va):
    torch.manual_seed(1224 + fold)
    rng = np.random.default_rng(1224 + fold)
    photos = np.flatnonzero(np.isin(owner, tr))
    weight = 1 / rows.PhotoAmt.to_numpy()[owner[photos]]
    weight = torch.from_numpy((weight / weight.mean()).astype('float32'))
    speed = torch.from_numpy(rows.AdoptionSpeed.to_numpy().astype('int64'))
    target = torch.from_numpy(y.astype('float32'))
    net = Network().cuda()
    groups = [{'params': [p for m in net.trained for p in m.parameters()], 'lr': BLOCK_LR},
              {'params': net.head.parameters(), 'lr': HEAD_LR}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = len(photos) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [BLOCK_LR, HEAD_LR], total_steps=steps * EPOCHS, pct_start=0.1)
    scaler = torch.amp.GradScaler()

    def load(picked):
        return picked, torch.from_numpy(np.array(pixels[photos[picked]]))

    with ThreadPoolExecutor(2) as pool:
        for epoch in range(EPOCHS):
            net.train()
            order = rng.permutation(len(photos))
            plan = [np.sort(order[k * BATCH:(k + 1) * BATCH]) for k in range(steps)]
            total = 0.0
            for picked, batch in pool.map(load, plan):
                listing = torch.from_numpy(owner[photos[picked]])
                with torch.autocast('cuda'):
                    out = net(augment(normalise(batch))).float()
                    loss = nn.functional.binary_cross_entropy_with_logits(out[:, 0], target[listing].cuda(),
                                                                          reduction='none')
                    loss = loss + 0.5 * nn.functional.cross_entropy(out[:, 1:], speed[listing].cuda(), reduction='none')
                    loss = (loss * weight[picked].cuda()).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item()
            print(time.strftime('%T'), f'fold {fold} epoch {epoch + 1} loss {total / steps:.4f}', flush=True)
    centre = risk_logits(net, pixels, first[tr[first[tr] >= 0]]).mean()
    seen = va[first[va] >= 0]
    shift = risk_logits(net, pixels, first[seen]) - centre
    torch.save(net.state_dict(), RUN / f'net_{fold}.pt')
    np.savez(RUN / f'fold_{fold}.npz', listing=seen, shift=shift, centre=centre)


def main():
    assert HALF == ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    RUN.mkdir(parents=True, exist_ok=True)
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    folds = list(GroupKFold(5).split(rows, y, rows.RescuerID))
    pixels, owner, number = all_pixels(rows)
    first = np.full(len(rows), -1)
    first[owner[number == 1]] = np.flatnonzero(number == 1)
    print(time.strftime('%T'), len(pixels), 'photos ready', flush=True)
    for fold, (tr, va) in enumerate(folds[:1] if '--fold0' in sys.argv else folds):
        if not (RUN / f'fold_{fold}.npz').exists():
            train(fold, rows, y, pixels, owner, first, tr, va)
    if '--fold0' in sys.argv:
        return
    term = np.zeros(len(y))
    for fold in range(5):
        part = np.load(RUN / f'fold_{fold}.npz')
        term[part['listing']] = part['shift']
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        profile, shipped = saved['profile'], saved['with_photo']
    low, high = np.percentile(term[term != 0], [1, 99])
    stack = np.column_stack([np.log(profile / (1 - profile)), np.clip(term, low, high)])
    joined = np.zeros(len(y))
    for tr, va in folds:
        joined[va] = LogisticRegression(C=1e6).fit(stack[tr], y[tr]).predict_proba(stack[va])[:, 1]
    result = dict(shipped=roc_auc_score(y, shipped), float_auc=roc_auc_score(y, joined), needed=NEEDED,
                  worth_exporting=bool(roc_auc_score(y, joined) >= NEEDED))
    (RUN / 'screen.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
