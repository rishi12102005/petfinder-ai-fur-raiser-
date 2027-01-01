"""Train one photo recipe on the new splits from tools/confirm_splits.py.

today    the notebook's own recipe, run from the notebook's code
student  one network that learns to imitate the pair (today + v4)
The v4 half comes from: python tools/train_unified_photo_v3.py --splits data/review/confirm/splits.npz --out data/review/confirm/v4

In outer fold k the student is labelled only by the two fold-k networks and only on fold-k training photos, so no
label has seen a validation photo. The teachers judge the same augmented picture as the student. Settings are fixed
here, before any result: 10 epochs, starting from today's fold-k network. Finished folds are kept if a run stops.

Usage: python tools/confirm_photo_arm.py today|student [--smoke]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from confirm_splits import OUT, ROOT, cell, notebook_basics
from photo_preprocess import PHOTO_PREPROCESS_ID

V4_CACHE = ROOT / "data/review/unified_v4/cache"
STUDENT_EPOCHS, STUDENT_LR, STUDENT_TIP_WEIGHT = 10, 4e-4, 0.10
STUDENT_SEED = 900


def swap(text, old, new):
    assert text.count(old) == 1, (old[:60], text.count(old))
    return text.replace(old, new)


def notebook_space(splits, gpu_share):
    """The notebook's photo code with this experiment's splits and with its slow inputs kept between runs."""
    code, nb = notebook_basics()
    assert nb["PHOTO_PREPROCESS_ID"] == PHOTO_PREPROCESS_ID
    assert np.array_equal(nb["adopt_df"]["PetID"].astype(str).to_numpy(str), splits["pet_id"])
    nb["X_img"] = np.load(V4_CACHE / f"paw_224.{PHOTO_PREPROCESS_ID}.npy")
    names = json.loads((V4_CACHE / f"paw_224.{PHOTO_PREPROCESS_ID}.json").read_text(encoding="utf-8"))
    assert [Path(p).stem for p in names] == nb["paw_df"]["Id"].astype(str).tolist()
    nb["lap_center50_vals"] = np.load(V4_CACHE / f"paw_224.{PHOTO_PREPROCESS_ID}.lap.npy").astype(np.float32)
    nb["y_paw"] = nb["paw_df"]["Pawpularity"].values.astype(np.float32)
    nb["paw_groups"] = splits["paw_groups"]
    nb["RUN_DIR"] = None
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    nb["CONFIRM_CACHE"], nb["GPU_SHARE"] = cache, gpu_share
    source = cell(code, "def fit_distilled_student(").split("oof_net = np.zeros(")[0]
    source = swap(source, "CACHE = Path(tempfile.mkdtemp(prefix='pet_photos_', dir=RUN_DIR))", "CACHE = CONFIRM_CACHE")
    source = swap(source, "torch.manual_seed(SEED)\n", "torch.manual_seed(SEED)\nif torch.cuda.is_available():\n    torch.cuda.set_per_process_memory_fraction(GPU_SHARE)\n")
    source = swap(source, "        with open(path, 'wb') as f:\n            f.truncate(count * self.size)",
                  "        if not (CACHE / 'photos.done').exists():\n            with open(path, 'wb') as f:\n                f.truncate(count * self.size)\n"
                  "        assert Path(path).stat().st_size == count * self.size")
    source = swap(source, "    for _ in pool.map(store_photo, range(len(pet_photos))):\n        pass",
                  "    for _ in pool.map(store_photo, [] if (CACHE / 'photos.done').exists() else range(len(pet_photos))):\n        pass\n"
                  "photo_list = json.dumps([PHOTO_PREPROCESS_ID] + [t[2].name for t in pet_photos])\n"
                  "if (CACHE / 'photos.done').exists():\n    assert (CACHE / 'photos.done').read_text() == photo_list\n"
                  "(CACHE / 'photos.done').write_text(photo_list)")
    source = swap(source, "E_paw, E_pet = embed(X_img, U_img)",
                  "if (CACHE / 'emb.npz').exists():\n    E_paw, E_pet = (np.load(CACHE / 'emb.npz')[k] for k in ('paw', 'pet'))\nelse:\n"
                  "    E_paw, E_pet = embed(X_img, U_img)\n    np.savez(CACHE / 'emb.npz', paw=E_paw, pet=E_pet)\nassert len(E_paw) == len(X_img) and len(E_pet) == len(U_img)")
    nb["json"] = json
    exec(source, nb)
    return nb


def train_student(nb, teachers, start, paw_idx, listing_idx, seed, epochs, lr):
    """Copy the pair: popularity and tips as average probability, photo-risk as average logit, as the pair is scored."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    torch, nn, device, risk = nb["torch"], nb["torch"].nn, nb["DEVICE"], nb["RISK_OUT"]
    pet_idx = np.flatnonzero(np.isin(nb["photo_row"], listing_idx) & nb["unlike_paw"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nb["PhotoNet"]().to(device)
    net.load_state_dict({k: v.float() for k, v in start.state_dict().items()})
    opt = torch.optim.AdamW(net.parameters(), weight_decay=2e-2)
    n_paw, total, batch = len(paw_idx), len(paw_idx) + len(pet_idx), 96
    steps = total // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    weight = torch.full((1 + risk,), STUDENT_TIP_WEIGHT, device=device)
    weight[0] = weight[risk] = 1.0

    def load(rows):
        rows = np.sort(rows)
        a, b = rows[rows < n_paw], rows[rows >= n_paw] - n_paw
        return torch.from_numpy(np.concatenate([nb["X_img"][paw_idx[a]], nb["U_img"][pet_idx[b]]]))

    with ThreadPoolExecutor(4) as pool:
        for _ in range(epochs):
            net.train()
            order = rng.permutation(total)
            batches = [order[k * batch:(k + 1) * batch] for k in range(steps)]
            waiting = deque(pool.submit(load, rows) for rows in batches[:8])
            for k in range(steps):
                x = waiting.popleft().result()
                if k + 8 < steps:
                    waiting.append(pool.submit(load, batches[k + 8]))
                x, _ = nb["augment"](x.to(device).float())
                with torch.autocast(device, enabled=device == "cuda"):
                    with torch.no_grad():
                        logits = [t(x).float() for t in teachers]
                        target = sum(torch.sigmoid(z) for z in logits) / len(logits)
                        target[:, risk] = torch.sigmoid(sum(z[:, risk] for z in logits) / len(logits))
                    loss = nn.functional.binary_cross_entropy_with_logits(net(x), target, reduction="none")
                    loss = (loss * weight).sum(1).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
    return net.eval()


def load_net(nb, path):
    torch = nb["torch"]
    net = nb["PhotoNet"]().to(nb["DEVICE"])
    saved = {k: v.float() if v.is_floating_point() else v for k, v in torch.load(path, map_location=nb["DEVICE"], weights_only=True).items()}
    missing, extra = net.load_state_dict(saved, strict=False)
    assert not missing and all(k.startswith(("aux_trunc.", "proj.")) for k in extra), (missing, extra)
    return net.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["today", "student"])
    parser.add_argument("--smoke", action="store_true", help="one epoch, two folds, few photos: checks the code only")
    parser.add_argument("--gpu-share", type=float, default=0.9)
    args = parser.parse_args()
    out = OUT / (args.arm + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    splits = dict(np.load(OUT / "splits.npz"))
    nb = notebook_space(splits, args.gpu_share)
    epochs = STUDENT_EPOCHS
    if args.smoke:
        nb["EPOCHS"], epochs = 1, 1
    torch = nb["torch"]
    risk, photo_row, is_first = nb["RISK_OUT"], nb["photo_row"], nb["is_first"]
    for fold in range(2 if args.smoke else 5):
        done = out / f"split_{fold}.npz"
        if done.exists():
            print(f"fold {fold + 1} already done", flush=True)
            continue
        t0 = time.time()
        tr, va = np.flatnonzero(splits["paw_fold"] != fold), np.flatnonzero(splits["paw_fold"] == fold)
        tr_pet, va_pet = np.flatnonzero(splits["adopt_fold"] != fold), np.flatnonzero(splits["adopt_fold"] == fold)
        assert not np.intersect1d(splits["paw_groups"][tr], splits["paw_groups"][va]).size
        assert not set(nb["groups"][tr_pet]) & set(nb["groups"][va_pet])
        if args.smoke:
            tr, tr_pet = tr[::8], tr_pet[::8]
        if args.arm == "today":
            net, centre = nb["fit_distilled_student"](tr, tr_pet, nb["SEED"] + 100 + fold)
        else:
            teachers = [load_net(nb, OUT / (arm + ("_smoke" if args.smoke else "")) / f"fold_{fold}.pt") for arm in ("today", "v4")]
            net = train_student(nb, teachers, teachers[0], tr, tr_pet, STUDENT_SEED + fold, epochs, STUDENT_LR)
            first = np.flatnonzero(np.isin(photo_row, tr_pet) & is_first)
            centre = float(nb["photo_logits"](net, nb["U_img"], first)[:, risk].mean())
        pred = nb["expit"](nb["photo_logits"](net, nb["X_img"], va)[:, :risk])
        first = np.flatnonzero(np.isin(photo_row, va_pet) & is_first)
        shift = nb["photo_logits"](net, nb["U_img"], first)[:, risk] - centre
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, out / f"fold_{fold}.pt")
        np.savez(done, idx=va, pred=pred, lap=nb["lap_center50_vals"][va], groups=splits["paw_groups"][va],
                 listing=photo_row[first], shift=shift, centre=centre)
        rmse = float(np.sqrt(np.mean((np.clip(pred[:, 0] * 100, 1, 100) - nb["y_paw"][va]) ** 2)))
        print(f"{args.arm} fold {fold + 1}: RMSE {rmse:.3f}, {time.time() - t0:.0f} s", flush=True)
        del net
        torch.cuda.empty_cache()
    if args.smoke:
        return
    shift = np.zeros(len(splits["adopt_fold"]))  # stays 0 for a listing without a photo
    for fold in range(5):
        part = np.load(out / f"split_{fold}.npz")
        shift[part["listing"]] = part["shift"]
    np.savez(out / "photo_risk.npz", shift=shift)


if __name__ == "__main__":
    sys.exit(main())
