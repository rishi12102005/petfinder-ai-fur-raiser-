"""Which frozen image encoder reads a listing's first photo best? Screen only; nothing ships from this.

Fixed before the run: every encoder gets the same pixels the app makes (tools/photo_preprocess.py), its own
published mean and scale, and a logistic head whose strength is chosen on inner rescuer folds from three
values. The head is joined to the shipped profile prediction as the notebook does, on rescuer folds, and
compared with the shipped photo predictions on all 12,760 development rows. DINOv2 and SigLIP2 are yardsticks:
they taught the current model and are not candidates.

Usage: python tools/screen_encoders.py convnext dino siglip [eva pe]
"""
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ceiling_test import linear
from photo_preprocess import prepare
from verify_run import DATA, development_rows

OUT = DATA / 'review/encoders'
CS = (0.0001, 0.0003, 0.001)
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def encoder(name):
    """Return (module mapping a normalised NCHW batch to one vector each, mean, std)."""
    if name == 'eva':
        import timm
        model = timm.create_model('hf_hub:timm/eva02_base_patch14_224.mim_in22k', pretrained=True, num_classes=0)
        config = timm.data.resolve_model_data_config(model)
        return model, config['mean'], config['std']
    if name == 'pe':  # the repository holds an OpenCLIP file; load its image side into timm's PE-Core
        import timm
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        state = load_file(hf_hub_download('timm/PE-Core-B-16', 'open_clip_model.safetensors', revision='0038414f37721c5eafc1a5e0da802d291c909de3'))
        state = {k.removeprefix('visual.trunk.'): v for k, v in state.items() if k.startswith('visual.')}
        model = timm.create_model('vit_pe_core_base_patch16_224', pretrained=False, num_classes=0)
        from timm.models.eva import checkpoint_filter_fn
        state = checkpoint_filter_fn(state, model)  # its head is the text projection, not used here
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith('head.')})
        return model, *HALF
    from transformers import AutoModel, ConvNextConfig, ConvNextModel
    if name == 'convnext':
        from huggingface_hub import hf_hub_download
        repo, rev = 'facebook/convnext-base-224-22k', 'a801e9ad0e52'
        state = torch.load(hf_hub_download(repo, 'pytorch_model.bin', revision=rev), map_location='cpu',
                           weights_only=True)
        model = ConvNextModel(ConvNextConfig.from_json_file(hf_hub_download(repo, 'config.json', revision=rev)))
        model.load_state_dict({k.removeprefix('convnext.'): v for k, v in state.items() if k.startswith('convnext.')})
        return Pooled(model, lambda out: out.pooler_output), *IMAGENET
    repo = {'dino': 'facebook/dinov2-base', 'siglip': 'google/siglip2-base-patch16-224'}[name]
    model = AutoModel.from_pretrained(repo)
    if name == 'siglip':
        return Pooled(model.vision_model, lambda out: out.pooler_output), *HALF
    return Pooled(model, lambda out: out.last_hidden_state[:, 0]), *IMAGENET


class Pooled(torch.nn.Module):
    def __init__(self, model, take):
        super().__init__()
        self.model, self.take = model, take

    def forward(self, x):
        return self.take(self.model(pixel_values=x))


def pixels_of(rows):
    """First photos as the app resizes them, cached once. Returns (row numbers, uint8 array)."""
    have = np.flatnonzero(rows.PhotoAmt.to_numpy() > 0)
    cache = OUT / 'first_pixels.npy'
    if not cache.exists():
        from multiprocessing import Pool
        folder = DATA / 'petfinder-adoption-prediction/train_images'
        paths = [str(folder / f'{pet}-1.jpg') for pet in rows.PetID.to_numpy()[have]]
        with Pool(4) as pool:
            out = np.stack([p for p, _ in pool.map(prepare, paths, chunksize=32)])
        np.save(cache, out)
    return have, np.load(cache, mmap_mode='r')


@torch.inference_mode()
def features(name, rows, have, pixels):
    path = OUT / f'{name}.npy'
    if path.exists():
        return np.load(path)
    model, mean, std = encoder(name)
    model = model.eval().cuda()
    mean, std = (torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (mean, std))
    parts = []
    for i in range(0, len(have), 64):
        x = torch.from_numpy(np.array(pixels[i:i + 64])).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast('cuda'):
            parts.append(model((x - mean) / std).float().cpu().numpy())
    out = np.zeros((len(rows), parts[0].shape[1]), 'float32')
    out[have] = np.concatenate(parts)
    np.save(path, out)
    return out


def join(x, rows, y, odds, folds):
    """Two-input head as the app uses it: the photo term is fitted on listings with a photo only, centred on the
    training photos, clipped, and exactly 0 without a photo."""
    has = rows.PhotoAmt.to_numpy() > 0
    term = np.zeros(len(y))
    for tr, va in folds:
        tr = tr[has[tr]]
        inner = list(GroupKFold(4).split(tr, y[tr], rows.RescuerID.iloc[tr]))
        score = {}
        for c in CS:
            oof = np.zeros(len(tr))
            for a, b in inner:
                oof[b] = linear(x, y, tr[a], tr[b], c)
            score[c] = roc_auc_score(y[tr], oof)
        c = max(score, key=score.get)
        both = linear(x, y, tr, np.concatenate([va[has[va]], tr]), c)
        term[va[has[va]]] = both[:has[va].sum()] - both[has[va].sum():].mean()
    low, high = np.percentile(term[term != 0], [1, 99])
    stack = np.column_stack([odds, np.clip(term, low, high)])
    joined = np.zeros(len(y))
    for tr, va in folds:
        joined[va] = LogisticRegression(C=1e6).fit(stack[tr], y[tr]).predict_proba(stack[va])[:, 1]
    joined[~has] = 1 / (1 + np.exp(-odds[~has]))
    return joined


def main(names):
    OUT.mkdir(exist_ok=True)
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    folds = list(GroupKFold(5).split(rows, y, rows.RescuerID))
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        profile, shipped = saved['profile'], saved['with_photo']
        shipped = np.where(rows.PhotoAmt.to_numpy() > 0, shipped, profile)
    odds = np.log(profile / (1 - profile))
    rng = np.random.default_rng(1224)
    weights = [np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
               for _ in range(1000)]
    have, pixels = pixels_of(rows)
    report = {'shipped': roc_auc_score(y, shipped)}
    for name in names:
        x = features(name, rows, have, pixels)
        joined = join(x, rows, y, odds, folds)
        draws = [roc_auc_score(y, joined, sample_weight=w) - roc_auc_score(y, shipped, sample_weight=w)
                 for w in weights]
        report[name] = dict(auc=roc_auc_score(y, joined), gain=roc_auc_score(y, joined) - report['shipped'],
                            interval_99=np.quantile(draws, [0.005, 0.995]).tolist())
        print(name, json.dumps(report[name]), flush=True)
        (OUT / f'screen_{name}.json').write_text(json.dumps(report[name]))


if __name__ == '__main__':
    main(sys.argv[1:])
