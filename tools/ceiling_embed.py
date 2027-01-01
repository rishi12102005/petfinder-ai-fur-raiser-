"""Frozen DINOv2 and SigLIP2 features for every photo of each development listing (research only).

Raw pretrained weights, never the project's fine-tuned networks. Writes one mean vector per listing and
encoder to data/review/ceiling/ (private). Rescuer holdout rows are not read.

With --first only each listing's first photo is read, as the app would send it.

Usage: python tools/ceiling_embed.py [--first]
"""
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

from verify_run import DATA, development_rows

OUT = DATA / 'review/ceiling'
PHOTOS = DATA / 'petfinder-adoption-prediction/train_images'
ENCODERS = {'dino': 'facebook/dinov2-base', 'siglip': 'google/siglip2-base-patch16-224'}


def prepare(image):
    """Each encoder's published input, written out: DINOv2 resizes the short side to 256 and crops 224 with
    ImageNet statistics; SigLIP2 squashes to 224 and scales to -1..1."""
    def tensor(picture, mean, std):
        pixels = (np.asarray(picture, 'float32') / 255 - mean) / std
        return torch.from_numpy(pixels.astype('float32')).permute(2, 0, 1)

    scale = 256 / min(image.size)
    short = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC)
    left, top = (short.width - 224) // 2, (short.height - 224) // 2
    return {'dino': tensor(short.crop((left, top, left + 224, top + 224)),
                           np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])),
            'siglip': tensor(image.resize((224, 224), Image.Resampling.BILINEAR), 0.5, 0.5)}


class Photos(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return prepare(image.convert('RGB'))


def main():
    OUT.mkdir(exist_ok=True)
    rows = development_rows()
    first = '--first' in sys.argv
    paths, owner = [], []
    for i, (pet, count) in enumerate(zip(rows.PetID, rows.PhotoAmt)):
        for k in range(1, (min(int(count), 1) if first else int(count)) + 1):
            paths.append(PHOTOS / f'{pet}-{k}.jpg')
            owner.append(i)
    owner = np.array(owner)
    print(len(rows), 'listings', len(paths), 'photos', flush=True)
    loader = DataLoader(Photos(paths), batch_size=48, num_workers=4)
    models = {}
    for key, name in ENCODERS.items():
        model = AutoModel.from_pretrained(name).eval()
        models[key] = (model.vision_model if key == 'siglip' else model).half().cuda()
    total, done = {}, 0
    with torch.inference_mode():
        for batch in loader:
            index = owner[done:done + len(batch['dino'])]
            for key, model in models.items():
                out = model(pixel_values=batch[key].half().cuda())
                vectors = (out.pooler_output if key == 'siglip' else out.last_hidden_state[:, 0]).float().cpu().numpy()
                if key not in total:
                    total[key] = np.zeros((len(rows), vectors.shape[1]), 'float32')
                np.add.at(total[key], index, vectors)
            done += len(index)
            if done % 4800 < 48:
                print(done, flush=True)
    assert done == len(paths)
    counts = np.maximum(np.bincount(owner, minlength=len(rows)), 1)[:, None]
    np.savez(OUT / ('image_features_first.npz' if first else 'image_features.npz'), pet=rows.PetID.to_numpy(str), **{k: v / counts for k, v in total.items()})
    print('saved', {k: v.shape for k, v in total.items()})


if __name__ == '__main__':
    main()
