"""Retrain the photo student's five folds with one change, and save what the gate needs (about 3 hours).

The change: on adoption photos the student's photo-risk target is a logistic head on the frozen DINOv2 and
SigLIP2 listing vectors (tools/ceiling_embed.py), cross-fitted by rescuer inside the fold's training listings,
in place of the two teachers' average. Teachers, Pawpularity targets, tips and architecture are unchanged.
Runs the tracked notebook up to the end of the fold loop with these edits in memory, so app/ and the notebook
are not touched. Saved folds are skipped, so a stopped run carries on. Output: data/review/distil_run/.

Usage: python tools/distil_run.py
"""
import os
import shutil
import time

import nbformat
from nbclient import NotebookClient

from multiphoto_run import AFTER, END, ROOT, SAVE, START

RUN = ROOT / 'data/review/distil_run'
SKIP = """    if RUN_DIR and (RUN_DIR / f'split_{fold}.npz').exists():
        continue
"""
KEEP = """        torch.save(net.state_dict(), RUN_DIR / f'net_{fold}.pt')
"""
TARGET = '''def big_target(listing_idx):
    """Out-of-fold large-encoder risk for the training listings; zero elsewhere and never used there."""
    from sklearn.preprocessing import StandardScaler
    saved = np.load(RUN_DIR.parent / 'ceiling/image_features.npz')
    assert (saved['pet'] == adopt_df['PetID'].to_numpy(str)).all()
    x = np.hstack([saved['dino'], saved['siglip']])
    out = np.zeros(len(adopt_df), np.float32)
    for tr, va in GroupKFold(5).split(listing_idx, groups=groups[listing_idx]):
        scale = StandardScaler().fit(x[listing_idx[tr]])
        head = LogisticRegression(C=0.0003, max_iter=3000).fit(scale.transform(x[listing_idx[tr]]), y_adopt[listing_idx[tr]])
        out[listing_idx[va]] = head.predict_proba(scale.transform(x[listing_idx[va]]))[:, 1]
    return out

'''
EDITS = [
    ("    net.load_state_dict(teachers[0].state_dict())\n",
     "    net.load_state_dict(teachers[0].state_dict())\n    big = big_target(listing_idx)\n"),
    ("            for _, x in batches_of(", "            for rows, x in batches_of("),
    ("                        target[:, RISK_OUT] = torch.sigmoid(sum(z[:, RISK_OUT] for z in logits) / len(logits))\n",
     "                        target[:, RISK_OUT] = torch.sigmoid(sum(z[:, RISK_OUT] for z in logits) / len(logits))\n"
     "                        pets = rows >= len(paw_idx)\n"
     "                        assert len(rows) == len(x) == len(target)\n"
     "                        wanted = big[photo_row[pet_idx[rows[pets] - len(paw_idx)]]]\n"
     "                        assert (wanted > 0).all()  # zero would mean a listing outside the training fold\n"
     "                        target[torch.from_numpy(pets).to(DEVICE), RISK_OUT] = torch.from_numpy(wanted).to(\n"
     "                            DEVICE, target.dtype)\n"),
    ("    return net.eval()\n",
     "    seen = np.flatnonzero(np.isin(photo_row, listing_idx) & is_first)\n"
     "    with torch.no_grad():\n"
     "        learned = photo_logits(net.eval(), U_img, seen)[:, RISK_OUT]\n"
     "    with open(RUN_DIR / 'fit.log', 'a') as log_file:  # training photos only\n"
     "        print('seed', seed, 'corr', round(float(np.corrcoef(learned, big[photo_row[seen]])[0, 1]), 4), file=log_file)\n"
     "    return net.eval()\n"),
]


def build():
    book = nbformat.read(ROOT / 'notebooks/petfinder_fundraising_model.ipynb', 4)
    loop = next(i for i, c in enumerate(book.cells) if 'photo_shift[photo_row[first]] =' in c.source)
    source = book.cells[loop].source
    head, rest = source.split('def fit_student(')
    student, tail = rest.split('def fit_shipped_model(')
    for old, new in EDITS:
        assert student.count(old) == 1, old
        student = student.replace(old, new)
    source = f'{head}{TARGET}def fit_student({student}def fit_shipped_model({tail}'
    assert all(source.count(mark) == 1 for mark in (AFTER, START, END))
    book.cells[loop].source = (source.split(END)[0].replace(AFTER, SAVE + KEEP + AFTER).replace(START, SKIP + START))
    book.cells = book.cells[:loop + 1]
    return book


def main():
    assert (ROOT / 'data/review/ceiling/image_features.npz').exists()
    RUN.mkdir(parents=True, exist_ok=True)
    book = build()
    os.environ.update(PETFINDER_RUN_DIR=str(RUN), OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')

    def log(cell, cell_index):
        print(time.strftime('%T'), 'cell', cell_index, flush=True)

    client = NotebookClient(book, timeout=28800, kernel_name='python3', on_cell_start=log,
                            resources={'metadata': {'path': str(ROOT / 'notebooks')}})
    try:
        client.execute()
        print(time.strftime('%T'), 'DONE', flush=True)
    finally:
        nbformat.write(book, RUN / 'executed.ipynb')
        for cache in RUN.glob('pet_photos_*'):
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == '__main__':
    main()
