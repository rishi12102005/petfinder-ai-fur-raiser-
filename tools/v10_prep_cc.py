"""Prepare data/review/v10_cc: connected-component groups (rescuer + duplicate photo/text) for V10."""
import shutil
import numpy as np
from verify_run import DATA, development_rows
from clean_slate_survival import build_connected_components
from v10_raw import rows as v10_rows

src, dst = DATA / 'review/v10', DATA / 'review/v10_cc'
dst.mkdir(exist_ok=True)
d = v10_rows()
dev = development_rows().reset_index(drop=True)
np.testing.assert_array_equal(d.PetID.to_numpy(str), dev.PetID.to_numpy(str))
comp, folds, stats = build_connected_components(dev)
np.save(dst / 'groups.npy', np.asarray(comp))
print('groups', len(set(comp)), stats)
for f in ('pixels.npy', 'order.npz'):
    if not (dst / f).exists():
        shutil.copy2(src / f, dst / f)
print('prepared', dst)
