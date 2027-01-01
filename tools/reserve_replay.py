"""Replay identical pools, reserving a fraction for one extra month of food."""
import json
import subprocess
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from audit_routes import development_rows, routes

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = development_rows()
    rng = np.random.default_rng(42)
    pools = []
    for _, v in GroupKFold(5).split(rows, groups=rows.RescuerID):
        pools.extend(a.tolist() for a in np.array_split(rng.permutation(v), round(len(v)/7)))
    cols = 'Age Type Quantity Health Vaccinated Dewormed Sterilized PhotoAmt'.split()
    payload = dict(pools=pools, profiles=rows[cols].to_dict('records'),
                   risks=routes(rows)['profile'].tolist(), y=(rows.AdoptionSpeed>=3).tolist())
    subprocess.run(['node','tools/reserve_replay.mjs'], input=json.dumps(payload),
                   cwd=ROOT, text=True, check=True)


if __name__ == '__main__':
    main()
