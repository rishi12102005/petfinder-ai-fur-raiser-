"""Independent aggregate checks on one staged notebook run, after deploying its model files locally.

Usage: python tools/verify_run.py data/review
The report contains aggregate numbers and hashes only. Keep the staged directory private.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

import nbformat
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app'
DATA = ROOT / 'data'
MIN_TIP_PRECISION = 0.80


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sizes():
    files = [p for p in sorted(APP.rglob('*')) if p.is_file() and not p.name.startswith(('LICENSE', 'NOTICE'))]
    # The photo check downloads the runtime and the encoder folder together.
    extra = [p for p in files if 'vendor' in p.parts or p.parent == APP / 'models/encoder' or p.name == 'sample-dog.webp']
    slow = [p for p in files if p.parent == APP / 'models/slow']  # fetched only when a visitor asks
    groups = {'initial': [p for p in files if p not in extra and p not in slow], 'photo_extra': extra, 'slow_extra': slow}
    result = {}
    for key, group in groups.items():
        raw = sum(p.stat().st_size for p in group)
        compressed = sum(len(gzip.compress(p.read_bytes(), compresslevel=9, mtime=0)) for p in group)
        result[key] = dict(bytes=raw, gzip_9_bytes=compressed)
    return result


def sponsor_js(df, y, pred, groups):
    # Recalculate the notebook comparison with the actual JS budget and allocation functions.
    rng = np.random.default_rng(42)
    pools = []
    for _, v in GroupKFold(5).split(df, y, groups):
        pools.extend([a.tolist() for a in np.array_split(rng.permutation(v), round(len(v)/7))])
    profiles = df[['Type', 'Quantity', 'Health', 'Vaccinated', 'Dewormed', 'Sterilized']].to_dict(orient='records')
    request = dict(pools=pools, profiles=profiles, risk=pred.tolist(), y=y.tolist())
    script = """
    import fs from 'node:fs';
    import { computeCarePlan, allocateSponsorPool } from './app/src/fundraising.js';
    const {pools, profiles, risk, y} = JSON.parse(fs.readFileSync(0, 'utf8'));
    const pets = profiles.map((p,i) => ({
      i, longStayProb:risk[i], needSen:computeCarePlan(p,risk[i]).goalSen
    }));
    const results = [];
    for (const rm of [500,1500,3000]) {
      for (const policy of ['risk','efficiency']) {
        const summary = {rm, policy, pools:pools.length, net:0, longNet:0, covered:0, longCovered:0};
        for (const ids of pools) {
          const allocation = allocateSponsorPool(ids.map(i=>pets[i]), rm*100, policy);
          if (allocation.rows.reduce((s,p)=>s+p.grantSen,allocation.leftSen)!==rm*100) throw new Error('Budget drift');
          for (const p of allocation.rows) {
            summary.net += p.netSen; summary.longNet += y[p.i]*p.netSen;
            summary.covered += Number(p.netSen === p.needSen);
            summary.longCovered += y[p.i]*Number(p.netSen === p.needSen);
          }
        }
        results.push(summary);
      }
    }
    console.log(JSON.stringify(results));
    """
    result = subprocess.run(['node', '--input-type=module', '-e', script], input=json.dumps(request),
                            cwd=ROOT, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def sponsor_text_figures(df, y, pred, *, goal_scores=None):
    """The RM 1,500 replay figures quoted in the app and writeup, from the app's own allocation code."""
    rng = np.random.default_rng(42)
    pools = []
    for _, v in GroupKFold(5).split(df, y, df.RescuerID):
        pools.extend([a.tolist() for a in np.array_split(rng.permutation(v), round(len(v)/7))])
    profiles = df[['Type', 'Quantity', 'Health', 'Vaccinated', 'Dewormed', 'Sterilized']].to_dict(orient='records')
    script = """
    import fs from 'node:fs';
    import { computeCarePlan, allocateSponsorPool } from './app/src/fundraising.js';
    const {pools, profiles, risk, goals, y} = JSON.parse(fs.readFileSync(0, 'utf8'));
    const pets = profiles.map((p,i) => ({i, Quantity:p.Quantity, longStayProb:risk[i], needSen:computeCarePlan(p,goals[i]).goalSen, many:p.Quantity > 1}));
    const out = {};
    for (const policy of ['risk','balanced','efficiency','protected']) {
      let net = 0, longNet = 0, longCovered = 0, covered = 0, need = 0, got = 0;
      for (const ids of pools) for (const r of allocateSponsorPool(ids.map(i=>pets[i]), 150000, policy).rows) {
        net += r.netSen; longNet += y[r.i]*r.netSen;
        const full = r.netSen === r.needSen; covered += full; longCovered += full*y[r.i];
        if (r.many) { need += r.needSen; got += r.netSen; }
      }
      out[policy] = {share: (100*longNet/net).toFixed(1), covered, longCovered, many: (100*got/need).toFixed(1)};
    }
    console.log(JSON.stringify(out));
    """
    goals = pred if goal_scores is None else goal_scores
    request = dict(pools=pools, profiles=profiles, risk=pred.tolist(), goals=goals.tolist(), y=y.tolist())
    result = subprocess.run(['node', '--input-type=module', '-e', script], input=json.dumps(request),
                            cwd=ROOT, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def check_quoted_figures(directory, writeup, html, replay_output):
    """Figures typed by hand into the app and writeup must match the saved predictions."""
    df = development_rows()
    y = (df.AdoptionSpeed >= 3).to_numpy(dtype=int)
    pred = np.load(directory / 'risk_oof.npz')['LightGBM + Text Blend']
    f = sponsor_text_figures(df, y, pred)
    risk, mix, rm = f['risk'], f['balanced'], f['efficiency']
    shuffled, shuffled_full = re.search(r'^\s*1500\s+Shuffled\s+\d+\s+\d+\s+\d+\s+([\d.]+)\s+(\d+)', replay_output, re.M).groups()
    shuffled = f'{float(shuffled):.1f}'
    assert (f"sent {risk['share']}% of the money to pets that did wait over 30 days and fully paid {risk['longCovered']:,} of their plans. "
            f"The mix sent {mix['share']}% and paid {mix['longCovered']:,}. Per ringgit sent {rm['share']}% and paid {rm['longCovered']:,}. "
            f"A shuffled order sent {shuffled}%.") in html
    assert f"litters got {risk['many']}% of what they needed with longest wait first, {mix['many']}% with Balanced and {rm['many']}%" in html
    for row in (f"| Shuffled | {shuffled}% | {int(shuffled_full):,} |",
                f"| **{risk['share']}%** | {risk['covered']:,} | {risk['many']}% |",
                f"| {mix['share']}% | {mix['covered']:,} | {mix['many']}% |",
                f"| {rm['share']}% | {rm['covered']:,} | {rm['many']}% |",
                f"{mix['longCovered'] - risk['longCovered']} more long-stay plans than risk-first ({mix['longCovered']:,} vs {risk['longCovered']:,})"):
        assert row in writeup, row
    for words, mask in (('dogs', df.Type == 1), ('cats', df.Type == 2), ('litters', df.Quantity > 1), ('injured pets', df.Health > 1)):
        assert f'{words} {roc_auc_score(y[mask], pred[mask]):.3f}' in writeup, words
    # The payload table is in MB to three or two decimals.
    book = nbformat.read(ROOT / 'notebooks/petfinder_fundraising_model.ipynb', as_version=4)
    printed = ''.join(o.text for c in book.cells if c.cell_type == 'code' for o in c.outputs if o.output_type == 'stream')
    covers = re.findall(r'^\s*(\d+%)\s+([\d.]+%)\s+([\d.]+%)\s+([\d.]+%)\s*$', printed, re.M)
    covers = [c for c in covers if c[0] in ('5%', '10%', '20%')]
    assert len(covers) == 3
    for share, random, model, oldest in covers:
        row = f'{random} | {oldest} | **{model}**'
        assert row in writeup, (share, row)
    size = sizes()
    head = json.loads((APP / 'models/encoder/head.json').read_text(encoding='utf-8'))
    together = b''.join((APP / 'models/encoder' / part).read_bytes() for part in head['parts'])
    assert hashlib.sha256(together).hexdigest() == head['sha256'], 'the photo network is not the tested file'
    listings = development_rows()
    for name, places in (('initial', 3), ('photo_extra', 2), ('slow_extra', 2)):
        raw, packed = size[name]['bytes'] / 1e6, size[name]['gzip_9_bytes'] / 1e6
        assert f'| {raw:.{places}f} MB | {packed:.{places}f} MB |' in writeup, (name, raw, packed)
    slow = json.loads((APP / 'models/slow/model.json').read_text(encoding='utf-8'))
    assert digest(APP / 'models/slow/model.json') == digest(directory / 'models/slow/model.json')
    y_slow = (listings.AdoptionSpeed == 4).to_numpy(int)
    saved = np.load(directory / 'slow_oof.npz')
    for key, words in (('profile', 'Profile'), ('photo', 'With photo')):
        assert key in slow['heads']
        row = f'| {words} | {roc_auc_score(y_slow, saved[key]):.3f} | {brier_score_loss(y_slow, saved[key]):.3f} |'
        assert row in writeup, row
    # The history simulation is reported in the notebook only.
    printed_slow = ''.join(o.text for c in book.cells if c.cell_type == 'code' for o in c.outputs if o.output_type == 'stream')
    with np.load(directory / 'history_oof.npz') as z:
        for key in ('Photo_+_history', 'Photo_+_false_claims'):
            assert f'{roc_auc_score(y_slow, z[key]):.4f}' in printed_slow, key
    share = round(100 * y_slow.mean())
    assert f'about {share} in 100 listings' in (APP / 'src/main.js').read_text(encoding='utf-8')
    total = len(pd.read_csv(DATA / 'petfinder-adoption-prediction/train/train.csv', usecols=['AdoptionSpeed']))
    assert f'learned from {total:,} past listings' in html


def development_rows():
    df = pd.read_csv(DATA / 'petfinder-adoption-prediction/train/train.csv')
    dev, _ = next(GroupShuffleSplit(1, test_size=0.15, random_state=20270228).split(df, groups=df.RescuerID))
    return df.iloc[dev].reset_index(drop=True)


def photo_risk_metrics(directory):
    # The photo term must pass the same gate here, with its weights fitted away from the scored rescuers.
    df = development_rows()
    y = (df.AdoptionSpeed >= 3).to_numpy(dtype=int)
    saved = dict(np.load(directory / 'photo_risk.npz'))
    saved['with_photo'] = np.where(df.PhotoAmt.to_numpy() > 0, saved['with_photo'], saved['profile'])
    head = json.loads((APP / 'models/photo_model.json').read_text(encoding='utf-8')).get('risk_head')
    gain = roc_auc_score(y, saved['with_photo']) - roc_auc_score(y, saved['profile'])
    assert head is None or gain >= 0.005
    return dict(brier=brier_score_loss(y, saved['with_photo']), profile=roc_auc_score(y, saved['profile']), with_photo=roc_auc_score(y, saved['with_photo']), gain=gain)


def risk_metrics(directory):
    df = development_rows()
    y = (df.AdoptionSpeed >= 3).to_numpy(dtype=int)
    pred = dict(np.load(directory / 'risk_oof.npz'))
    metrics = {}
    for name, prob in pred.items():
        assert len(y) == len(prob) and np.isfinite(prob).all()
        ece = np.abs(np.bincount(np.minimum((prob*10).astype(int), 9), weights=y-prob)).sum()/len(y)
        order = np.argsort(-prob, kind='stable')
        metrics[name] = dict(roc_auc=roc_auc_score(y,prob), average_precision=average_precision_score(y,prob),
                             brier=brier_score_loss(y,prob), ece_10=float(ece),
                             top_decile_hits=int(y[order[:len(y)//10]].sum()))
    report = sponsor_js(df, y, pred['LightGBM + Text Blend'], df.RescuerID.to_numpy())
    return dict(n=len(df), rescuers=df.RescuerID.nunique(), positives=int(y.sum()), models=metrics, sponsor_js=report)


def photo_metrics(directory):
    df = pd.read_csv(DATA / 'petfinder-pawpularity-score/train.csv')
    y = df.Pawpularity.to_numpy()
    records = [dict(np.load(directory / f'split_{i}.npz')) for i in range(5)]
    idx = np.concatenate([p['idx'] for p in records])
    np.testing.assert_array_equal(np.sort(idx), np.arange(len(y)))
    groups = set()
    for p in records:
        assert not groups.intersection(p['groups'])
        groups.update(p['groups'])
    metrics = {}
    for key in ('prior','ridge','lgb','pred'):
        def values(p):
            return p[key][:,0]*100 if key == 'pred' else p[key]
        scores = np.concatenate([values(p) for p in records])
        metrics[key] = dict(rmse=root_mean_squared_error(y[idx], scores),
                            spearman=float(spearmanr(y[idx],scores).statistic),
                            fold_rmse=[root_mean_squared_error(y[p['idx']],values(p)) for p in records])
    for key in ('prior','ridge','lgb'):
        assert np.all(np.array(metrics['pred']['fold_rmse']) < metrics[key]['fold_rmse'])
    # Align every prediction with its original row before slicing by composition.
    ordered = scores[np.argsort(idx)]
    residual = ordered - y
    slices = {'overall': np.ones(len(y), dtype=bool), 'score_80_plus': y >= 80,
              'score_under_20': y < 20}
    slices.update({col: df[col].to_numpy() == 1 for col in df if col not in ('Id','Pawpularity')})
    errors = {}
    for label, mask in slices.items():
        if not mask.any():
            continue
        r = residual[mask]
        errors[label] = dict(n=int(mask.sum()), bias=float(r.mean()), mae=float(abs(r).mean()),
                             median_absolute=float(np.median(abs(r))), rmse=float(np.sqrt(np.mean(r*r))),
                             p90_absolute=float(np.quantile(abs(r), .9)))
    return dict(n=len(y), photo_groups=len(groups), models=metrics, errors=errors,
                pearson=float(np.corrcoef(ordered,y)[0,1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory.resolve()
    book = nbformat.read(ROOT / 'notebooks/petfinder_fundraising_model.ipynb', as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count and not any(o.output_type == 'error' for o in cell.outputs)
    head = json.loads((APP / 'models/encoder/head.json').read_text(encoding='utf-8'))
    for name in ['adoption_risk_model.json', 'labels.json', 'photo_model.json']:
        run_file, app_file = directory / 'models' / name, APP / 'models' / name
        assert json.loads(run_file.read_text(encoding='utf-8')) == json.loads(app_file.read_text(encoding='utf-8')), name
    for name in [*head['parts'], 'head.json', 'heads.bin']:
        assert digest(directory / 'models/encoder' / name) == digest(APP / 'models/encoder' / name), name
    assert digest(directory / 'parity_reference.json') == digest(DATA / 'parity_reference.json')
    risk = risk_metrics(directory)
    output = next(c for c in book.cells if 'sponsor-replay' in c.metadata.get('tags', []))
    lines = [' '.join(l.split()) for o in output.outputs if o.output_type=='stream' for l in o.text.splitlines()]
    for row in risk['sponsor_js']:
        label = 'Risk' if row['policy']=='risk' else 'Risk per RM'
        prefix = f"{row['rm']} {label} {row['pools']} {row['net']} {row['longNet']} "
        suffix = f" {row['covered']} {row['longCovered']}"
        assert any(line.startswith(prefix) and line.endswith(suffix) for line in lines), row
    check_quoted_figures(directory, (ROOT / 'submission/writeup.md').read_text(encoding='utf-8'),
                         (APP / 'index.html').read_text(encoding='utf-8'),
                         ''.join(o.text for o in output.outputs if o.output_type == 'stream'))
    # Current claims must be based on grouped development validation, never the previously viewed holdout.
    def printed(tag):
        cell = next(c for c in book.cells if tag in c.metadata.get('tags', []))
        return ''.join(o.text for o in cell.outputs if o.output_type == 'stream')
    writeup = (ROOT / 'submission/writeup.md').read_text(encoding='utf-8')
    assert len(writeup.split()) <= 1500
    assert not any('locked-holdout' in c.metadata.get('tags', []) for c in book.cells)
    assert 'viewed twice during development' in writeup and 'untouched test' in writeup
    risk_auc = risk['models']['LightGBM + Text Blend']['roc_auc']
    risk_brier = risk['models']['LightGBM + Text Blend']['brier']
    assert f'**{risk_auc:.3f}** | **{risk_brier:.3f}**' in writeup
    photo_auc = photo_risk_metrics(directory)['with_photo']
    photo_brier = photo_risk_metrics(directory)['brier']
    assert f'| Profile plus photo risk (cross-fitted) | {photo_auc:.3f} | {photo_brier:.3f} |' in writeup
    assert f'it added {photo_risk_metrics(directory)["gain"]:.3f} ROC-AUC' in writeup
    photo_stat = photo_metrics(directory)['models']['pred']
    assert f"**{photo_stat['rmse']:.2f}** | **{photo_stat['spearman']:.3f}**" in writeup
    # The notebook itself must have written the shipped network, for the input the app gives it.
    code_output = ''.join(o.text for c in book.cells if c.cell_type == 'code' for o in c.outputs if o.output_type == 'stream')
    heads_sha = digest(APP / 'models/encoder/heads.bin')
    for sha in (head['sha256'], heads_sha):
        assert f'sha256 {sha}' in code_output, 'the notebook did not produce the shipped network'
    shipped = json.loads((APP / 'models/photo_model.json').read_text(encoding='utf-8'))
    app_id = re.search(r"PHOTO_PREPROCESS_ID = '([^']+)'", (APP / 'src/inference.js').read_text(encoding='utf-8')).group(1)
    assert shipped['preprocess'] == app_id
    # Every tip row in the writeup must repeat the notebook's table.
    tip_names = {'Collage': 'Collage', 'Info': 'Text over the photo', 'Occlusion': 'Something blocking the pet', 'Near': 'Pet small in the frame',
                 'Eyes': 'Eyes not visible', 'Face': 'Face not visible', 'Blur': 'Blurry'}
    on = {t['label'] for t in shipped['tips']} | ({'Blur'} if 'blur_calibrator' in shipped else set())
    for label, words in tip_names.items():
        precision, recall = re.search(rf'^{label}\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s+\d+', code_output, re.M).groups()
        assert (f'| {words} | {precision} | {recall} |' in writeup) == (label in on), (label, precision, recall)
    # Status documents must describe the same shipped network.
    for name in ('README.md', 'PROGRESS.md', 'HANDOFF.md'):
        text = (ROOT / name).read_text(encoding='utf-8')
        assert heads_sha[:12] in text and f"{photo_stat['rmse']:.2f}" in text, f'{name} describes another photo model'
    # Recompute the two food-budget summaries from the notebook's three grouped development replays.
    food_text = printed('food-months')
    rows = re.findall(r'\s+(42|2026|2027)\s+(earlier rule|cut-offs)\s+(\d+)\s+[\d.]+\s+([\d.]+)', food_text)
    summaries = {}
    for rule in ('earlier rule', 'cut-offs'):
        chosen = [(int(total), float(long_cover)) for _, name, total, long_cover in rows if name == rule]
        assert len(chosen) == 3
        summaries[rule] = (round(sum(x[0] for x in chosen) / 3), round(sum(x[1] for x in chosen) / 3, 1))
    old_budget, old_cover = summaries['earlier rule']
    new_budget, new_cover = summaries['cut-offs']
    assert f'RM {old_budget:,}' in writeup and f'{old_cover:.1f}%' in writeup
    assert f'RM {new_budget:,}' in writeup and f'{new_cover:.1f}%' in writeup
    # The app's low, typical and high marks are the quarters of the held-out photo scores.
    held = np.concatenate([np.load(directory / f'split_{i}.npz')['pred'][:, 0] * 100 for i in range(5)])
    marks = ', '.join(str(round(float(q))) for q in np.quantile(held, [.25, .75]))
    assert f'const PAW_BANDS = [{marks}];' in (APP / 'src/main.js').read_text(encoding='utf-8'), marks
    # The group notes in the app must repeat the notebook's group table.
    table = next(''.join(o.text for o in c.outputs if o.output_type == 'stream') for c in book.cells
                 if c.cell_type == 'code' and 'groups_check' in c.source)
    checks_js = (APP / 'src/checks.js').read_text(encoding='utf-8')
    for name, label in (('No photo listed', 'Listings without a photo'), ('Chinese characters', 'Descriptions with Chinese characters'),
                        ('Malay words', 'Descriptions with Malay words')):
        actual, predicted, auc = re.search(rf'{name}\s+\d+\s+([\d.]+)\s+([\d.]+)\s+-?[\d.]+\s+([\d.]+)', table).groups()
        js = re.search(rf"label: '{label}', actual: ([\d.]+), predicted: ([\d.]+), auc: ([\d.]+)", checks_js).groups()
        assert (f'{float(actual):.1f}', f'{float(predicted):.1f}', f'{float(auc):.3f}') == js, (name, actual, predicted, auc, js)
    # The photo range check only warns, so it must flag few pet photos. Its non-pet rate is recorded, not required.
    meta = json.loads((APP / 'models/photo_model.json').read_text(encoding='utf-8'))
    assert len(meta['outputs']) == meta['out_of_range']['index'] + 1
    pets, others = map(float, re.search(r'rejects ([\d.]+)% of \d+ held-out pet photos and ([\d.]+)%', ''.join(
        o.text for c in book.cells if c.cell_type == 'code' for o in c.outputs if o.output_type == 'stream')).groups())
    assert pets <= 2, (pets, others)
    files = [p for p in sorted(APP.rglob('*')) if p.is_file()] + [ROOT/'notebooks/petfinder_fundraising_model.ipynb']
    result = dict(adoption=risk, photo=photo_metrics(directory), photo_risk=photo_risk_metrics(directory), payload=sizes(),
                  sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
