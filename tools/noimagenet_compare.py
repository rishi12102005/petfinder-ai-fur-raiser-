"""Compare photo routes that use no ImageNet-linked weights (docs/NO_IMAGENET_PLAN.md).

Usage: python tools/noimagenet_compare.py check|a|b
Runs the notebook's own functions, folds and tip rule. Writes only to data/review/noimagenet/.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/review/noimagenet'
SHIPPED = ROOT / 'data/review/student_run/photo_risk.npz'
SLOW = ROOT / 'data/review/slow_risk_run/slow_oof.npz'

PE_EMBED = '''# Frozen encoder: PE-Core-B16 only
@torch.no_grad()
def embed(*sets):
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from timm.models.eva import checkpoint_filter_fn
    state = load_file(hf_hub_download('timm/PE-Core-B-16', 'open_clip_model.safetensors',
                                      revision='0038414f37721c5eafc1a5e0da802d291c909de3'))
    state = {k.removeprefix('visual.trunk.'): v for k, v in state.items() if k.startswith('visual.')}
    net = timm.create_model('vit_pe_core_base_patch16_224', pretrained=False, num_classes=0)
    state = checkpoint_filter_fn(state, net)
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith('head.')})
    net = net.to(DEVICE).eval()
    out = []
    for pixels in sets:
        rows = []
        for i in range(0, len(pixels), 128):
            x = torch.from_numpy(np.array(pixels[i:i + 128])).to(DEVICE).permute(0, 3, 1, 2).float() / 255
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                rows.append(net((x - 0.5) / 0.5).float().cpu().numpy())
        e = np.concatenate(rows)
        out.append((e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32))
    return out

'''


def load_space():
    """Data, folds and risk helpers from the notebook, without retraining the profile model."""
    (RUN / 'models').mkdir(parents=True, exist_ok=True)
    os.environ['PETFINDER_RUN_DIR'] = str(RUN)
    os.environ.pop('PETFINDER_CLEAN_TABLES', None)
    os.chdir(ROOT / 'notebooks')
    book = json.loads((ROOT / 'notebooks/petfinder_fundraising_model.ipynb').read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in book['cells'] if c['cell_type'] == 'code']
    space = {'__name__': 'notebook'}

    def find(text):
        return next(s for s in cells if text in s)

    def run(code, label):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, label, 'exec'), space)
        print('ran', label, flush=True)

    for text in ('KAGGLE_INPUT = ', 'def build_adoption_features', 'def find_csv'):
        run(find(text), text)
    recipe = find('def fit_blend(')
    run(recipe[:recipe.index("names = ['Constant'")], 'recipe')
    run('from sklearn.linear_model import LogisticRegression\n', 'imports')
    food = find('def rescuer_weights')
    start = food.index('_, rescuer = np.unique')
    run(food[start:food.index('\ngain = ', start)], 'rescuers')
    return space, find, run


def risk_scores(space, shift):
    """Notebook's 30-day stack and 100-day stack for one photo shift per development listing."""
    np = space['np']
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    folds, adopt = space['folds'], space['adopt_df']
    month, slow = space['y_adopt'], (adopt['AdoptionSpeed'] == 4).to_numpy(int)
    with np.load(SHIPPED) as z:
        profile = z['profile']
    with np.load(SLOW) as z:
        slow_raw = z['raw']
    low, high = np.percentile(shift[shift != 0], [1, 99])
    shift = np.clip(shift, low, high)
    pictured = adopt['PhotoAmt'].to_numpy() > 0
    out = {}
    for name, truth, base, rows in (('30 days', month, profile, np.ones(len(month), bool)),
                                    ('100 days', slow, slow_raw, pictured)):
        X = np.column_stack([logit(base), shift])
        pred, alone = np.zeros(len(truth)), np.zeros(len(truth))
        for tr, va in folds:
            use = tr[rows[tr]]
            pred[va] = LogisticRegression(C=1e6, max_iter=2000).fit(X[use], truth[use]).predict_proba(X[va])[:, 1]
            alone[va] = LogisticRegression(C=1e6, max_iter=2000).fit(X[tr, :1], truth[tr]).predict_proba(X[va, :1])[:, 1]
        if name == '100 days':
            pred = np.where(pictured, pred, alone)
        else:
            alone = base
        rng, draws = np.random.default_rng(space['SEED']), []
        for _ in range(500):
            w = space['rescuer_weights'](rng)
            draws.append(roc_auc_score(truth, pred, sample_weight=w) - roc_auc_score(truth, alone, sample_weight=w))
        out[name] = dict(auc=float(roc_auc_score(truth, pred)), gain=float(roc_auc_score(truth, pred) - roc_auc_score(truth, alone)),
                         interval=[float(v) for v in np.percentile(draws, [2.5, 97.5])])
    return out


def photo_space(space, find, run, option):
    run(find('paw_folds'), 'photo data')
    photo = find('class PhotoNet')
    photo = photo[:photo.index('\noof_net = np.zeros')]
    assert photo.count("mobilenet_v3_large(weights='DEFAULT')") == 1
    photo = photo.replace("mobilenet_v3_large(weights='DEFAULT')", 'mobilenet_v3_large(weights=None)')
    start, end = photo.index('# Frozen encoders'), photo.index('def fit_heads')
    call = 'E_paw, E_pet = embed(X_img, U_img)' if option == 'b' else 'E_paw, = embed(X_img)'
    photo = photo.replace(photo[start:end], PE_EMBED + call + "\nprint('Embeddings:', E_paw.shape, flush=True)\n\n")
    if option == 'a':  # no adoption photos needed: cut the photo file and look-alike filter
        a, b = photo.index('# Development listings'), photo.index('# Frozen encoder')
        photo = photo[:a] + photo[b:]
    run(photo, f'photo definitions ({option})')


def linear_heads(space):
    """Out-of-fold linear score and tip heads on PE features; penalties chosen inside each training fold."""
    np, torch = space['np'], space['torch']
    from sklearn.model_selection import GroupKFold
    F, y, flags, who = space['E_paw'], space['y_paw'] / 100, space['flags'], space['paw_groups']
    device = space['DEVICE']

    def ridge(tr, va, penalty):
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        X = torch.tensor((F[tr] - mu) / sd, device=device).double()
        t = torch.tensor(y[tr] - y[tr].mean(), device=device).double()
        w = torch.linalg.solve(X.T @ X + penalty * torch.eye(X.shape[1], device=device, dtype=torch.float64), X.T @ t)
        Q = torch.tensor((F[va] - mu) / sd, device=device).double()
        return np.clip((Q @ w).cpu().numpy() + y[tr].mean(), 0.01, 1)

    oof = np.zeros((len(y), space['RISK_OUT']))
    ceiling = np.zeros(len(y))
    for fold, (tr, va) in enumerate(space['paw_folds']):
        inner = [(tr[a], tr[b]) for a, b in GroupKFold(4).split(tr, groups=who[tr])]
        grid = (30, 100, 300, 1000, 3000, 10000)
        best = min(grid, key=lambda p: sum(((ridge(a, b, p) - y[b]) ** 2).sum() for a, b in inner))
        oof[va, 0] = ridge(tr, va, best)

        def loss(p):
            total = 0.0
            for a, b in inner:
                q = np.clip(space['fit_heads'](F[a], flags[a], p)(F[b]), 1e-6, 1 - 1e-6)
                total -= (flags[b] * np.log(q) + (1 - flags[b]) * np.log(1 - q)).sum()
            return total

        tip_penalty = min((100, 300, 1000, 3000, 10000), key=loss)
        oof[va, 1:] = space['fit_heads'](F[tr], flags[tr], tip_penalty)(F[va])
        ceiling[va] = space['fit_heads'](F[tr], flags[tr], space['PHOTO_PENALTY'], y[tr])(F[va])[:, 0]
        print('fold', fold + 1, 'score penalty', best, 'tip penalty', tip_penalty, flush=True)
    return oof, ceiling


def student(space):
    """Out-of-fold student started from random weights. Each split is saved and can be resumed."""
    np, torch, expit = space['np'], space['torch'], space['expit']
    n_out = space['RISK_OUT']
    oof = np.zeros((len(space['y_paw']), n_out))
    shift = np.zeros(len(space['adopt_df']))
    pet_distance, other_distance = [], []
    for fold, ((tr, va), (tr_pet, va_pet)) in enumerate(zip(space['paw_folds'], space['folds'])):
        saved = RUN / f'b_split_{fold}.npz'
        if not saved.exists():
            net, centre, _ = space['fit_shipped_model'](tr, tr_pet, space['SEED'] + fold, space['STUDENT_SEED'] + fold)
            torch.save({'state': net.state_dict(), 'range': net.range, 'centre': centre}, RUN / f'b_split_{fold}.pt')
            first = np.flatnonzero(np.isin(space['photo_row'], va_pet) & space['is_first'])
            held = np.concatenate([space['photo_features'](net, space['X_img'], va),
                                   space['photo_features'](net, space['U_img'], first)])
            others = space['photo_features'](net, space['NOT_PETS'], np.arange(len(space['NOT_PETS'])))
            np.savez(saved, pred=expit(space['photo_logits'](net, space['X_img'], va)[:, :n_out]),
                     rows=space['photo_row'][first],
                     shift=space['photo_logits'](net, space['U_img'], first)[:, n_out] - centre,
                     pet_distance=space['range_distance'](held, net.range),
                     other_distance=space['range_distance'](others, net.range))
        with np.load(saved) as z:
            oof[va], shift[z['rows']] = z['pred'], z['shift']
            pet_distance.append(z['pet_distance'])
            other_distance.append(z['other_distance'])
        print('completed split', fold + 1, 'of', len(space['paw_folds']), flush=True)
    return oof, shift, np.concatenate(pet_distance), np.concatenate(other_distance)


def main(option):
    assert option in ('check', 'a', 'b'), option
    space, find, run = load_space()
    np = space['np']
    if option == 'check':  # the shipped shift must give the published 0.712 and 0.771
        with np.load(SHIPPED) as z:
            got = risk_scores(space, z['shift'])
        print(json.dumps(got, indent=1))
        assert abs(got['30 days']['auc'] - 0.712) < 0.001 and abs(got['100 days']['auc'] - 0.771) < 0.001, got
        return
    try:
        photo_space(space, find, run, option)
        if option == 'a':
            np.save(RUN / 'pe_paw.npy', space['E_paw'])
            oof, ceiling = linear_heads(space)
            others, = space['embed'](space['NOT_PETS'])
            pet_distance, other_distance = [], []
            for tr, va in space['paw_folds']:
                fitted = space['fit_range'](space['E_paw'][tr])
                pet_distance.append(space['range_distance'](space['E_paw'][va], fitted))
                other_distance.append(space['range_distance'](others, fitted))
            pet_distance, other_distance = np.concatenate(pet_distance), np.concatenate(other_distance)
        else:
            oof, shift, pet_distance, other_distance = student(space)

        space['oof_net'] = oof
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(find('TIPS = {'), space)
        print(printed.getvalue())

        from scipy.stats import spearmanr
        y_paw, score = space['y_paw'], oof[:, 0] * 100
        rmse = lambda p, rows=slice(None): float(np.sqrt(np.mean((y_paw[rows] - p[rows]) ** 2)))
        report = dict(option=option, rmse=rmse(score), spearman=float(spearmanr(y_paw, score).statistic),
                      beats_pixels_every_fold=all(rmse(score, v) < min(rmse(space['oof_ridge'], v), rmse(space['oof_paw_lgb'], v))
                                                  for _, v in space['paw_folds']),
                      tips_passing=[t[0] for t in space['tip_table'] if t[1] >= 0.80],
                      tips=[dict(label=t[0], precision=t[1], recall=t[2]) for t in space['tip_table']])
        cut = np.percentile(pet_distance, 99)
        report['made_up_rejected'] = float((other_distance > cut).mean())
        if option == 'a':
            report['ceiling_rmse'] = rmse(ceiling * 100)
            report['ceiling_spearman'] = float(spearmanr(y_paw, ceiling).statistic)
        else:
            np.savez(RUN / 'b_shift.npz', shift=shift)
            report['risk'] = risk_scores(space, shift)
        np.savez(RUN / f'{option}_oof.npz', paw=oof)
        (RUN / f'{option}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({k: v for k, v in report.items() if k != 'tips'}, indent=1))
    finally:
        cache = space.get('CACHE')  # about 7 GB of resized photos, made by this run
        if cache and Path(cache).parent == RUN:
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == '__main__':
    main(sys.argv[1])
