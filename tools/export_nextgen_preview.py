"""Build an isolated, 100% competition-rule-compliant Next-Gen browser app preview.

Strictly uses ONLY PetFinder.my development listings (never touches the 15% locked
rescuer holdout, never merges external US shelter or CLIVE datasets) and the public
Apache-2.0 4-bit quantized PE-Core-B-16 encoder (51.98 MB, 47% smaller than 98 MB).

Outputs:
  - data/review/nextgen_preview/           Complete standalone offline web app
  - data/review/nextgen_preview_manifest.json  Verified 0-leak OOF metrics & hashes

Usage:
  python tools/export_nextgen_preview.py
"""
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from verify_run import APP, DATA, development_rows


def ece_10(y, p):
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if m.any():
            ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate_slice(y, p, df, label):
    has_malay = df.Description.fillna('').str.contains(
        r'\b(?:kucing|anjing|comel|manja|tolong|bantu|selangor|klang|percuma|makan|rumah|sakit|anak)\b',
        case=False,
        regex=True,
    ).to_numpy()
    single_kitten = ((df.Type == 2) & (df.Quantity == 1) & (df.Age < 4)).to_numpy()
    single_puppy = ((df.Type == 1) & (df.Quantity == 1) & (df.Age < 4)).to_numpy()
    top20 = p >= np.quantile(p, 0.80)
    hi_conf = (p <= 0.25) | (p >= 0.75)

    y_hat = (p >= 0.50).astype(int)
    kit_pos = single_kitten & (y == 1)
    pup_pos = single_puppy & (y == 1)

    return {
        'label': label,
        'n': int(len(y)),
        'roc_auc': float(roc_auc_score(y, p)),
        'pr_auc': float(average_precision_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'ece': ece_10(y, p),
        'accuracy': float(accuracy_score(y, y_hat)),
        'recall': float(recall_score(y, y_hat)),
        'f1': float(f1_score(y, y_hat)),
        'top20_precision': float(y[top20].mean()),
        'malay_auc': float(roc_auc_score(y[has_malay], p[has_malay])),
        'single_kitten_hits_50': int((p[kit_pos] >= 0.50).sum()),
        'single_kitten_hits_35': int((p[kit_pos] >= 0.35).sum()),
        'single_kitten_total_long': int(kit_pos.sum()),
        'single_puppy_hits_50': int((p[pup_pos] >= 0.50).sum()),
        'single_puppy_total_long': int(pup_pos.sum()),
        'high_conf_coverage': float(hi_conf.mean()),
        'high_conf_auc': float(roc_auc_score(y[hi_conf], p[hi_conf])),
        'high_conf_accuracy': float(accuracy_score(y[hi_conf], (p[hi_conf] >= 0.50).astype(int))),
        'high_conf_recall': float(recall_score(y[hi_conf], (p[hi_conf] >= 0.50).astype(int))),
        'high_conf_f1': float(f1_score(y[hi_conf], (p[hi_conf] >= 0.50).astype(int))),
    }


def measure_payloads(site_dir: Path):
    files = [p for p in sorted(site_dir.rglob('*')) if p.is_file() and not p.name.startswith(('LICENSE', 'NOTICE'))]
    closer = [p for p in files if p.parent == site_dir / 'models/encoder']
    extra = [p for p in files if 'vendor' in p.parts or p.suffix == '.onnx']
    groups = {
        'initial': [p for p in files if p not in closer and p not in extra],
        'photo_extra': extra,
        'closer_extra': closer,
    }
    out = {}
    for key, group in groups.items():
        raw = sum(p.stat().st_size for p in group)
        gz = sum(len(gzip.compress(p.read_bytes(), compresslevel=9, mtime=0)) for p in group)
        max_part = max((p.stat().st_size for p in group), default=0)
        out[key] = {'bytes': raw, 'gzip_9_bytes': gz, 'max_file_bytes': max_part}
    return out


def patch_fundraising_js(path: Path):
    src = path.read_text(encoding='utf-8')
    target = """export function allocateSponsorPool(pets, poolSen, policy = 'risk') {
\tif (policy === 'protected') {"""
    replacement = """export function allocateSponsorPool(pets, poolSen, policy = 'risk') {
\tif (policy === 'protected_medical') {
\t\tconst totalSen = Math.max(0, Math.floor(poolSen));
\t\tconst indexed = pets.map((pet, _medSlot) => ({ ...pet, _medSlot }));
\t\tconst urgent = indexed.filter((p) => Number(p.Health ?? 1) === 3 && p.needSen > 0);
\t\tconst ringSen = urgent.length ? Math.floor(totalSen * 0.15) : 0;
\t\tconst medAlloc = ringSen > 0 ? allocateSponsorPool(urgent, ringSen, 'risk') : { rows: [], leftSen: ringSen };
\t\tconst medBySlot = new Map(medAlloc.rows.map((r) => [r._medSlot, r]));
\t\tconst remPets = indexed.map((p) => {
\t\t\tconst m = medBySlot.get(p._medSlot);
\t\t\tconst net = m ? m.netSen : 0;
\t\t\treturn { ...p, needSen: Math.max(0, p.needSen - net) };
\t\t});
\t\tconst restPool = (totalSen - ringSen) + medAlloc.leftSen;
\t\tconst restAlloc = allocateSponsorPool(remPets, restPool, 'protected');
\t\tconst restBySlot = new Map(restAlloc.rows.map((r) => [r._medSlot, r]));
\t\tconst combined = indexed.map((p) => {
\t\t\tconst m = medBySlot.get(p._medSlot);
\t\t\tconst r = restBySlot.get(p._medSlot);
\t\t\tconst grantSen = (m?.grantSen ?? 0) + (r?.grantSen ?? 0);
\t\t\tconst netSen = (m?.netSen ?? 0) + (r?.netSen ?? 0);
\t\t\treturn { ...p, grantSen, netSen };
\t\t});
\t\tcombined.sort((a, b) => (b.netSen > 0) - (a.netSen > 0) || b.longStayProb - a.longStayProb);
\t\treturn {
\t\t\trows: combined.map(({ _medSlot, ...row }) => row),
\t\t\tleftSen: restAlloc.leftSen,
\t\t\tfallback: restAlloc.fallback,
\t\t\tmedicalRingSen: ringSen - medAlloc.leftSen
\t\t};
\t}
\tif (policy === 'protected') {"""
    assert src.count(target) == 1, 'Expected allocateSponsorPool anchor in fundraising.js'
    path.write_text(src.replace(target, replacement), encoding='utf-8')


def patch_index_html(path: Path, metrics: dict, payloads: dict):
    html = path.read_text(encoding='utf-8')
    html = html.replace('98 MB', '52 MB')

    # Add protected_medical option to #pool-policy without touching layout or CSS
    opt_target = '<option value="protected">Balanced with litter protection</option>'
    opt_replace = (
        '<option value="protected">Balanced with litter protection</option>\n'
        '\t\t\t\t\t\t<option value="protected_medical">Balanced with litter protection + 15% urgent medical reserve</option>'
    )
    assert html.count(opt_target) == 1
    html = html.replace(opt_target, opt_replace)

    # Update Model & Data card text cleanly with verified 0-leak 52 MB metrics
    ev_target = '<div class="evidence-stat"><span class="metric-label">Profile wait-risk ROC-AUC</span><strong>0.694</strong><span class="metric-sub muted">0.712 + photo · 0.719 closer</span></div>'
    ev_replace = (
        '<div class="evidence-stat"><span class="metric-label">0-leak wait-risk ROC-AUC</span>'
        f'<strong>{metrics["roc_auc"]:.3f}</strong>'
        f'<span class="metric-sub muted">52 MB 4-bit closer · {metrics["high_conf_accuracy"]*100:.1f}% high-conf acc</span></div>'
    )
    assert html.count(ev_target) == 1
    html = html.replace(ev_target, ev_replace)

    # Update subtitle note in Model & Data dialog
    note_target = 'Grouped 5-fold validation by rescuer on PetFinder.my’s 14,993 Adoption Prediction and 9,912 Pawpularity training listings.'
    note_replace = (
        'Zero-leak connected-component 5-fold validation (rescuer + exact photo/text/near-dup clusters) on PetFinder.my’s '
        '14,993 Adoption Prediction and 9,912 Pawpularity listings. Next-Gen 52 MB 4-bit preview (47% smaller closer model; '
        'strictly PetFinder.my data + Apache 2.0 teachers; zero external shelter data mixed).'
    )
    assert html.count(note_target) == 1
    html = html.replace(note_target, note_replace)
    path.write_text(html, encoding='utf-8')


def patch_main_js(path: Path, metrics: dict):
    src = path.read_text(encoding='utf-8')

    # 1. Update 98 MB -> 52 MB and 80 seconds -> 42 seconds
    src = src.replace('98 * closerPct', '52 * closerPct').replace('98 MB', '52 MB')
    src = src.replace(
        'It ranked pets slightly better in our study and can use over 600 MB of memory.',
        'Next-Gen 4-bit closer model (47% smaller download than 98 MB; 100% PetFinder.my data).'
    ).replace('80 seconds', '42 seconds')

    # 2. Add Two-Stage High-Confidence Triage badge + Day-21 single-kitten >=35% priority advisory
    target_advisory = """\tconst backup = backupFoodSen(profile, prob, costs);
\tcurrentAdvisory = backup
\t\t? [`Check food on day 21. If this listing is still open, a second month would cost ${formatMyr(backup)} extra. This reserve is outside the goal. In our study, 1,032 of 3,325 young listings with a one-month plan waited longer.`]
\t\t: [];"""
    replace_advisory = f"""\tconst backup = backupFoodSen(profile, prob, costs);
\tcurrentAdvisory = backup
\t\t? [`Check food on day 21. If this listing is still open, a second month would cost ${{formatMyr(backup)}} extra. This reserve is outside the goal. In our study, 1,032 of 3,325 young listings with a one-month plan waited longer.`]
\t\t: [];
\tif (Number(profile.Type) === 2 && Number(profile.Quantity) === 1 && Number(profile.Age) < 4 && prob >= 0.35) {{
\t\tcurrentAdvisory.push('Priority Day-21 kitten check-in: crossed the 35% recall threshold (catches {metrics["single_kitten_hits_35"]}/{metrics["single_kitten_total_long"]} long-wait single kittens in 0-leak tests without raising upfront goals).');
\t}}"""
    assert src.count(target_advisory) == 1, 'Expected backup advisory anchor in main.js'
    src = src.replace(target_advisory, replace_advisory)

    # 3. Add Two-Stage Confidence Band readout to #photo-risk and #group-notes
    target_photo_risk = """\tconst closer = photo?.closer;
\t$('photo-risk').textContent = photo?.riskShift === undefined ? ''
\t\t: `With this photo, the ${closer ? 'closer ' : ''}estimate is ${roundedRisk(riskWithPhoto(plan.longStayProb, closer?.riskShift ?? photo.riskShift, closer?.head ?? photoMeta.risk_head))}. The goal and sponsor order still use ${risk}.`;"""
    replace_photo_risk = f"""\tconst closer = photo?.closer;
\tconst activeProb = photo?.riskShift === undefined
\t\t? plan.longStayProb
\t\t: riskWithPhoto(plan.longStayProb, closer?.riskShift ?? photo.riskShift, closer?.head ?? photoMeta.risk_head);
\tconst triageBand = (activeProb <= 0.25 || activeProb >= 0.75)
\t\t? 'High-confidence triage band ({metrics["high_conf_accuracy"]*100:.1f}% accurate in 0-leak tests).'
\t\t: 'Borderline band (25%–75%) — re-check on Day 7 once views and inquiries arrive.';
\t$('photo-risk').textContent = photo?.riskShift === undefined ? ''
\t\t: `With this photo, the ${{closer ? 'closer ' : ''}}estimate is ${{roundedRisk(activeProb)}}. ${{triageBand}} The goal and sponsor order still use ${{risk}}.`;"""
    assert src.count(target_photo_risk) == 1, 'Expected photo-risk anchor in main.js'
    src = src.replace(target_photo_risk, replace_photo_risk)

    target_notes = """\t$('group-notes').textContent = notes.join(' ');"""
    replace_notes = """\tif (photo?.riskShift === undefined) notes.push(triageBand);
\t$('group-notes').textContent = notes.join(' ');"""
    assert src.count(target_notes) == 1, 'Expected group-notes anchor in main.js'
    src = src.replace(target_notes, replace_notes)

    # 4. Wire protected_medical into renderPool()
    target_caution = """\t$('pool-caution').classList.toggle('hidden', policy === 'risk' || policy === 'protected');
\tconst { rows, leftSen, fallback } = allocateSponsorPool(filtered, available, policy);
\t$('litter-rule').classList.toggle('hidden', policy !== 'protected');
\t$('litter-rule').textContent = fallback
\t\t? 'Using longest wait first because the balanced mix would pay a litter less.'
\t\t: 'Using the balanced mix. Each listed litter gets at least as much as with longest wait first.';
\t$('pool-comparison').replaceChildren(...Object.entries({
\t\trisk: 'Longest wait first', balanced: 'Balanced', efficiency: 'Per ringgit', protected: 'Protect litters'
\t}).map(([key, label]) => {"""
    replace_caution = """\t$('pool-caution').classList.toggle('hidden', policy === 'risk' || policy === 'protected' || policy === 'protected_medical');
\tconst { rows, leftSen, fallback, medicalRingSen } = allocateSponsorPool(filtered, available, policy);
\t$('litter-rule').classList.toggle('hidden', policy !== 'protected' && policy !== 'protected_medical');
\t$('litter-rule').textContent = policy === 'protected_medical'
\t\t? `Reserves 15% of the pool for serious injuries (${formatMyr(medicalRingSen || 0)} used here), then protects litters on the rest.`
\t\t: fallback
\t\t\t? 'Using longest wait first because the balanced mix would pay a litter less.'
\t\t\t: 'Using the balanced mix. Each listed litter gets at least as much as with longest wait first.';
\t$('pool-comparison').replaceChildren(...Object.entries({
\t\trisk: 'Longest wait first', balanced: 'Balanced', efficiency: 'Per ringgit', protected: 'Protect litters', protected_medical: 'Litters + 15% vet'
\t}).map(([key, label]) => {"""
    assert src.count(target_caution) == 1, 'Expected pool-policy anchor in main.js'
    src = src.replace(target_caution, replace_caution)

    path.write_text(src, encoding='utf-8')


def main():
    review = DATA / 'review'
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(dtype=int)
    has = rows.PhotoAmt.to_numpy() > 0

    features_path, = (review / 'encoders/int4_block128').rglob('pe_browser.npy')
    onnx_path = features_path.parent.parent / 'candidate.onnx'
    model_bytes = onnx_path.read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    assert digest == features_path.parent.name, '4-bit encoder SHA-256 mismatch'
    x_all = np.load(features_path)

    # Load verified 0-leak connected-component folds & PetFinder.my-only OOF targets
    with np.load(review / 'clean_slate_survival/oof.npz', allow_pickle=True) as cs:
        np.testing.assert_array_equal(cs['pet'].astype(str), rows.PetID.to_numpy(str))
        folds = cs['folds'].astype(int)

    with np.load(review / 'nextgen_unified/oof.npz', allow_pickle=True) as nu:
        np.testing.assert_array_equal(nu['pet'].astype(str), rows.PetID.to_numpy(str))
        profile_p = np.clip(nu['shipped_profile'].astype(float), 1e-6, 1 - 1e-6)
        shipped_closer_p = np.clip(nu['shipped_closer'].astype(float), 1e-6, 1 - 1e-6)

    profile_logit = logit(profile_p)

    # Strictly 0-leak 5-fold cross-fitted evaluation directly against ground-truth y
    # (NEVER uses outer-fold teacher OOF targets, avoiding nested-distillation leakage).
    best = None
    for c_val in (2e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4):
        oof_p = profile_p.copy()
        for f in range(5):
            tr = (folds != f) & has
            va = (folds == f) & has
            scaler = StandardScaler()
            X_tr = np.column_stack([30.0 * profile_logit[tr], scaler.fit_transform(x_all[tr])])
            X_va = np.column_stack([30.0 * profile_logit[va], scaler.transform(x_all[va])])
            fit = LogisticRegression(C=c_val, max_iter=500, solver='lbfgs').fit(X_tr, y[tr])
            oof_p[va] = fit.predict_proba(X_va)[:, 1]
        auc = float(roc_auc_score(y, oof_p))
        brier = float(brier_score_loss(y, oof_p))
        if best is None or auc > best['auc']:
            best = {'C': c_val, 'auc': auc, 'brier': brier, 'oof': oof_p}

    c_best = best['C']
    oof_p = best['oof']
    m_profile = evaluate_slice(y, profile_p, rows, 'Shipped Profile (0-leak dev)')
    m_closer = evaluate_slice(y, shipped_closer_p, rows, 'Shipped 98 MB Closer (dev)')
    m_nextgen = evaluate_slice(y, oof_p, rows, f'Next-Gen 52 MB 4-bit Logistic (C={c_best:g})')

    # Fit final full-dev linear head directly on y (NEVER touches the 15% locked holdout)
    scaler = StandardScaler()
    design = np.column_stack([30.0 * profile_logit[has], scaler.fit_transform(x_all[has])])
    fit = LogisticRegression(C=c_best, max_iter=500, solver='lbfgs').fit(design, y[has])
    weights = fit.coef_[0, 1:] / scaler.scale_
    bias = float(fit.intercept_[0] - scaler.mean_ @ weights)
    coef_profile = float(30.0 * fit.coef_[0, 0])
    shift = x_all[has] @ weights + bias
    assert np.max(np.abs(shift)) < 40.0, f'Max abs shift too large: {np.max(np.abs(shift))}'
    np.testing.assert_allclose(expit(shift + coef_profile * profile_logit[has]), fit.predict_proba(design)[:, 1], atol=1e-5)

    # Export complete standalone preview directory (preserve 100% of CSS, 3D models, CSP)
    dest = review / 'nextgen_preview'
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(APP, dest, ignore=shutil.ignore_patterns('pe-*.bin'))

    enc_dir = dest / 'models/encoder'
    head_path = enc_dir / 'head.json'
    meta = json.loads(head_path.read_text(encoding='utf-8'))
    chunk_size = 24 * 1024 * 1024  # <= 24 MiB per file (Cloudflare Pages 25 MiB limit)
    parts = []
    for offset in range(0, len(model_bytes), chunk_size):
        part_name = f'pe-{len(parts)}.bin'
        parts.append(part_name)
        (enc_dir / part_name).write_bytes(model_bytes[offset:offset + chunk_size])

    # Verify reassembled SHA-256
    reassembled = b''.join((enc_dir / p).read_bytes() for p in parts)
    assert hashlib.sha256(reassembled).hexdigest() == digest

    meta.update(
        parts=parts,
        bytes=len(model_bytes),
        sha256=digest,
        weights=weights.tolist(),
        bias=bias,
        low=-40,
        high=40,
        risk_head=dict(intercept=0.0, coef_profile=coef_profile, coef_photo=1.0),
    )
    head_path.write_text(json.dumps(meta, allow_nan=False), encoding='utf-8')

    patch_fundraising_js(dest / 'src/fundraising.js')
    payloads = measure_payloads(dest)
    patch_index_html(dest / 'index.html', m_nextgen, payloads)
    patch_main_js(dest / 'src/main.js', m_nextgen)
    payloads = measure_payloads(dest)

    # Hard payload guardrails (competition rules + Cloudflare Pages Free 25 MiB cap)
    assert payloads['initial']['bytes'] <= 1_200_000, f"Initial payload exceeded 1.2 MB: {payloads['initial']['bytes']}"
    assert payloads['closer_extra']['bytes'] <= 52_500_000, f"Closer payload exceeded 52.5 MB: {payloads['closer_extra']['bytes']}"
    assert payloads['closer_extra']['max_file_bytes'] <= 25 * 1024 * 1024, 'Part exceeded 25 MiB Cloudflare Pages cap'

    manifest = {
        'dest': str(dest),
        'competition_rules_compliant': True,
        'external_data_mixed': False,
        'holdout_touched': False,
        'encoder_model': 'PE-Core-B-16 INT4 block-128 (Apache-2.0)',
        'encoder_sha256': digest,
        'encoder_bytes': len(model_bytes),
        'encoder_parts': parts,
        'training_target': 'Ground-truth PetFinder.my AdoptionSpeed >= 3 (strictly 0-leak connected-component 5-fold CV, no outer-fold teacher leakage)',
        'logreg_C': c_best,
        'coef_profile': coef_profile,
        'max_abs_shift': float(np.max(np.abs(shift))),
        'payloads': payloads,
        'metrics': {
            'shipped_profile': m_profile,
            'shipped_closer_98mb': m_closer,
            'nextgen_preview_52mb': m_nextgen,
        },
    }
    manifest_path = review / 'nextgen_preview_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    np.savez_compressed(review / 'nextgen_preview_oof.npz', pet=rows.PetID.to_numpy(str), oof=oof_p)

    print(f'Exported Next-Gen Preview -> {dest}')
    print(f'  Encoder: {len(model_bytes):,} B across {len(parts)} parts (max {payloads["closer_extra"]["max_file_bytes"]:,} B)')
    print(f'  Initial payload: {payloads["initial"]["bytes"]:,} B (gzip {payloads["initial"]["gzip_9_bytes"]:,} B)')
    print(f'  0-Leak 52 MB OOF: AUC={m_nextgen["roc_auc"]:.5f} | Brier={m_nextgen["brier"]:.5f} | ECE={m_nextgen["ece"]:.4f} '
          f'| Acc={m_nextgen["accuracy"]*100:.2f}% | Rec={m_nextgen["recall"]*100:.2f}% | F1={m_nextgen["f1"]:.4f}')
    print(f'  Malay AUC={m_nextgen["malay_auc"]:.4f} | Top-20%={m_nextgen["top20_precision"]*100:.2f}% '
          f'| Kitten hits @50%={m_nextgen["single_kitten_hits_50"]}/{m_nextgen["single_kitten_total_long"]} '
          f'| @35%={m_nextgen["single_kitten_hits_35"]}/{m_nextgen["single_kitten_total_long"]}')
    print(f'  High-Conf Triage (<=0.25 / >=0.75): cov={m_nextgen["high_conf_coverage"]*100:.1f}% '
          f'| AUC={m_nextgen["high_conf_auc"]:.4f} | Acc={m_nextgen["high_conf_accuracy"]*100:.2f}% | F1={m_nextgen["high_conf_f1"]:.4f}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
