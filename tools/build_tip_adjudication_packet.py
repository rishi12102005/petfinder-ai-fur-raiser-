"""Build a blinded, group-reserved real-photo annotation packet for fresh evaluation.

The packet contains aliases and image references only. Legacy labels and alias-to-ID mapping are
kept in a separate internal key. The script does not alter, move, or copy source images.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REAL = DATA / "training_v2" / "real"
PAW_IMAGES = DATA / "petfinder-pawpularity-score" / "train"
OUT = DATA / "review" / "tip_label_study_v1"
TARGETS = ["Blur", "Occlusion", "Info", "Collage"]
SEED = 20261221
QUOTAS = {"Blur": 150, "Occlusion": 100, "Info": 100, "Collage": 100}


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite annotation packet: {OUT}")
    table = pd.read_csv(REAL / "tables" / "pawpularity_train.csv", dtype={"Id": str})
    groups = pd.read_csv(REAL / "near_duplicate_groups.csv", dtype={"Id": str, "near_duplicate_group": str})
    if table.Id.duplicated().any() or groups.Id.duplicated().any() or set(table.Id) != set(groups.Id):
        raise ValueError("Source IDs do not match the group manifest exactly")
    frame = table.merge(groups, on="Id", validate="one_to_one")
    if not frame[TARGETS].isin([0, 1]).all().all():
        raise ValueError("Non-binary or missing existing tip labels")
    OUT.mkdir(parents=True)
    blind_dir = OUT / "blind_packet"
    internal_dir = OUT / "internal_do_not_share"
    blind_dir.mkdir()
    internal_dir.mkdir()
    group_rows = frame.groupby("near_duplicate_group", sort=True)
    group_label = group_rows[TARGETS].max()
    rng = np.random.default_rng(SEED)
    selected_groups: set[str] = set()
    draw_plan = {}
    draw_probabilities: dict[str, list[float]] = {str(g): [] for g in group_label.index}
    for target in TARGETS:
        quota = QUOTAS[target]
        for value in (0, 1):
            eligible = group_label.index[group_label[target].eq(value)].to_numpy(dtype=str)
            count = min(quota, len(eligible))
            picked = rng.choice(eligible, count, replace=False).tolist()
            selected_groups.update(picked)
            probability = count / len(eligible)
            for group in eligible:
                draw_probabilities[str(group)].append(probability if group in set(picked) else 0.0)
            draw_plan[f"{target}={value}"] = {"eligible_groups": int(len(eligible)), "sampled_groups": int(count)}
    # Per-group inclusion probability under the independent target-stratum draws.
    inclusion = {}
    selected = sorted(selected_groups)
    for group in selected:
        misses = 1.0
        labels = group_label.loc[group]
        for target in TARGETS:
            n = draw_plan[f"{target}={int(labels[target])}"]["sampled_groups"]
            population = draw_plan[f"{target}={int(labels[target])}"]["eligible_groups"]
            misses *= 1.0 - (n / population if population else 0.0)
        inclusion[group] = 1.0 - misses

    holdout = frame[frame.near_duplicate_group.astype(str).isin(selected)].copy()
    holdout = holdout.sort_values(["near_duplicate_group", "Id"], kind="stable")
    alias_ids = {pet_id: f"TIP-{index:05d}" for index, pet_id in enumerate(holdout.Id, 1)}
    blind_rows = []
    key_rows = []
    for row in holdout.itertuples(index=False):
        pet_id = str(row.Id)
        image = PAW_IMAGES / f"{pet_id}.jpg"
        if not image.is_file():
            raise FileNotFoundError(image)
        alias = alias_ids[pet_id]
        relative = Path("..") / ".." / ".." / "petfinder-pawpularity-score" / "train" / image.name
        blind_rows.append({"alias": alias, "image_path": relative.as_posix()})
        key_rows.append({"alias": alias, "Id": pet_id, "near_duplicate_group": str(row.near_duplicate_group),
                         **{target: int(getattr(row, target)) for target in TARGETS},
                         "legacy_pawpularity": int(row.Pawpularity),
                         "group_inclusion_probability": inclusion[str(row.near_duplicate_group)],
                         "image_sha256": hash_file(image)})
    pd.DataFrame(blind_rows).to_csv(blind_dir / "blind_image_manifest.csv", index=False)
    pd.DataFrame(key_rows).to_csv(internal_dir / "legacy_label_and_identity_key.csv", index=False)
    selected_group_set = set(selected)
    training_ids = frame.loc[~frame.near_duplicate_group.astype(str).isin(selected_group_set), "Id"].astype(str)
    training_ids.to_csv(internal_dir / "future_training_ids.csv", index=False, header=["Id"])
    with (internal_dir / "reserved_holdout_groups.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(selected) + "\n")
    source_hashes = {"pawpularity_train.csv": hash_file(REAL / "tables" / "pawpularity_train.csv"),
                     "near_duplicate_groups.csv": hash_file(REAL / "near_duplicate_groups.csv")}
    summary = {
        "study_id": "tip_label_study_v1", "seed": SEED, "group_sampling": "select groups before annotations; include all rows from every selected group",
        "targets": TARGETS, "quotas_per_target_and_binary_stratum": QUOTAS,
        "source_rows": int(len(frame)), "source_groups": int(len(group_label)),
        "reserved_groups": int(len(selected)), "reserved_rows": int(len(holdout)),
        "future_training_rows": int(len(training_ids)), "draw_plan": draw_plan,
        "source_hashes": source_hashes,
        "annotation_data_status": "not yet collected; legacy labels are sealed in internal_do_not_share and are not used as adjudicated labels",
        "future_training_rule": "exclude every reserved_holdout_groups.txt group from all future model training, threshold tuning, and model selection",
        "evaluation_weights": "use 1 / group_inclusion_probability from the internal key to account for stratified group sampling; compute design-weighted AP and report unweighted per-label counts too",
        "limitations": ["A fresh evaluation requires new blinded human labels; this packet alone is not new ground truth.",
                        "The old labels were used only to oversample rare strata and must not be shown to raters.",
                        "Two independent raters and disagreement adjudication are required for a reliability estimate."],
    }
    (OUT / "sampling_plan.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    create_workbench(blind_rows)
    print(json.dumps({"packet": str(OUT.relative_to(ROOT)), "reserved_groups": len(selected),
                      "reserved_rows": len(holdout), "future_training_rows": len(training_ids),
                      "legacy_labels_sealed": True}, indent=2))


def create_workbench(rows: list[dict[str, str]]) -> None:
    payload = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    html = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pet photo tip review</title><style>
body{font:16px system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#18201d;background:#f5f7f5}header,main{background:white;border:1px solid #d9e1dc;border-radius:14px;padding:1.25rem;margin-bottom:1rem}h1{font-size:1.4rem}img{display:block;max-width:min(100%,720px);max-height:68vh;object-fit:contain;margin:1rem auto;background:#edf0ee}fieldset{border:1px solid #d9e1dc;border-radius:10px;margin:.6rem 0;padding:.7rem}label{margin-right:1.2rem}.row{display:flex;justify-content:space-between;gap:1rem;align-items:center}button,select{font:inherit;padding:.6rem .9rem;border-radius:8px;border:1px solid #738078;background:white}button{cursor:pointer}.hint{color:#536159;font-size:.92rem}.warn{color:#8a4310}#status{font-weight:600}
</style><body><header><h1>Independent pet photo label review</h1><p>Label the visible photo only. Do not guess from the pet profile or any previous label. “Unclear” is a valid response; add a short note when useful.</p><p class="hint">Labels: Blur = noticeably out of focus/noisy, especially around eyes/face. Occlusion = an undesirable object blocks the pet. Info = added text/labels on the image. Collage = multiple photos or a digital frame. A label is “Yes” only when the issue is visible.</p><label>Rater code <select id="rater"><option value="A">A</option><option value="B">B</option></select></label> <span id="status"></span></header><main><div class="row"><strong id="alias"></strong><span id="progress"></span></div><img id="photo" alt="Pet photo to review"><form id="form"></form><p><label>Confidence <select id="confidence"><option value="high">High</option><option value="medium">Medium</option><option value="low">Low</option></select></label></p><p><label>Optional note <input id="note" maxlength="300" size="55"></label></p><div class="row"><button id="prev" type="button">Previous</button><span><button id="next" type="button">Save and next</button> <button id="export" type="button">Download labels CSV</button></span></div><p class="hint">Progress is saved in this browser on this device. Export the CSV at the end and keep each rater’s file separate.</p><p class="warn">Do not open or share the internal key. Keep all competition photos on this local computer.</p></main><script>
const rows=__ROWS__;const fields=['Blur','Occlusion','Info','Collage'];let rater='A',index=0;const key=()=>`tip-label-study-v1-${rater}`;const get=()=>JSON.parse(localStorage.getItem(key())||'{}');let answers=get();
function order(){return rows.map((_,i)=>i).sort((a,b)=>{const h=x=>{let n=2166136261;for(const c of `${rater}:${rows[x].alias}`){n^=c.charCodeAt(0);n=Math.imul(n,16777619)}return n>>>0};return h(a)-h(b)})}let seq=order();
function render(){const row=rows[seq[index]],a=answers[row.alias]||{};document.querySelector('#alias').textContent=row.alias;document.querySelector('#progress').textContent=`${index+1} / ${seq.length}`;document.querySelector('#photo').src=row.image_path;document.querySelector('#form').innerHTML=fields.map(f=>`<fieldset><legend>${f}</legend>${[['yes','Yes'],['no','No'],['unclear','Unclear']].map(([v,t])=>`<label><input type="radio" name="${f}" value="${v}" ${a[f]===v?'checked':''}> ${t}</label>`).join('')}</fieldset>`).join('');document.querySelector('#confidence').value=a.confidence||'high';document.querySelector('#note').value=a.note||'';document.querySelector('#status').textContent=`Saved ${Object.keys(answers).length} / ${rows.length}`}
function save(){const row=rows[seq[index]],v={};for(const f of fields){const e=document.querySelector(`input[name="${f}"]:checked`);if(!e){alert(`Please answer ${f} or select Unclear.`);return false}v[f]=e.value}v.confidence=document.querySelector('#confidence').value;v.note=document.querySelector('#note').value;answers[row.alias]=v;localStorage.setItem(key(),JSON.stringify(answers));return true}
document.querySelector('#rater').onchange=e=>{rater=e.target.value;answers=get();seq=order();index=0;render()};document.querySelector('#prev').onclick=()=>{save();index=Math.max(0,index-1);render()};document.querySelector('#next').onclick=()=>{if(save()){index=Math.min(seq.length-1,index+1);render()}};document.querySelector('#export').onclick=()=>{save();const head=['alias','rater',...fields,'confidence','note'];const lines=[head,...rows.filter(x=>answers[x.alias]).map(x=>[x.alias,rater,...fields.map(f=>answers[x.alias][f]),answers[x.alias].confidence,answers[x.alias].note||''])];const csv=lines.map(r=>r.map(x=>`"${String(x).replaceAll('"','""')}"`).join(',')).join('\r\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download=`tip_labels_rater_${rater}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};render();
</script></body></html>'''.replace("__ROWS__", payload)
    (OUT / "blind_packet" / "annotation_workbench.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
