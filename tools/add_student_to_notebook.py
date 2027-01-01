"""One-time edit: put the two-teacher student recipe (docs/PHOTO_PAIR_CONFIRMATION.md) into the notebook."""
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "notebooks/petfinder_fundraising_model.ipynb"

RECIPE = r'''# The shipped model is a student of two teacher networks. Teacher A is the network above. Teacher B learns the same
# targets and also learns to point the same way as the frozen encoders. The student starts from teacher A and copies
# the average of the two on augmented photos. Each split's teachers and student see only that split's training photos.
B_EPOCHS, B_LR, B_COS_WEIGHT = 12, 1.0e-3, 0.35
STUDENT_EPOCHS, STUDENT_LR, STUDENT_TIP_WEIGHT, STUDENT_SEED = 10, 4e-4, 0.10, 900

def batches_of(paw_idx, pet_idx, order, batch, steps, pool):
    """Photo batches in the order given, read ahead of the GPU. Rows below len(paw_idx) are Pawpularity photos."""
    n_paw = len(paw_idx)
    def load(rows):
        rows = np.sort(rows)
        a, b = rows[rows < n_paw], rows[rows >= n_paw] - n_paw
        return rows, torch.from_numpy(np.concatenate([X_img[paw_idx[a]], U_img[pet_idx[b]]]))
    plan = [order[k * batch:(k + 1) * batch] for k in range(steps)]
    waiting = deque(pool.submit(load, rows) for rows in plan[:QUEUE])
    for k in range(steps):
        item = waiting.popleft().result()
        if k + QUEUE < steps:
            waiting.append(pool.submit(load, plan[k + QUEUE]))
        yield item

def fit_teacher_b(paw_idx, listing_idx, seed, batch=96):
    pet_idx = np.flatnonzero(np.isin(photo_row, listing_idx) & unlike_paw & is_first)
    stayed = y_adopt[photo_row[pet_idx]].astype(np.float32)[:, None]
    own, other = cross_label(E_paw[paw_idx], paw_groups[paw_idx], E_pet[pet_idx], PHOTO_PENALTY,
                             flags[paw_idx], score=y_paw[paw_idx] / 100)
    own_risk, other_risk = cross_label(E_pet[pet_idx], groups[photo_row[pet_idx]], E_paw[paw_idx], RISK_PENALTY, stayed)
    popular = REAL_SHARE * y_paw[paw_idx, None] / 100 + (1 - REAL_SHARE) * own[:, :1]
    targets = np.concatenate([np.hstack([popular, flags[paw_idx], other_risk]),
                              np.hstack([other, REAL_SHARE * stayed + (1 - REAL_SHARE) * own_risk])]).astype(np.float32)
    encoded = np.concatenate([E_paw[paw_idx], E_pet[pet_idx]])

    paw_w = np.full(1 + RISK_OUT, 0.06, np.float32)
    paw_w[[0, RISK_OUT]] = 1.0
    for name in ('Occlusion', 'Info', 'Collage'):
        paw_w[1 + FLAG_NAMES.index(name)] = 0.18
    paw_w[BLUR_OUT] = 0.30
    pet_w = np.full(1 + RISK_OUT, 0.02, np.float32)
    pet_w[0], pet_w[BLUR_OUT], pet_w[RISK_OUT] = 0.25, 0.0, 1.0
    weights = torch.tensor(np.stack([paw_w, pet_w]), device=DEVICE)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PhotoNet().to(DEVICE)
    proj = nn.Linear(960, encoded.shape[1]).to(DEVICE)  # used only while training
    opt = torch.optim.AdamW([{'params': net.features.parameters(), 'lr': B_LR},
                             {'params': [*net.head.parameters(), *proj.parameters()], 'lr': B_LR * 3}], weight_decay=2e-2)
    total = len(targets)
    steps = total // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [B_LR, B_LR * 3], total_steps=steps * B_EPOCHS, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == 'cuda')
    pos_w = torch.ones(1 + RISK_OUT, device=DEVICE)
    pos_w[BLUR_OUT] = 3.0
    with ThreadPoolExecutor(4) as pool:
        for _ in range(B_EPOCHS):
            net.train()
            for rows, x in batches_of(paw_idx, pet_idx, rng.permutation(total), batch, steps, pool):
                x, zoomed = augment(x.to(DEVICE).float())
                w = weights[torch.from_numpy((rows >= len(paw_idx)).astype(np.int64)).to(DEVICE)].clone()
                w[:, BLUR_OUT] *= 1 - zoomed
                with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                    f = net.embed(x)
                    bce = nn.functional.binary_cross_entropy_with_logits(
                        net.head(f), torch.from_numpy(targets[rows]).to(DEVICE), pos_weight=pos_w, reduction='none')
                    same = nn.functional.cosine_similarity(proj(f), torch.from_numpy(encoded[rows]).to(DEVICE), dim=1)
                    loss = (bce * w).sum(1).mean() + B_COS_WEIGHT * (1 - same).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
    return net.eval()

def fit_student(teachers, paw_idx, listing_idx, seed, batch=96):
    pet_idx = np.flatnonzero(np.isin(photo_row, listing_idx) & unlike_paw)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PhotoNet().to(DEVICE)
    net.load_state_dict(teachers[0].state_dict())
    opt = torch.optim.AdamW(net.parameters(), weight_decay=2e-2)
    total = len(paw_idx) + len(pet_idx)
    steps = total // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, STUDENT_LR, total_steps=steps * STUDENT_EPOCHS, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == 'cuda')
    weight = torch.full((1 + RISK_OUT,), STUDENT_TIP_WEIGHT, device=DEVICE)
    weight[0] = weight[RISK_OUT] = 1.0
    with ThreadPoolExecutor(4) as pool:
        for _ in range(STUDENT_EPOCHS):
            net.train()
            for _, x in batches_of(paw_idx, pet_idx, rng.permutation(total), batch, steps, pool):
                x, _ = augment(x.to(DEVICE).float())
                with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                    with torch.no_grad():
                        logits = [t(x).float() for t in teachers]
                        target = sum(torch.sigmoid(z) for z in logits) / len(logits)
                        target[:, RISK_OUT] = torch.sigmoid(sum(z[:, RISK_OUT] for z in logits) / len(logits))
                    loss = nn.functional.binary_cross_entropy_with_logits(net(x), target, reduction='none')
                    loss = (loss * weight).sum(1).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
    return net.eval()

def fit_shipped_model(paw_idx, listing_idx, seed, student_seed):
    """Return the student, its average photo-risk output over the training first photos, and teacher A."""
    a, _ = fit_distilled_student(paw_idx, listing_idx, seed)
    b = fit_teacher_b(paw_idx, listing_idx, seed)
    net = fit_student([a, b], paw_idx, listing_idx, student_seed)
    first = np.flatnonzero(np.isin(photo_row, listing_idx) & is_first)
    net.range = fit_range(np.concatenate([photo_features(net, X_img, paw_idx), photo_features(net, U_img, first)]))
    return net, float(photo_logits(net, U_img, first)[:, RISK_OUT].mean()), a

'''

nb = json.loads(PATH.read_text(encoding="utf-8"))
def cell(mark):
    found = [c for c in nb["cells"] if c["cell_type"] == "code" and mark in "".join(c["source"])]
    assert len(found) == 1, (mark, len(found))
    return found[0]
def swap(c, old, new):
    text = "".join(c["source"])
    assert text.count(old) == 1, old[:60]
    c["source"] = text.replace(old, new).splitlines(keepends=True)

train = cell("def fit_distilled_student(")
swap(train, "oof_net = np.zeros((len(paw_df), RISK_OUT))", RECIPE + "oof_net = np.zeros((len(paw_df), RISK_OUT))\noof_single = np.zeros(len(paw_df))  # teacher A alone, for comparison")
swap(train, "    net, centre = fit_distilled_student(tr_idx, tr_pet, SEED + fold)\n",
     "    net, centre, single = fit_shipped_model(tr_idx, tr_pet, SEED + fold, STUDENT_SEED + fold)\n    oof_single[va_idx] = 100 * expit(photo_logits(single, X_img, va_idx)[:, 0])\n")
swap(train, "('MobileNetV3-Large', score_net)", "('One teacher alone', oof_single), ('Student (shipped)', score_net)")
final = cell("photo_net, photo_centre = fit_distilled_student(")
swap(final, "photo_net, photo_centre = fit_distilled_student(np.arange(len(paw_df)), np.arange(len(adopt_df)), SEED)",
     "photo_net, photo_centre, _ = fit_shipped_model(np.arange(len(paw_df)), np.arange(len(adopt_df)), SEED, STUDENT_SEED)")
for c in nb["cells"]:
    if c["cell_type"] == "code":
        compile("".join(c["source"]).replace("\n%", "\n#").replace("\n!", "\n#").lstrip("%!"), "cell", "exec")
PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
print("notebook updated")
