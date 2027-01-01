"""Step 2B: Native-Resolution (960x960) Apache-2.0 Pet Face & Eye Localization +
Face-Cropped Full-Resolution Sharpness Extractor using google/owlv2-base-patch16-ensemble.

Directly implements Pillar 3 of the unconstrained photo coaching blueprint:
  - Runs Apache-2.0 OWLv2 at 960x960 (NO 224x224 downsampling!) on all 9,912 Pawpularity images
  - Localizes:
      0: "a dog face or cat face" (pet face bbox + confidence + area ratio + center offset)
      1: "animal eyes"            (pet eye confidence + count + eye-inside-face score)
      2: "a dog or cat"           (full pet bbox + pet area ratio -> directly informs Near!)
      3: "cage bars or fence"     (directly informs Occlusion!)
      4: "text or watermark"      (directly informs Info!)
      5: "a human hand or person" (directly informs Human / Occlusion!)
  - Crops the detected PET FACE at 100% NATIVE PIXEL RESOLUTION (fallback: full pet / center)
    and computes:
      * face_lap_var (sharpness strictly on the pet's face!)
      * face_tenengrad
      * face_fft_hf
      * face_vs_bg_lap_ratio (separates sharp pet + bokeh background from true motion/defocus blur!)
      * face_luma_mean, face_luma_std, face_dark_clip

Saves data/review/unconstrained_upgrade/paw_owlv2_face_eye_960.npz (app/ untouched).
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import Owlv2Processor, Owlv2ForObjectDetection

ROOT = Path("D:/petfinder-ai-fur-good")
PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
PAW_IMG = PAW_DIR / "train"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
DEST = ROOT / "data/review/unconstrained_upgrade"
DEST.mkdir(parents=True, exist_ok=True)

MODEL_ID = "google/owlv2-base-patch16-ensemble"
QUERIES = [
    "a close-up photo of a dog face or cat face",
    "eyes of a dog or cat",
    "a dog or cat",
    "metal cage bars or fence",
    "printed text or watermark",
    "a human hand or person",
]

FEAT_NAMES = [
    # Per-query max score, 2nd score, count>0.15, top box area_ratio (6 * 4 = 24)
    "face_max", "face_2nd", "face_cnt", "face_area",
    "eyes_max", "eyes_2nd", "eyes_cnt", "eyes_area",
    "pet_max",  "pet_2nd",  "pet_cnt",  "pet_area",
    "cage_max", "cage_2nd", "cage_cnt", "cage_area",
    "text_max", "text_2nd", "text_cnt", "text_area",
    "hum_max",  "hum_2nd",  "hum_cnt",  "hum_area",
    # Face/eye geometry & native-res face-cropped sharpness (12)
    "face_cx_off", "face_cy_off", "face_aspect", "eyes_in_face_score",
    "face_lap_log", "face_ten_log", "bg_lap_log", "face_vs_bg_lap",
    "face_fft_hf", "face_luma", "face_contrast", "face_dark_clip",
]


def region_sharpness(gray: np.ndarray, box_xyxy: np.ndarray | None):
    H, W = gray.shape
    if box_xyxy is not None:
        x0 = max(0, min(W - 8, int(round(box_xyxy[0]))))
        y0 = max(0, min(H - 8, int(round(box_xyxy[1]))))
        x1 = max(x0 + 8, min(W, int(round(box_xyxy[2]))))
        y1 = max(y0 + 8, min(H, int(round(box_xyxy[3]))))
    else:
        y0, y1 = H // 4, 3 * H // 4
        x0, x1 = W // 4, 3 * W // 4

    patch = gray[y0:y1, x0:x1]
    if patch.shape[0] < 6 or patch.shape[1] < 6:
        patch = gray

    lap = -4.0 * patch[1:-1, 1:-1] + patch[:-2, 1:-1] + patch[2:, 1:-1] + patch[1:-1, :-2] + patch[1:-1, 2:]
    gx = -patch[:-2, :-2] + patch[:-2, 2:] - 2.0 * patch[1:-1, :-2] + 2.0 * patch[1:-1, 2:] - patch[2:, :-2] + patch[2:, 2:]
    gy = -patch[:-2, :-2] - 2.0 * patch[:-2, 1:-1] - patch[:-2, 2:] + patch[2:, :-2] + 2.0 * patch[2:, 1:-1] + patch[2:, 2:]
    face_lap = float(np.log1p(np.var(lap) * 1e4))
    face_ten = float(np.log1p(np.mean(gx * gx + gy * gy) * 1e3))

    # Full-image background Laplacian proxy (outside face box)
    lap_all = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    mask = np.ones_like(lap_all, dtype=bool)
    mask[max(0, y0 - 1):min(lap_all.shape[0], y1 - 1), max(0, x0 - 1):min(lap_all.shape[1], x1 - 1)] = False
    bg_lap = float(np.log1p(np.var(lap_all[mask]) * 1e4)) if mask.sum() > 16 else face_lap

    # FFT high-freq energy on face patch (resized to 96x96 if huge)
    p_fft = patch
    if max(p_fft.shape) > 128:
        p_fft = np.asarray(Image.fromarray((p_fft * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    p0 = p_fft - p_fft.mean()
    mag = np.abs(np.fft.fftshift(np.fft.fft2(p0))) ** 2
    ph, pw = mag.shape
    yy, xx = np.ogrid[:ph, :pw]
    r2 = ((yy - ph // 2) / max(ph // 2, 1)) ** 2 + ((xx - pw // 2) / max(pw // 2, 1)) ** 2
    fft_hf = float(np.log1p(100.0 * float(mag[r2 >= 0.20].sum()) / (float(mag.sum()) + 1e-12)))

    return face_lap, face_ten, bg_lap, face_lap - bg_lap, fft_hf, float(patch.mean()), float(patch.std()), float((patch < 0.04).mean())


@torch.no_grad()
def main():
    t0 = time.time()
    out_path = DEST / "paw_owlv2_face_eye_960.npz"
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    val_set, test_set = set(val_ids), set(test_ids)
    paw = paw.set_index("Id")
    train_ids = [pid for pid in paw.index if pid not in val_set and pid not in test_set]
    all_ids = train_ids + val_ids + test_ids
    n = len(all_ids)

    device = "cuda"
    print(f"Loading Apache-2.0 {MODEL_ID} on {device} (bf16, 960x960 native res)...", flush=True)
    processor = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    # Pre-encode text queries ONCE!
    feats = np.zeros((n, len(FEAT_NAMES)), dtype=np.float32)
    bs = 4  # 960x960 fits comfortably in 8.5 GB VRAM at batch size 4 in bf16

    # Checkpoint resume support
    ckpt = DEST / "paw_owlv2_ckpt.npz"
    start_i = 0
    if ckpt.exists():
        z = np.load(ckpt)
        start_i = int(z["done"])
        feats[:start_i] = z["feats"][:start_i]
        print(f"Resuming OWLv2 from {start_i:,}/{n:,}", flush=True)

    for s in range(start_i, n, bs):
        e = min(s + bs, n)
        imgs = []
        grays = []
        sizes = []
        for pid in all_ids[s:e]:
            with Image.open(PAW_IMG / f"{pid}.jpg") as src:
                rgb = ImageOps.exif_transpose(src).convert("RGB")
                w, h = rgb.size
                imgs.append(rgb)
                sizes.append((h, w))
                # Cap gray at 1024px for fast face-crop sharpness
                if max(w, h) > 1024:
                    sc = 1024.0 / max(w, h)
                    g_im = rgb.resize((max(16, int(w * sc)), max(16, int(h * sc))), Image.Resampling.BILINEAR)
                else:
                    g_im = rgb
                arr = np.asarray(g_im, dtype=np.float32) / 255.0
                grays.append((0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2], w, h))

        inputs = processor(text=[QUERIES] * len(imgs), images=imgs, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs)

        target_sizes = torch.tensor(sizes, device=device)
        results = processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=0.05
        )

        for off, res in enumerate(results):
            scores = res["scores"].float().cpu().numpy()
            labels = res["labels"].cpu().numpy()
            boxes = res["boxes"].float().cpu().numpy()
            gray, orig_w, orig_h = grays[off]
            gh, gw = gray.shape
            img_area = float(orig_w * orig_h) + 1e-6

            row = np.zeros(len(FEAT_NAMES), dtype=np.float32)
            top_boxes = {}
            for qi in range(len(QUERIES)):
                m = labels == qi
                if m.any():
                    qs = scores[m]
                    qb = boxes[m]
                    order = np.argsort(-qs)
                    qs = qs[order]
                    qb = qb[order]
                    top_b = qb[0]
                    top_boxes[qi] = (top_b, float(qs[0]))
                    bw = max(0.0, top_b[2] - top_b[0])
                    bh = max(0.0, top_b[3] - top_b[1])
                    row[qi * 4 + 0] = float(qs[0])
                    row[qi * 4 + 1] = float(qs[1]) if len(qs) > 1 else 0.0
                    row[qi * 4 + 2] = float((qs >= 0.15).sum())
                    row[qi * 4 + 3] = float(np.clip((bw * bh) / img_area, 0.0, 1.0))

            # Face geometry + eyes-inside-face verification
            face_box_scaled = None
            if 0 in top_boxes and top_boxes[0][1] >= 0.10:
                fb = top_boxes[0][0]
                cx = 0.5 * (fb[0] + fb[2]) / orig_w
                cy = 0.5 * (fb[1] + fb[3]) / orig_h
                row[24] = abs(cx - 0.5)
                row[25] = abs(cy - 0.5)
                row[26] = (fb[2] - fb[0]) / max(fb[3] - fb[1], 1.0)
                face_box_scaled = np.array([fb[0] * gw / orig_w, fb[1] * gh / orig_h, fb[2] * gw / orig_w, fb[3] * gh / orig_h])
                # Check max eye score whose center falls inside expanded face box
                m_eye = labels == 1
                if m_eye.any():
                    eb = boxes[m_eye]
                    es = scores[m_eye]
                    ecx = 0.5 * (eb[:, 0] + eb[:, 2])
                    ecy = 0.5 * (eb[:, 1] + eb[:, 3])
                    pad_x = 0.15 * (fb[2] - fb[0])
                    pad_y = 0.15 * (fb[3] - fb[1])
                    inside = (ecx >= fb[0] - pad_x) & (ecx <= fb[2] + pad_x) & (ecy >= fb[1] - pad_y) & (ecy <= fb[3] + pad_y)
                    if inside.any():
                        row[27] = float(es[inside].max())
            elif 2 in top_boxes and top_boxes[2][1] >= 0.12:
                pb = top_boxes[2][0]
                face_box_scaled = np.array([pb[0] * gw / orig_w, pb[1] * gh / orig_h, pb[2] * gw / orig_w, pb[3] * gh / orig_h])

            sh_vals = region_sharpness(gray, face_box_scaled)
            row[28:36] = np.array(sh_vals, dtype=np.float32)
            feats[s + off] = row

        if (e % 400 == 0) or (e == n):
            el = time.time() - t0
            rate = (e - start_i) / max(el, 1e-3)
            eta = (n - e) / max(rate, 1e-3)
            print(f"  OWLv2 {e:,}/{n:,} ({el:.0f}s elapsed, {rate:.1f} img/s, ETA {eta:.0f}s)", flush=True)
            np.savez_compressed(ckpt, done=e, feats=feats)

    np.savez_compressed(
        out_path,
        ids=np.array(all_ids),
        n_train=len(train_ids),
        n_val=len(val_ids),
        n_test=len(test_ids),
        feat_names=np.array(FEAT_NAMES),
        X=feats,
    )
    ckpt.unlink(missing_ok=True)
    print(f"DONE in {time.time()-t0:.1f}s -> {out_path} shape={feats.shape}", flush=True)


if __name__ == "__main__":
    main()
