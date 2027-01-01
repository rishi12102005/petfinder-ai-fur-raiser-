// Standalone ALL123-V3 Candidate Runtime (pure ES module, zero server cost).
// Implements:
//   - Adoption V6 (strict 80/20 verified, raw unpooled photos [u1, u2, u3], OOS-selected calibrator, opt-in CP FPR<=20% subgroup thresholds)
//   - Pawpularity V3 Coherent Ordinal Hurdle (1-view default, zero post-hoc sorting)
//   - Coaching V3 (FP16 MLP + packed NS aux + dark-coat Occlusion dual gate + motion/bokeh Blur calibrator)
//   - PetOptics V3 (FP16 synthetic optical-degradation fidelity estimator ONLY)
//   - Shelter Survival V3 (flat residual landmark trees Days 0/3/7/14)

const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-45, Math.min(45, x))));
const dot = (x, y) => {
  if (x.length !== y.length) throw new RangeError(`Feature dimension mismatch: ${x.length} vs ${y.length}`);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * y[i];
  return s;
};
const linear = (head, x) => dot(head.w, x) + head.b;
const unit = (x) => {
  if (x.length !== 768) throw new RangeError(`Expected 768 components, got ${x.length}`);
  const len = Math.sqrt(dot(x, x));
  if (!(len > 0 && Number.isFinite(len))) throw new Error('Invalid image embedding vector');
  const out = new Float64Array(768);
  for (let i = 0; i < 768; i++) out[i] = x[i] / len;
  return out;
};

function ensemble(trees, x) {
  let sum = 0;
  for (let node of trees) {
    while (typeof node !== 'number') {
      const v = x[node.f];
      if (!Number.isFinite(v)) {
        node = node.d ? node.l : node.r;
      } else {
        node = v <= node.t ? node.l : node.r;
      }
    }
    sum += node;
  }
  return sum;
}

function f16ToF64(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export function decodeFp16Layout(buf, meta) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const mats = {};
  for (const [k, spec] of Object.entries(meta.layout)) {
    const arr = new Float64Array(spec.numel);
    const off = spec.offset_bytes;
    for (let i = 0; i < spec.numel; i++) arr[i] = f16ToF64(dv.getUint16(off + i * 2, true));
    mats[k] = { data: arr, shape: spec.shape };
  }
  return mats;
}

export function evalFp16Mlp(mats, xRaw) {
  const mean = mats.mean.data;
  const std = mats.std.data;
  const dIn = mean.length;
  const hid = mats.W1.shape[0];
  const dOut = mats.W2.shape[0];
  const xn = new Float64Array(dIn);
  for (let j = 0; j < dIn; j++) xn[j] = (xRaw[j] - mean[j]) / Math.max(std[j], 1e-6);
  const W1 = mats.W1.data;
  const b1 = mats.b1.data;
  const h = new Float64Array(hid);
  for (let i = 0; i < hid; i++) {
    let s = b1[i];
    const rowOff = i * dIn;
    for (let j = 0; j < dIn; j++) s += W1[rowOff + j] * xn[j];
    const c = Math.max(-30, Math.min(30, s));
    h[i] = s / (1 + Math.exp(-c));
  }
  const W2 = mats.W2.data;
  const b2 = mats.b2.data;
  const out = new Float64Array(dOut);
  for (let i = 0; i < dOut; i++) {
    let s = b2[i];
    const rowOff = i * hid;
    for (let j = 0; j < hid; j++) s += W2[rowOff + j] * h[j];
    out[i] = s;
  }
  return out;
}

export function evalNsAuxFp16(mats, uUnit) {
  let mean = 0;
  for (let i = 0; i < 768; i++) mean += uUnit[i];
  mean /= 768;
  let vr = 0;
  for (let i = 0; i < 768; i++) {
    const d = uUnit[i] - mean;
    vr += d * d;
  }
  const inv = 1 / Math.sqrt(vr / 768 + 1e-8);
  const lw = mats.ns_ln_w.data;
  const lb = mats.ns_ln_b.data;
  const ul = new Float64Array(768);
  for (let i = 0; i < 768; i++) ul[i] = (uUnit[i] - mean) * inv * lw[i] + lb[i];
  const W = mats.ns_aux_w.data;
  const b = mats.ns_aux_b.data;
  const out = new Float64Array(12);
  for (let r = 0; r < 12; r++) {
    let s = b[r];
    const off = r * 768;
    for (let c = 0; c < 768; c++) s += W[off + c] * ul[c];
    out[r] = s;
  }
  return out;
}

function stdLinear(mean, std, w, b, x) {
  let s = b;
  for (let i = 0; i < x.length; i++) s += ((x[i] - mean[i]) / Math.max(std[i], 1e-8)) * w[i];
  return s;
}

// Coaching V3 / V3.1: blends FP16 MLP + packed NS aux, applies dark-coat Occlusion dual gate,
// full-res Blur calibrator, and context-aware Face calibrator.
export function coachingV3(mats, meta, uRaw, nat3x3, natV2, metaCols, fullRes14 = null) {
  const u = unit(uRaw);
  const frLen = fullRes14 ? fullRes14.length : 0;
  const xMlp = new Float64Array(768 + nat3x3.length + natV2.length + frLen);
  xMlp.set(u, 0);
  xMlp.set(nat3x3, 768);
  xMlp.set(natV2, 768 + nat3x3.length);
  if (fullRes14) xMlp.set(fullRes14, 768 + nat3x3.length + natV2.length);
  const zm = evalFp16Mlp(mats, xMlp);
  const zn = evalNsAuxFp16(mats, u);
  const z = new Float64Array(12);
  for (let i = 0; i < 12; i++) {
    const col = metaCols[i];
    const a = meta.blend_alpha_ns[col] ?? 0;
    z[i] = a * zn[i] + (1 - a) * zm[i];
  }

  const lumaIdx = meta.native_v2_names.indexOf('inner_luma_mean');
  const darkIdx = meta.native_v2_names.indexOf('dark_frac_018');
  const shEdgeIdx = meta.native_v2_names.indexOf('shadow_edge_density');
  const occIdx = metaCols.indexOf('Occlusion');
  const blurIdx = metaCols.indexOf('Blur');
  const eyesIdx = metaCols.indexOf('Eyes');
  const faceIdx = metaCols.indexOf('Face');
  const isDarkCoat = natV2[lumaIdx] <= meta.dark_coat_luma_threshold;

  const og = meta.occlusion_dual_gate;
  const occFeat = [z[occIdx], natV2[lumaIdx], natV2[darkIdx], natV2[shEdgeIdx], z[occIdx] * natV2[darkIdx]];
  const pOcc = sigmoid(stdLinear(og.mean, og.std, og.w, og.b, occFeat));
  const occThr = isDarkCoat ? og.thr_dark_coat : og.thr_global;

  let pBlur;
  if (meta.blur_calibrator_v31 && fullRes14) {
    const bc = meta.blur_calibrator_v31;
    const bf = new Float64Array(3 + natV2.length + fullRes14.length);
    bf[0] = z[blurIdx];
    bf[1] = z[eyesIdx];
    bf[2] = z[faceIdx];
    bf.set(natV2, 3);
    bf.set(fullRes14, 3 + natV2.length);
    pBlur = sigmoid(stdLinear(bc.mean, bc.std, bc.w, bc.b, bf));
  } else {
    const bc = meta.blur_calibrator_v3;
    const mbLg = stdLinear(bc.motion_bokeh_mean, bc.motion_bokeh_std, bc.motion_bokeh_w, bc.motion_bokeh_b, natV2);
    const blurFeat = new Float64Array(2 + natV2.length);
    blurFeat[0] = z[blurIdx];
    blurFeat[1] = mbLg;
    blurFeat.set(natV2, 2);
    pBlur = sigmoid(stdLinear(bc.fusion_mean, bc.fusion_std, bc.fusion_w, bc.fusion_b, blurFeat));
  }

  let pFace = 1 - sigmoid(z[faceIdx]);
  if (meta.face_calibrator_v31) {
    const fc = meta.face_calibrator_v31;
    const ff = new Float64Array(15);
    ff.set(z, 0);
    ff[12] = natV2[lumaIdx];
    ff[13] = natV2[darkIdx];
    ff[14] = natV2[shEdgeIdx];
    pFace = sigmoid(stdLinear(fc.mean, fc.std, fc.w, fc.b, ff));
  }

  const probs = {};
  const alerts = {};
  const tipDefs = [['Blur', 1], ['Occlusion', 1], ['Info', 1], ['Collage', 1], ['Near', 0], ['Face', 0], ['Eyes', 0]];
  for (const [col, bad] of tipDefs) {
    const ci = metaCols.indexOf(col);
    let p;
    if (col === 'Occlusion') p = pOcc;
    else if (col === 'Blur') p = pBlur;
    else if (col === 'Face') p = pFace;
    else p = bad === 1 ? sigmoid(z[ci]) : 1 - sigmoid(z[ci]);
    const thr = col === 'Occlusion' ? occThr : (meta.tips_thresholds[col] ?? 1.1);
    probs[col] = p;
    alerts[col] = p >= thr;
  }
  return { probs, alerts, isDarkCoat, rawLogits: z, pOcc, pBlur, pFace, occThr };
}

export function petOpticsV3(mats, uRaw, optFeatures) {
  const u = unit(uRaw);
  const x = new Float64Array(768 + optFeatures.length);
  x.set(u, 0);
  x.set(optFeatures, 768);
  const lg = evalFp16Mlp(mats, x)[0];
  return {
    syntheticDegradationScore: 100 * sigmoid(lg),
    role: 'synthetic_degradation_estimator_only',
  };
}

// Raw Coherent Ordinal Hurdle evaluation — ZERO post-hoc sorting!
export function ordinalHurdle(cfg, zUnit) {
  const mu = dot(cfg.w_mu, zUnit);
  const s = Math.exp(cfg.scale_clip_tanh * Math.tanh(dot(cfg.w_s, zUnit) + cfg.b_s));
  const p100 = sigmoid(dot(cfg.w_100, zUnit) + cfg.b_100);
  const pGe = cfg.alphas.map((a) => p100 + (1 - p100) * sigmoid((mu + a) / s));
  const pi = new Array(21);
  pi[0] = 1 - pGe[0];
  for (let k = 1; k < 19; k++) pi[k] = pGe[k - 1] - pGe[k];
  pi[19] = pGe[18] - p100;
  pi[20] = p100;
  let ey = 0;
  for (let k = 0; k < 21; k++) ey += pi[k] * cfg.bin_means[k];
  const idx70 = cfg.cuts.indexOf(70);
  return {
    ey,
    cuts: [...cfg.cuts, 100],
    exceedance: [...pGe, p100],
    p70: pGe[idx70],
    p95: pGe[18],
    p100,
    binProbs: pi,
  };
}

export function popularity(ordHead, first, flipped = null) {
  const u = unit(first);
  if (!flipped || !ordHead.linear_2view_optional) {
    const one = 100 * sigmoid(linear(ordHead.linear_1view, u));
    return { mode: 'one_view', score: one, ...ordinalHurdle(ordHead.ordinal_hurdle_1view, u) };
  }
  const m = unit(flipped);
  const sum = new Float64Array(768);
  for (let i = 0; i < 768; i++) sum[i] = u[i] + m[i];
  const v = unit(sum);
  const two = 100 * sigmoid(linear(ordHead.linear_2view_optional, v));
  const ordCfg = ordHead.ordinal_hurdle_2view_optional || ordHead.ordinal_hurdle_1view;
  return { mode: 'two_view', score: two, ...ordinalHurdle(ordCfg, v) };
}

export function tfidfLogit(text, tfHead) {
  const norm = String(text ?? '').replace(/\r\n/g, '\n').toLowerCase();
  const scorePart = (part, isChar) => {
    const counts = new Map();
    let tokens;
    if (!isChar) {
      const uni = norm.match(/[a-z0-9_]{2,}/g) || [];
      tokens = uni.slice();
      for (let i = 0; i < uni.length - 1; i++) tokens.push(`${uni[i]} ${uni[i + 1]}`);
    } else {
      const collapsed = norm.replace(/\s\s+/g, ' ').trim();
      tokens = [];
      if (collapsed) {
        for (const word of collapsed.split(/\s+/)) {
          const chars = ` ${word} `;
          for (const n of [3, 4, 5]) {
            if (chars.length < n) continue;
            for (let i = 0; i <= chars.length - n; i++) tokens.push(chars.slice(i, i + n));
          }
        }
      }
    }
    for (const t of tokens) {
      if (Object.prototype.hasOwnProperty.call(part.vocab, t)) {
        const idx = part.vocab[t];
        counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    }
    let normSq = 0;
    const vals = [];
    for (const [idx, cnt] of counts.entries()) {
      const val = (1 + Math.log(cnt)) * part.idf[idx];
      normSq += val * val;
      vals.push([idx, val]);
    }
    if (normSq === 0) return 0;
    const inv = 1 / Math.sqrt(normSq);
    let s = 0;
    for (const [idx, val] of vals) s += val * inv * part.coef[idx];
    return s;
  };
  return tfHead.intercept + scorePart(tfHead.word, false) + scorePart(tfHead.char, true);
}

export function evalAnchoredPchip(xs, ys, xRaw) {
  const n = xs.length;
  const x = Math.max(xs[0], Math.min(xs[n - 1], xRaw));
  const h = new Float64Array(n - 1);
  const mk = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = xs[i + 1] - xs[i];
    mk[i] = (ys[i + 1] - ys[i]) / h[i];
  }
  const d = new Float64Array(n);
  if (n === 2) {
    d[0] = mk[0];
    d[1] = mk[0];
  } else {
    for (let k = 1; k < n - 1; k++) {
      if (mk[k - 1] * mk[k] <= 0) {
        d[k] = 0;
      } else {
        const w1 = 2 * h[k] + h[k - 1];
        const w2 = h[k] + 2 * h[k - 1];
        d[k] = (w1 + w2) / (w1 / mk[k - 1] + w2 / mk[k]);
      }
    }
    const edgeSlope = (h0, h1, m0, m1) => {
      let s = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
      if (Math.sign(s) !== Math.sign(m0)) s = 0;
      else if (Math.sign(m0) !== Math.sign(m1) && Math.abs(s) > Math.abs(3 * m0)) s = 3 * m0;
      return s;
    };
    d[0] = edgeSlope(h[0], h[1], mk[0], mk[1]);
    d[n - 1] = edgeSlope(h[n - 2], h[n - 3], mk[n - 2], mk[n - 3]);
  }
  let idx = n - 2;
  for (let i = 0; i < n - 1; i++) {
    if (x <= xs[i + 1]) {
      idx = i;
      break;
    }
  }
  const t = (x - xs[idx]) / h[idx];
  const t2 = t * t;
  const t3 = t2 * t;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;
  const val = h00 * ys[idx] + h10 * h[idx] * d[idx] + h01 * ys[idx + 1] + h11 * h[idx] * d[idx + 1];
  return Math.max(1e-6, Math.min(1 - 1e-6, val));
}

export function profileFeatures(row, names) {
  const p = {};
  for (const k of names.slice(0, 19)) p[k] = Math.fround(Number(row[k] ?? 0));
  const { Type: t, Age: a, Fee: f, Quantity: q, PhotoAmt: n, Breed1: b, Breed2: c } = p;
  const care = [p.Vaccinated, p.Dewormed, p.Sterilized];
  const desc = String(row.Description ?? '');
  const text = desc.toLowerCase();
  const nameRaw = String(row.Name ?? '').trim();
  const name = nameRaw.toLowerCase();
  const len = [...desc].length;
  const words = (pattern) => new RegExp('(?<![\\p{L}\\p{N}_])(?:' + pattern + ')(?![\\p{L}\\p{N}_])', 'u').test(text);
  Object.assign(p, {
    age_log: Math.log1p(Math.max(0, a)),
    fee_log: Math.log1p(Math.max(0, f)),
    is_free: f === 0 ? 1 : 0,
    fee_per_pet: f / Math.max(q, 1),
    photos_per_pet: n / Math.max(q, 1),
    has_photo: n > 0 ? 1 : 0,
    has_video: p.VideoAmt > 0 ? 1 : 0,
    is_cat: t === 2 ? 1 : 0,
    is_kitten: t === 2 && a <= 4 ? 1 : 0,
    is_puppy: t === 1 && a <= 4 ? 1 : 0,
    is_young: a <= 6 ? 1 : 0,
    is_adult: a >= 12 && a < 60 ? 1 : 0,
    is_senior: a >= 60 ? 1 : 0,
    is_litter: q > 1 ? 1 : 0,
    cat_x_age: t === 2 ? Math.log1p(Math.max(0, a)) : 0,
    is_mixed_breed: b === 307 || c > 0 ? 1 : 0,
    is_purebred: b !== 307 && b !== 266 && c === 0 ? 1 : 0,
    is_dsh_cat: b === 266 ? 1 : 0,
    care_done: care.filter((i) => i === 1).length,
    care_not_done: care.filter((i) => i === 2).length,
    care_unknown: care.filter((i) => i === 3).length,
    num_colors: [p.Color1, p.Color2, p.Color3].filter((i) => i > 0).length,
    is_black: p.Color1 === 1 ? 1 : 0,
    breed_x_state: b * 1000 + (p.State % 1000),
    type_x_gender_x_ster: t * 16 + p.Gender * 4 + p.Sterilized,
    desc_len: len,
    desc_log_len: Math.log1p(len),
    desc_words: desc.trim() ? desc.trim().split(/\s+/u).length : 0,
    desc_excl: (desc.match(/!/g) || []).length,
    desc_digits: (desc.match(/\p{Nd}/gu) || []).length,
    desc_upper_ratio: (desc.match(/[A-Z]/g) || []).length / Math.max(1, len),
    has_name: name.length > 0 ? 1 : 0,
    name_len: [...nameRaw].length,
    name_generic: ['', 'no name', 'noname', 'puppy', 'puppies', 'kitten', 'kittens', 'baby', 'cat', 'dog', 'unnamed', 'boy', 'girl'].includes(name) ? 1 : 0,
    has_contact: /whatsapp|sms|call|contact|01\p{Nd}|hp|tel|pm me|email|@/u.test(text) ? 1 : 0,
    has_malay: words('kucing|anjing|anak|comel|bela|rumah|makan|sakit|tolong|cari|tuan|untuk|yang|dan|tidak|sudah|belum|percuma|bantu|selamat') ? 1 : 0,
    has_urgent: words('urgent|asap|emergency|immediately|please help|pls help|desperate|euthan|shelter full|pound|stray') ? 1 : 0,
    has_medical: words('injur|sick|blind|deaf|mange|fungus|parvo|fiv|felv|limp|surgery|vet|treat|disabled|amput|skin|wound') ? 1 : 0,
    has_foster: words('foster|boarding|temporary|adopt|rehome|forever home|loving home|good home') ? 1 : 0,
    has_friendly: words('friendly|playful|sweet|gentle|affectionate|active|cute|adorable|manja|comel|loving|calm|toilet|litter trained') ? 1 : 0,
    has_cond_req: words('indoors? only|spay|neuter|contract|home visit|adoption fee|must be|serious adopter|no cage|chained') ? 1 : 0,
  });
  const halfEven = (v) => {
    const f = Math.floor(v);
    const d = v - f;
    return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
  };
  return names.map((k) => halfEven(Math.fround(p[k]) * 1e4) / 1e4);
}

// Fully self-contained raw-input Adoption V6 inference (unpooled raw images [u1, u2, u3] -> pooled inside!)
export function adoption(model, photo, row, rawImages = [], opts = {}) {
  const x = profileFeatures(row, model.profile_names);
  const tabLg = ensemble(model.profile_trees, x);
  const tfLg = tfidfLogit(row.Description, model.profile_tfidf);
  const pl = linear(model.profile_combine, [tabLg, tfLg]);

  const hasPhoto = Number(row.PhotoAmt ?? 0) > 0 && rawImages.length > 0;
  let first = null;
  let pool = null;
  let cosine = 1.0;
  if (hasPhoto) {
    const pics = rawImages.slice(0, 3).map(unit);
    first = pics[0];
    const sum = new Float64Array(768);
    for (const pic of pics) for (let i = 0; i < 768; i++) sum[i] += pic[i];
    pool = unit(sum);
    if (pics.length >= 2) cosine = dot(first, pics[1]);
  }
  const vl = hasPhoto ? linear(model.visual_pooled, pool) : model.no_photo_visual_logit;
  const h = photo.pecore_heads;
  const aux = new Array(13).fill(0);
  if (hasPhoto) {
    for (let i = 0; i < 13; i++) aux[i] = sigmoid(dot(h.weights[i], first) + h.biases[i]) * (i === 0 ? 100 : 1);
  }
  const ageIdx = model.profile_names.indexOf('age_log');
  const catIdx = model.profile_names.indexOf('is_cat');
  const careIdx = model.profile_names.indexOf('care_done');
  const fusionX = [...x, pl, vl, cosine, ...aux, x[ageIdx] * vl, x[catIdx] * vl, x[careIdx] * vl, pl * vl];
  const gbLg = ensemble(model.fusion_trees, fusionX);

  const j1 = hasPhoto ? linear(model.joint_first, [pl, ...first]) : pl;
  const jp = hasPhoto ? linear(model.joint_pooled, [pl, ...pool]) : pl;
  const pPlatt = sigmoid(linear(model.platt3, [j1, jp, gbLg]));
  const pPchip = evalAnchoredPchip(model.anchored_pchip.knots_x, model.anchored_pchip.knots_y, pPlatt);
  const risk = model.selected_calibration === 'anchored_pchip' ? pPchip : pPlatt;

  const [lo, hi] = model.alert_tiers_diagnostic || model.nominal_tiers || [0.25, 0.75];
  let tier = risk <= lo ? 'low' : risk >= hi ? 'high' : 'monitor';
  let alertHigh = risk >= hi;
  if (opts.subgroupEqualFpr && model.opt_in_subgroup_cp_thresholds_fpr20) {
    const level = opts.cpAlpha === 0.1 ? 'cp90' : 'cp95';
    const isSoloKitten = Number(row.Type) === 2 && Number(row.Age) <= 4 && Number(row.Quantity) === 1;
    const isSoloPuppy = Number(row.Type) === 1 && Number(row.Age) <= 4 && Number(row.Quantity) === 1;
    if (isSoloKitten) alertHigh = risk >= model.opt_in_subgroup_cp_thresholds_fpr20.single_kitten_le4m[level];
    else if (isSoloPuppy) alertHigh = risk >= model.opt_in_subgroup_cp_thresholds_fpr20.single_puppy_le4m[level];
  }
  return { risk, platt3: pPlatt, anchoredPchip: pPchip, tier, alertHigh };
}

export function shelter(model, day, row, calibrated = true) {
  const stage = model.landmarks[`day_${day}`];
  if (!stage || row.active !== true) throw new Error('Expected active=true at a supported landmark day');
  const canon = (s) => String(s ?? '').trim().toLowerCase().replace(/[ -]+/g, '_');
  const labels = [
    canon(row.species),
    canon(row.sex_group).replace(/^(intact_|spayed_|neutered_)/, '').replace(/_unk$/, ''),
    canon(row.intake_type),
    canon(row.intake_cond),
  ];
  const prefixes = ['species_', 'sex_group_', 'intake_type_', 'intake_cond_'];
  const x = model.feature_names.map((k) => {
    const i = prefixes.findIndex((prefix) => k.startsWith(prefix));
    if (i >= 0) return Number(canon(k.slice(prefixes[i].length)) === labels[i]);
    if (row[k] == null) throw new Error(`Missing shelter feature ${k}`);
    return Math.fround(row[k]);
  });
  const lg = ensemble(stage.trees, x);
  if (!calibrated || !stage.platt_calibration) return sigmoid(lg);
  const cal = (row.shelter && stage.site_platt_calibration && stage.site_platt_calibration[row.shelter])
    ? stage.site_platt_calibration[row.shelter]
    : stage.platt_calibration;
  return sigmoid(cal.w * lg + cal.b);
}
