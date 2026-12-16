/**
 * Client-side ML inference engine for PetFinder.my AI Fur-Raiser.
 * Runs LightGBM JSON trees, sklearn-compatible TF-IDF, and photo preprocessing
 * directly in the browser ($0.00 server inference cost).
 */

export const TABULAR_COLS = [
  'Type', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3',
  'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized',
  'Health', 'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt'
];

export const OTHER_BREED = 999;

const categorySets = new WeakMap();

/** LightGBM dumps categorical thresholds as "3||17||42": those categories go left. */
function categoriesOf(node) {
  let set = categorySets.get(node);
  if (!set) {
    set = new Set(String(node.threshold).split('||').map(Number));
    categorySets.set(node, set);
  }
  return set;
}

/** Evaluate a single LightGBM JSON tree node against a feature vector. */
export function evaluateTree(node, features) {
  let cur = node;
  while (cur.leaf_value === undefined) {
    let val = Number(features[cur.split_feature] ?? NaN);
    let goLeft;
    if (cur.decision_type === '==') {
      goLeft = !Number.isNaN(val) && categoriesOf(cur).has(Math.trunc(val));
    } else if (Number.isNaN(val) && cur.missing_type === 'NaN') {
      goLeft = Boolean(cur.default_left);
    } else {
      // LightGBM treats NaN as 0 when the split saw no missing values in training.
      if (Number.isNaN(val)) val = 0;
      goLeft = val <= cur.threshold;
    }
    cur = goLeft ? cur.left_child : cur.right_child;
  }
  return cur.leaf_value;
}

/** Predict using an exported LightGBM JSON artifact. */
export function predictLightGBM(model, featureVec) {
  let raw = 0;
  for (const tree of model.trees) {
    raw += evaluateTree(tree, featureVec);
  }
  if (model.objective === 'binary') {
    return 1 / (1 + Math.exp(-raw));
  }
  return raw;
}

/** Same newline rule as normalize_text() in the notebook. */
export function normalizeText(text) {
  return String(text ?? '').replace(/\r\n/g, '\n');
}

// ASCII whitespace only, so Python and JavaScript agree on every input.
const WORD_RE = /[^ \t\n\r\f\v]+/g;

function charWbNgrams(text, minN = 3, maxN = 5) {
  const collapsed = String(text).toLowerCase().replace(/\s\s+/g, ' ').trim();
  if (!collapsed) return [];
  const ngrams = [];
  for (const word of collapsed.split(/\s+/)) {
    const chars = [' ', ...Array.from(word), ' '];
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      ngrams.push(chars.slice(offset, offset + n).join(''));
      while (offset + n < chars.length) {
        offset++;
        ngrams.push(chars.slice(offset, offset + n).join(''));
      }
      if (offset === 0) break;
    }
  }
  return ngrams;
}

/**
 * Compute L2-normalized TF-IDF vector matching scikit-learn's TfidfVectorizer
 * when it is built with the notebook's ASCII TOKEN_PATTERN or char_wb analyzer.
 */
export function computeTfidf(text, vocab, idf, { ngrams = 1, sublinear = false, analyzer = 'word' } = {}) {
  const vec = new Float64Array(idf.length);
  if (!text || !vocab) return vec;
  let tokens;
  if (analyzer === 'char_wb') {
    tokens = charWbNgrams(text, 3, 5);
  } else {
    const unigrams = String(text).toLowerCase().match(/[a-z0-9_]{2,}/g) || [];
    tokens = ngrams === 2
      ? [...unigrams, ...unigrams.slice(0, -1).map((t, i) => `${t} ${unigrams[i + 1]}`)]
      : unigrams;
  }
  const counts = new Map();
  for (const tok of tokens) {
    if (Object.prototype.hasOwnProperty.call(vocab, tok)) {
      const idx = vocab[tok];
      counts.set(idx, (counts.get(idx) || 0) + 1);
    }
  }
  let normSq = 0;
  for (const [idx, count] of counts.entries()) {
    const tf = sublinear ? 1 + Math.log(count) : count;
    const val = tf * idf[idx];
    vec[idx] = val;
    normSq += val * val;
  }
  if (normSq > 0) {
    const norm = Math.sqrt(normSq);
    for (let i = 0; i < vec.length; i++) {
      vec[i] /= norm;
    }
  }
  return vec;
}

function dotTfidf(text, part, opts) {
  if (!part || !part.vocab) return 0;
  const vec = computeTfidf(text, part.vocab, part.idf, opts);
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * part.coef[i];
  return s;
}

/** Compute the linear text risk logit matching sklearn LogisticRegression on Description. */
export function predictTextLogit(text, textHead) {
  if (!textHead) return 0;
  const norm = normalizeText(text);
  if (textHead.word || textHead.char) {
    return textHead.intercept
      + dotTfidf(norm, textHead.word, { ngrams: 2, sublinear: true, analyzer: 'word' })
      + dotTfidf(norm, textHead.char, { sublinear: true, analyzer: 'char_wb' });
  }
  if (!textHead.vocab) return 0;
  return textHead.intercept + dotTfidf(norm, textHead, { ngrams: 2, sublinear: true, analyzer: 'word' });
}

/** Predict long-stay risk probability from a raw profile using LightGBM + optional text head. */
export function predictAdoptionRisk(model, profile) {
  const features = buildAdoptionFeatureVector(profile, model);
  let raw = 0;
  for (const tree of model.trees) {
    raw += evaluateTree(tree, features);
  }
  if (model.text_head) {
    raw += model.text_head.alpha * predictTextLogit(profile.Description, model.text_head);
  }
  return model.objective === 'binary' ? 1 / (1 + Math.exp(-raw)) : raw;
}

/** Build the exact feature vector expected by adoption_risk_model.json. */
export function buildAdoptionFeatureVector(profile, model) {
  const vec = [];
  const kept = model.breeds ? new Set([0, ...model.breeds]) : null;
  for (const col of TABULAR_COLS) {
    let value = Number(profile[col] ?? 0);
    // Rare breeds were pooled into one category during training.
    if (kept && (col === 'Breed1' || col === 'Breed2') && !kept.has(value)) value = OTHER_BREED;
    vec.push(value);
  }
  const desc = normalizeText(profile.Description);
  vec.push(Array.from(desc).length); // code points, like Python len()
  vec.push((desc.match(WORD_RE) || []).length);
  vec.push((String(profile.Name ?? '').match(WORD_RE) || []).length > 0 ? 1 : 0);
  vec.push(Number(profile.Breed2 ?? 0) > 0 ? 1 : 0);
  vec.push(Number(profile.Fee ?? 0) === 0 ? 1 : 0);

  // Domain interaction features (mirrored in notebook shared-features)
  const type = vec[0];
  const age = vec[1];
  const color1 = vec[5];
  const color2 = vec[6];
  const color3 = vec[7];
  const vacc = vec[10];
  const deworm = vec[11];
  const ster = vec[12];
  const qty = vec[14];
  const fee = vec[15];
  const video = vec[17];
  const photo = vec[18];

  vec.push(Math.log1p(Math.max(age, 0)));
  vec.push(age <= 3 ? 1 : 0);
  vec.push(age >= 60 ? 1 : 0);
  vec.push(qty > 1 ? 1 : 0);
  vec.push((vacc === 1 ? 1 : 0) + (deworm === 1 ? 1 : 0) + (ster === 1 ? 1 : 0));
  vec.push((vacc === 3 ? 1 : 0) + (deworm === 3 ? 1 : 0) + (ster === 3 ? 1 : 0));
  vec.push((color1 > 0 ? 1 : 0) + (color2 > 0 ? 1 : 0) + (color3 > 0 ? 1 : 0));
  vec.push(photo > 0 ? 1 : 0);
  vec.push(video > 0 ? 1 : 0);
  vec.push(photo / Math.max(qty, 1));
  vec.push(fee / Math.max(qty, 1));
  vec.push((type === 2 ? 1 : 0) * age);

  if (model.tfidf_vocab && model.tfidf_idf) {
    const tfidfVec = computeTfidf(desc, model.tfidf_vocab, model.tfidf_idf);
    for (let i = 0; i < tfidfVec.length; i++) {
      vec.push(tfidfVec[i]);
    }
  }
  return vec;
}

/** Overlap of each output cell with the input pixels it covers. */
function areaWeights(inSize, outSize) {
  const cells = [];
  const scale = inSize / outSize;
  for (let i = 0; i < outSize; i++) {
    const lo = i * scale;
    const hi = (i + 1) * scale;
    const start = Math.floor(lo);
    const end = Math.min(inSize, Math.ceil(hi));
    const weights = [];
    for (let j = start; j < end; j++) {
      weights.push(Math.max(0, Math.min(hi, j + 1) - Math.max(lo, j)) / scale);
    }
    cells.push({ start, weights });
  }
  return cells;
}

/**
 * Area-average an opaque RGBA buffer to size x size. Matches area_resize() in the
 * notebook. Canvas drawImage() scaling is not used because it differs by browser.
 */
export function areaResizeRgba(rgba, width, height, size = 128) {
  const cols = areaWeights(width, size);
  const rows = areaWeights(height, size);
  const out = new Float64Array(size * size * 4);
  const line = new Float64Array(size * 3);
  for (let oy = 0; oy < size; oy++) {
    const { start: y0, weights: wy } = rows[oy];
    for (let k = 0; k < wy.length; k++) {
      line.fill(0);
      const rowBase = (y0 + k) * width;
      for (let ox = 0; ox < size; ox++) {
        const { start: x0, weights: wx } = cols[ox];
        for (let m = 0; m < wx.length; m++) {
          const src = (rowBase + x0 + m) * 4;
          line[ox * 3] += rgba[src] * wx[m];
          line[ox * 3 + 1] += rgba[src + 1] * wx[m];
          line[ox * 3 + 2] += rgba[src + 2] * wx[m];
        }
      }
      for (let ox = 0; ox < size; ox++) {
        const dst = (oy * size + ox) * 4;
        out[dst] += line[ox * 3] * wy[k];
        out[dst + 1] += line[ox * 3 + 1] * wy[k];
        out[dst + 2] += line[ox * 3 + 2] * wy[k];
      }
    }
    for (let ox = 0; ox < size; ox++) out[(oy * size + ox) * 4 + 3] = 255;
  }
  return out;
}

// numpy.rint rounds halves to the nearest even number; Math.round does not.
function roundHalfEven(x) {
  const r = Math.round(x);
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/**
 * Neural network input: the whole photo area-averaged to size x size RGB, values 0-255.
 * Matches photo_input() in the notebook.
 */
export function photoInput(rgba, width, height, size = 224) {
  const small = areaResizeRgba(rgba, width, height, size);
  const out = new Float32Array(size * size * 3);
  for (let i = 0; i < size * size; i++) {
    for (let c = 0; c < 3; c++) out[i * 3 + c] = roundHalfEven(small[i * 4 + c]);
  }
  return out;
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** Turn the network's raw outputs into a popularity score (1-100) and photo tips. */
export function interpretPhoto(logits, meta) {
  const score = Math.min(100, Math.max(1, sigmoid(logits[0]) * 100));
  const tips = meta.tips
    .filter((tip) => {
      const p = sigmoid(logits[tip.index]);
      return (tip.bad === 1 ? p : 1 - p) >= tip.threshold;
    })
    .map((tip) => tip.advice);
  return { score, tips };
}
