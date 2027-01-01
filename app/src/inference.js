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

const subtreeStats = new WeakMap();

function getSubtreeStats(node) {
	let stats = subtreeStats.get(node);
	if (stats) return stats;
	if (node.leaf_value !== undefined) {
		stats = { sum: node.leaf_value, count: 1, mean: node.leaf_value };
	} else {
		const left = getSubtreeStats(node.left_child);
		const right = getSubtreeStats(node.right_child);
		const sum = left.sum + right.sum;
		const count = left.count + right.count;
		stats = { sum, count, mean: sum / count };
	}
	subtreeStats.set(node, stats);
	return stats;
}

function stepTree(node, features) {
	let val = Number(features[node.split_feature] ?? NaN);
	let goLeft;
	if (node.decision_type === '==') {
		goLeft = !Number.isNaN(val) && categoriesOf(node).has(Math.trunc(val));
	} else if (Number.isNaN(val) && node.missing_type === 'NaN') {
		goLeft = Boolean(node.default_left);
	} else {
		// LightGBM treats NaN as 0 when the split saw no missing values in training.
		if (Number.isNaN(val)) val = 0;
		goLeft = val <= node.threshold;
	}
	return goLeft ? node.left_child : node.right_child;
}

export function evaluateTree(node, features) {
	let cur = node;
	while (cur.leaf_value === undefined) {
		cur = stepTree(cur, features);
	}
	return cur.leaf_value;
}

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

const DEFAULT_FEATURE_NAMES = [
	...TABULAR_COLS,
	'desc_len', 'desc_words', 'has_name', 'is_mixed_breed', 'is_free',
	'age_log', 'is_young', 'is_senior', 'is_litter', 'care_done', 'care_unknown',
	'num_colors', 'has_photo', 'has_video', 'photos_per_pet', 'fee_per_pet', 'cat_x_age'
];

export function predictAdoptionRiskWithDrivers(model, profile) {
	const features = buildAdoptionFeatureVector(profile, model);
	const deltas = new Float64Array(features.length);
	let baseline = 0;
	let raw = 0;

	for (const tree of model.trees) {
		let cur = tree;
		let curMean = getSubtreeStats(cur).mean;
		baseline += curMean;
		while (cur.leaf_value === undefined) {
			const next = stepTree(cur, features);
			const nextMean = getSubtreeStats(next).mean;
			deltas[cur.split_feature] += nextMean - curMean;
			cur = next;
			curMean = nextMean;
		}
		raw += cur.leaf_value;
	}

	let textDelta = 0;
	if (model.text_head) {
		const textLogit = predictTextLogit(profile.Description, model.text_head);
		const alpha = model.text_head.alpha ?? 1;
		const textBaseline = alpha * (model.text_head.intercept ?? 0);
		baseline += textBaseline;
		textDelta = alpha * textLogit - textBaseline;
		raw += alpha * textLogit;
	}

	const names = model.feature_names || DEFAULT_FEATURE_NAMES;
	const contributions = [];
	for (let i = 0; i < deltas.length; i++) {
		if (deltas[i] !== 0) {
			contributions.push({
				feature: names[i] ?? `feature_${i}`,
				index: i,
				delta: deltas[i]
			});
		}
	}
	if (textDelta !== 0) {
		contributions.push({ feature: 'Description_text', index: -1, delta: textDelta });
	}
	contributions.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));

	const prob = model.objective === 'binary' ? 1 / (1 + Math.exp(-raw)) : raw;
	return { prob, raw, baseline, textDelta, contributions };
}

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

/** Name of the photo preprocessing below. It must equal `preprocess` in photo_model.json. */
export const PHOTO_PREPROCESS_ID = 'whole-photo-area-224-v1';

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

/**
 * Turn the network's raw outputs into a popularity score (1-100) and photo tips.
 * When `meta.blur_calibrator` and `lapVar` are present, combines the CNN Blur logit
 * with native center-50% Laplacian sharpness (`lapCenter50`).
 */
export function interpretPhoto(logits, meta, lapVar = null) {
	// An old cached network with new settings, or the reverse, must not produce a number.
	if (Array.isArray(meta.outputs) && logits.length !== meta.outputs.length) {
		throw new Error(`Photo model files do not match: ${logits.length} outputs, settings expect ${meta.outputs.length}`);
	}
	if (meta.preprocess !== undefined && meta.preprocess !== PHOTO_PREPROCESS_ID) {
		throw new Error(`Photo model files do not match: trained on ${meta.preprocess}, this page uses ${PHOTO_PREPROCESS_ID}`);
	}
	// How far the photo lies from the training pet photos. About 1 is typical. The threshold flags 1% of pet photos.
	// It is only a warning: it was tested on 24 made-up pictures only, never on real non-pet photos.
	const range = meta.out_of_range;
	const distance = range ? logits[range.index] : undefined;
	const unusual = range ? !(distance <= range.threshold) : false;
	const far = range ? { distance, unusual } : {};
	const score = Math.min(100, Math.max(1, sigmoid(logits[0]) * 100));
	const tips = meta.tips
		.filter((tip) => {
			const p = sigmoid(logits[tip.index]);
			return (tip.bad === 1 ? p : 1 - p) >= tip.threshold;
		})
		.map((tip) => tip.advice);

	const cal = meta.blur_calibrator;
	if (cal && typeof lapVar === 'number' && Number.isFinite(lapVar)) {
		const blurIdx = cal.index ?? (Array.isArray(meta.outputs) ? meta.outputs.indexOf('Blur') : 12);
		if (blurIdx >= 0 && blurIdx < logits.length) {
			const z = (cal.intercept ?? 0) + (cal.coef_logit ?? 0) * logits[blurIdx] + (cal.coef_lap ?? 0) * lapVar;
			const threshold = cal.threshold ?? 0.5;
			const advice = cal.advice ?? 'The photo looks blurry: hold steady in bright light or tap to focus on the pet.';
			if (sigmoid(z) >= threshold && !tips.includes(advice)) {
				tips.push(advice);
			}
		}
	}
	const head = meta.risk_head;
	// An unusual picture must not move the shown risk.
	if (!head || unusual || !Number.isFinite(logits[head.index])) return { score, tips, ...far };
	return { score, tips, ...far, riskShift: Math.min(head.high, Math.max(head.low, logits[head.index] - head.centre)) };
}

/**
 * The network's raw outputs, built from one PE-Core feature vector. `heads` holds, in this order: 13 rows of 768
 * weights (popularity, then the 12 photo labels), 13 biases, then the range check's mean (768), 32 directions,
 * 32 scales and the weight of what is left over. `risk` is head.json: its weights use the feature as it is,
 * everything else uses it at length 1.
 */
export function peOutputs(feature, heads, risk) {
	const d = feature.length;
	const rows = 13;
	const directions = 32;
	if (heads.length !== rows * d + rows + d + directions * d + directions + 1) throw new Error('The photo files do not match');
	let square = 0;
	for (let i = 0; i < d; i++) square += feature[i] * feature[i];
	const unit = new Float64Array(d);
	for (let i = 0; i < d; i++) unit[i] = feature[i] / Math.max(Math.sqrt(square), 1e-8);
	const out = new Float64Array(rows + 2);
	for (let k = 0; k < rows; k++) {
		let z = heads[rows * d + k];
		for (let i = 0; i < d; i++) z += heads[k * d + i] * unit[i];
		out[k] = z;
	}
	const score = Math.min(0.99, Math.max(0.01, out[0]));
	out[0] = Math.log(score / (1 - score)); // interpretPhoto() applies the sigmoid again
	out[rows] = encoderShift(feature, risk);
	const mean = rows * d + rows;
	const basis = mean + d;
	const scale = basis + directions * d;
	const away = unit.map((v, i) => v - heads[mean + i]);
	let left = away.reduce((sum, v) => sum + v * v, 0);
	let far = 0;
	for (let j = 0; j < directions; j++) {
		let p = 0;
		for (let i = 0; i < d; i++) p += heads[basis + j * d + i] * away[i];
		left -= p * p;
		far += (p * heads[scale + j]) ** 2;
	}
	out[rows + 1] = (far + left * heads[scale + directions]) / d;
	return out;
}

export function encoderShift(features, meta) {
	if (features.length !== meta.weights.length) throw new Error('The photo files do not match');
	let z = meta.bias;
	for (let i = 0; i < features.length; i++) z += meta.weights[i] * features[i];
	return Math.min(meta.high, Math.max(meta.low, z));
}

/**
 * Chance of still waiting after 100 days, for information only. `slow` holds its own trees and text weights and
 * shares the word lists of `model`. `shift` with `kind` ('photo') is used only if that term
 * passed its gate. The answer is never above `ceiling`, the chance of waiting over 30 days.
 */
export function predictSlowRisk(model, slow, profile, { shift, kind, ceiling = 1 } = {}) {
	const { word, char } = model.text_head;
	const own = {
		trees: slow.trees,
		objective: 'binary',
		feature_names: model.feature_names,
		breeds: model.breeds,
		text_head: {
			alpha: model.text_head.alpha,
			intercept: slow.intercept,
			word: { ...word, coef: slow.word },
			char: { ...char, coef: slow.char }
		}
	};
	const raw = predictAdoptionRisk(own, profile);
	const used = Number.isFinite(shift) && slow.heads[kind] ? kind : 'profile';
	const [intercept, coefProfile, coefPhoto = 0] = slow.heads[used];
	const logit = Math.log(raw / (1 - raw));
	return {
		raw,
		prob: Math.min(ceiling, sigmoid(intercept + coefProfile * logit + (used === 'profile' ? 0 : coefPhoto * shift))),
		used
	};
}

/** Profile risk adjusted for the photo. Shown to the rescuer only: goals and sponsor order use the profile risk. */
export function riskWithPhoto(prob, riskShift, head) {
	return sigmoid(head.intercept + head.coef_profile * Math.log(prob / (1 - prob)) + head.coef_photo * riskShift);
}
