import { predictAdoptionRisk, predictAdoptionRiskWithDrivers, predictSlowRisk, riskWithPhoto } from './inference.js';
import { PHOTO_DOWNLOAD_BYTES, PhotoChecker } from './photo.js';
import { drawRibbon, drawVisitors, watchRibbons } from './ribbon.js?v=9';
import { reorder, shower, spring } from './motion.js';
import {
	CARE_COSTS_MYR,
	allocateSponsorPool,
	applySimulatedPledge,
	compareDeploymentOptions,
	computeCarePlan,
	backupFoodSen,
	filterSponsorPets,
	foodMonths,
	formatMyr,
	petCareTags
} from './fundraising.js?v=9';
import { amountText, currency, localise, setCurrency, toLocal, toMyr, unit } from './currency.js';
import { DEMO_PETS } from './demoPets.js';
import { initHome } from './home.js';
import {
	MAX_COST_MYR,
	MAX_PLEDGE_MYR,
	MAX_POOL_MYR,
	MIN_PLEDGE_MYR,
	checkPledgeRateLimit,
	parseAmount,
	validateImageFile,
	validateProfileInput
} from './safeguards.js';
import {
	LINK_VERSION,
	ageInMonths,
	ageInWords,
	cleanShownText,
	describeText,
	groupNotes,
	imageSize,
	migrateLink,
	reviewReasons,
	roundedRisk
} from './checks.js';
import { careCard, download, samplePhoto, signed, toCsv } from './share.js';
import { checkCampaign } from './sign.js';
import { breedList } from './breeds.js?v=9';
import { addReceipt, careStatus, proofTotals, sampleReceiptSen } from './proof.js';

/** Photos above this many pixels could exhaust a phone's memory while decoding. */
const MAX_PHOTO_PIXELS = 50_000_000;
const DRAFT_KEY = 'fur-raiser-draft';
// The smallest WebAssembly module that uses SIMD. The photo runtime needs SIMD.
const SIMD_TEST = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);

let adoptionModel = null;
let slowModel = null; // the optional 100-day model, fetched when asked for
let photoMeta = null;
let labels = null;
let photo = null; // { score, tips, riskShift?, unusual? } for the current upload
let photoRequest = 0;
let previewUrl = null;
let plan = null;
let currentDisplay = null;
let currentProfile = null;
let currentReview = [];
let currentAdvisory = [];
let scoring = false;
let currentDrivers = [];
let localV9 = false;
let v9Request = null;
const useV9 = document.documentElement.dataset.localV9 === 'true';
if (useV9) {
	const button = document.createElement('button');
	button.id = 'v9-check';
	button.type = 'button';
	button.className = 'btn-secondary';
	button.hidden = true;
	button.textContent = 'Use V9 for this plan';
	const note = document.createElement('p');
	note.id = 'v9-status';
	note.className = 'muted';
	note.setAttribute('role', 'status');
	const gallery = document.createElement('input');
	gallery.type = 'file';
	gallery.multiple = true;
	gallery.accept = 'image/jpeg,image/png,image/webp';
	gallery.id = 'v9-gallery';
	const label = document.createElement('label');
	label.id = 'v9-gallery-label';
	label.hidden = true;
	label.append('Optional V9 photos · the listing photo comes first', gallery);
	document.getElementById('metric-risk').closest('.metrics-row').after(label, button, note);
	button.addEventListener('click', async () => {
		if (!plan || fromLink || ledger.length || v9Request) return;
		if (localV9) { runAnalysis(); return; }
		const request = new AbortController();
		v9Request = request;
		const before = plan;
		const file = photo?.file;
		const files = [...(file ? [file] : []), ...gallery.files];
		gallery.disabled = true;
		button.disabled = true;
		note.textContent = 'Checking this listing with V9 on this computer…';
		const timeout = setTimeout(() => request.abort(), 120000);
		try {
			const payload = { profile: currentProfile };
			if (files.length > 30 || files.reduce((a,f) => a + f.size,0) > 12 * 1024 * 1024) throw Error('size');
			payload.photos = [];
			for (const image of files) {
				payload.photos.push(await new Promise((resolve, reject) => {
					const reader = new FileReader();
					reader.onload = () => resolve(reader.result.split(',')[1]);
					reader.onerror = reject;
					reader.readAsDataURL(image);
				}));
			}
			const res = await fetch('/api/v9', {method: 'POST', signal: request.signal,
				headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
			if (!res.ok) throw Error('unavailable');
			const result = await res.json();
			const p = result.probability;
			if (result.model !== 'v9' || result.photos !== files.length || !Number.isFinite(p) || p < 0 || p > 1) throw Error('invalid');
			if (before !== plan || v9Request !== request || ledger.length || fromLink || file !== photo?.file) return;
			v9Request = null;
			runAnalysis(p);
			note.textContent = 'V9 · ' + (result.photos ? result.photos + ' photo(s)' : 'profile only') + '. ' + note.textContent;
		} catch (err) {
			if (request === v9Request) note.textContent = err.message === 'size'
				? 'V9 accepts up to 30 photos and 12 MB total. The browser estimate remains active.'
				: 'V9 unavailable. The browser estimate remains active.';
		} finally {
			clearTimeout(timeout);
			if (request === v9Request) v9Request = null;
			if (!v9Request) gallery.disabled = button.disabled = false;
		}
	});
}
let ledger = [];
let auditLog = [];
let receipts = {}; // value of sample receipts for each need, in sen
let reviewed = false; // a simulated person has approved this flagged campaign
let opened = null; // the shared link this campaign came from: { key, data, status, code }
let link = null; // the link ready to copy: { key, url, code }
let fromLink = false;
let keepSaved = false; // after a bad link, typing must not replace the saved draft
let photoConsent = false;
let draftTimer = null;
const costs = { ...CARE_COSTS_MYR };
let rateState = { timestamps: [], lastPledgeAt: 0 };
let demoRiskCache = null; // { model, entries: Array<{ pet, longStayProb }> }
const checker = new PhotoChecker();

const $ = (id) => document.getElementById(id);
const form = $('pet-form');
const photoInput = $('photo-input');
const analyzeBtn = $('analyze-btn');
const copySummaryBtn = $('copy-summary-btn');
const copyLinkBtn = $('copy-link-btn');
const resetCampaignBtn = $('reset-campaign-btn');
const presetButtons = [$('preset-senior-dog'), $('preset-kitten-litter'), $('preset-blank')];

function photoSupported() {
	try {
		return typeof WebAssembly === 'object' && WebAssembly.validate(SIMD_TEST) &&
			typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined';
	} catch {
		return false;
	}
}

async function fetchJson(path) {
	// Always check with the server, so an old cached file is never paired with a newer one.
	const signal = typeof AbortSignal.timeout === 'function' ? AbortSignal.timeout(30_000) : undefined;
	const res = await fetch(path, { cache: 'no-cache', signal });
	if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
	return res.json();
}

async function loadRiskModel() {
	if (adoptionModel && labels) return true;
	try {
		const [model, names] = await Promise.all([
			fetchJson('./models/adoption_risk_model.json'),
			fetchJson('./models/labels.json')
		]);
		if (!Array.isArray(model.trees) || !Array.isArray(model.feature_names) || !Array.isArray(names.breeds)) {
			throw new Error('Risk model files are incomplete');
		}
		[adoptionModel, labels] = [model, names];
		fillSelect(form.elements.State, labels.states, 'StateID', 'StateName');
		fillSelect(form.elements.Color1, labels.colors, 'ColorID', 'ColorName');
		fillSelect(form.elements.Color2, labels.colors, 'ColorID', 'ColorName', 'None');
		fillSelect(form.elements.Color3, labels.colors, 'ColorID', 'ColorName', 'None');
		fillBreeds();
		return true;
	} catch (err) {
		console.error('Risk model loading failed:', err);
		adoptionModel = labels = null;
		return false;
	}
}

/** The photo check is optional: its failure must not stop the risk estimate. */
async function loadPhotoSettings() {
	if (photoMeta) return true;
	if (!photoSupported()) return false;
	try {
		const meta = await fetchJson('./models/photo_model.json');
		if (!Array.isArray(meta.tips) || !Array.isArray(meta.outputs) || !meta.size) throw new Error('Photo settings are incomplete');
		photoMeta = meta;
		return true;
	} catch (err) {
		console.error('Photo settings loading failed:', err);
		photoMeta = null;
		return false;
	}
}

async function loadModels() {
	const badge = $('model-status-badge');
	const retry = $('retry-load');
	retry.disabled = true;
	badge.textContent = 'Getting ready…';
	const settings = loadPhotoSettings();
	const riskOk = await loadRiskModel();
	const photoOk = Boolean(photoMeta);
	retry.disabled = false;
	const supported = photoSupported();
	retry.classList.toggle('hidden', riskOk && (photoOk || !supported));
	$('home-error').classList.toggle('hidden', riskOk);
	$('photo-unsupported').classList.toggle('hidden', supported);
	photoInput.disabled = !(riskOk && photoOk) || ledger.length > 0;
	if (!riskOk) {
		badge.textContent = 'Unavailable: the model didn’t load, so we show no guess';
		badge.className = 'badge badge-warn';
		for (const b of presetButtons) b.disabled = true;
		$('door-help').disabled = true;
		analyzeBtn.disabled = true;
		return false;
	}
	badge.textContent = photoOk ? 'Ready. The photo check loads when you add one.' : 'Ready, but the photo check is unavailable';
	badge.className = photoOk ? 'badge badge-ok' : 'badge badge-ok badge-partial';
	analyzeBtn.disabled = ledger.length > 0;
	$('door-help').disabled = false;
	for (const b of presetButtons) b.disabled = ledger.length > 0;
	renderPool();
	if (supported && !photoOk) {
		retry.disabled = true;
		badge.textContent = 'Ready for profiles. Preparing photo settings…';
		settings.then((available) => {
			retry.disabled = false;
			retry.classList.toggle('hidden', available);
			photoInput.disabled = !available || ledger.length > 0;
			badge.textContent = available ? 'Ready. The photo check loads when you add one.' : 'Ready, but the photo check is unavailable';
			badge.className = available ? 'badge badge-ok' : 'badge badge-ok badge-partial';
		});
	}
	return true;
}

function fillSelect(select, rows, idKey, nameKey, emptyLabel = null) {
	const options = rows.map((r) => new Option(r[nameKey], r[idKey]));
	if (emptyLabel) options.unshift(new Option(emptyLabel, 0));
	select.replaceChildren(...options);
}

function fillBreeds() {
	const type = Number(form.elements.Type.value);
	// Every breed in the training data; the model itself still tells only the common ones apart.
	const breeds = breedList(type)
		.sort((a, b) => String(a.BreedName).localeCompare(String(b.BreedName)));
	fillSelect(form.elements.Breed1, breeds, 'BreedID', 'BreedName');
	fillSelect(form.elements.Breed2, breeds, 'BreedID', 'BreedName', 'None');
	selectByText(form.elements.Breed1, type === 1 ? 'Mixed Breed' : 'Domestic Short Hair');
}

function selectByText(select, text) {
	const match = [...select.options].find((o) => o.text.trim() === text);
	if (match) select.value = match.value;
}

function readFormProfile() {
	const fd = new FormData(form);
	const profile = Object.fromEntries(
		['Name', 'Description', 'Quantity', 'Fee', 'PhotoAmt', 'VideoAmt'].map((k) => [k, fd.get(k)])
	);
	profile.Fee = toMyr(profile.Fee);
	// Years are converted to whole months, the unit the model was trained on.
	const months = ageInMonths(fd.get('Age'), fd.get('AgeUnit'));
	profile.Age = Number.isFinite(months) ? Math.round(months) : fd.get('Age');
	for (const k of ['Type', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3', 'MaturitySize',
		'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State']) {
		profile[k] = Number(fd.get(k));
	}
	return profile;
}

function updateAgeWords() {
	const months = ageInMonths(form.elements.Age.value, form.elements.AgeUnit.value);
	$('age-words').textContent = Number.isFinite(months) && months >= 0 && months <= 360 ? `= ${ageInWords(Math.round(months))}` : '';
}

function showError(el, msg) {
	el.classList.toggle('hidden', !msg);
	el.textContent = msg || '';
}

function showList(listId, wrapId, items) {
	$(listId).replaceChildren(...items.map((r) => element('li', r)));
	$(wrapId).classList.toggle('hidden', !items.length);
}

function clearPlan() {
	v9Request?.abort();
	v9Request = null;
	localV9 = false;
	if (useV9) {
		$('v9-check').hidden = true;
		$('v9-gallery-label').hidden = true;
		$('v9-gallery').value = '';
		$('v9-gallery').disabled = false;
		$('v9-check').disabled = false;
		$('v9-status').textContent = '';
		$('link-details').hidden = false;
	}
	plan = null;
	receipts = {};
	currentProfile = null;
	currentReview = [];
	currentAdvisory = [];
	$('plan-title').textContent = 'Care plan';
	if (location.hash.startsWith('#pet=')) history.replaceState(history.state, '', location.pathname + location.search);
	currentDisplay = null;
	currentDrivers = [];
	for (const id of ['metric-risk', 'metric-paw', 'metric-goal']) $(id).textContent = '—';
	for (const id of ['food-months', 'photo-risk', 'group-notes']) $(id).textContent = '';
	showList('review-list', 'review-box', []);
	showList('donor-review-list', 'donor-review-box', []);
	showList('advisory-list', 'advisory-box', []);
	showList('donor-advisory-list', 'donor-advisory-box', []);
	$('risk-factors-list').replaceChildren(element('li', 'Work out the plan to see what moved the number.'));
	copySummaryBtn.disabled = true;
	copyLinkBtn.disabled = true;
	for (const id of ['copy-chat', 'save-card', 'copy-widget']) $(id).disabled = true;
	$('campaign-code').textContent = '';
	reviewed = false;
	$('link-details').open = false;
	$('link-preview').textContent = '';
	$('link-length').textContent = '';
	$('open-donor').disabled = true;
	$('copy-status').textContent = '';
	$('copy-link-status').textContent = '';
	$('donor-campaign-card').classList.add('hidden');
	$('care-passport').classList.add('hidden');
	$('copy-passport').disabled = true;
	$('passport-copy-status').textContent = '';
	$('unverified-note').classList.add('hidden');
	$('donor-drivers-list').replaceChildren();
	$('photo-tips-list').replaceChildren();
	$('milestones-list').replaceChildren(element('p', 'No pet here yet. Make a plan under For rescuers.'));
	$('proof-list').replaceChildren();
	$('proof-summary').textContent = '';
	showError($('pledge-error'), '');
	renderPool();
}

const FEATURE_GROUPS = {
	Age: 'age', age_log: 'age', is_young: 'age', is_senior: 'age', cat_x_age: 'age',
	Vaccinated: 'care', Dewormed: 'care', Sterilized: 'care', care_done: 'care', care_unknown: 'care',
	Health: 'health',
	Quantity: 'quantity', is_litter: 'quantity',
	PhotoAmt: 'photos', has_photo: 'photos', photos_per_pet: 'photos',
	VideoAmt: 'videos', has_video: 'videos',
	Description_text: 'description', desc_len: 'description', desc_words: 'description',
	Breed1: 'breed', Breed2: 'breed', is_mixed_breed: 'breed',
	Fee: 'fee', is_free: 'fee', fee_per_pet: 'fee',
	MaturitySize: 'size', FurLength: 'fur', State: 'state', Type: 'type', Gender: 'gender',
	Color1: 'color', Color2: 'color', Color3: 'color', num_colors: 'color', has_name: 'name'
};

function groupLabel(group, profile) {
	switch (group) {
		case 'age': return `Age (${profile.Age} months)`;
		case 'care': return 'Vaccines, deworming and neutering';
		case 'health': return `Health (${['', 'Healthy', 'Minor injury', 'Serious injury'][profile.Health] || profile.Health})`;
		case 'quantity': return `Quantity (${profile.Quantity})`;
		case 'photos': return `Photos listed (${profile.PhotoAmt}, self-reported)`;
		case 'videos': return `Videos listed (${profile.VideoAmt}, self-reported)`;
		case 'description': return 'Their story';
		case 'breed': return 'Breed profile';
		case 'fee': return `Adoption fee (${amountText(Number(profile.Fee))})`;
		case 'size': return 'Maturity size';
		case 'fur': return 'Fur length';
		case 'state': return 'State';
		case 'type': return Number(profile.Type) === 2 ? 'Species (Cat)' : 'Species (Dog)';
		case 'gender': return 'Gender';
		case 'color': return 'Coat colour';
		case 'name': return 'Pet name';
		default: return group;
	}
}

function formatModelDrivers(profile, contributions) {
	const grouped = new Map();
	for (const { feature, delta } of contributions) {
		const group = FEATURE_GROUPS[feature] || feature;
		grouped.set(group, (grouped.get(group) || 0) + delta);
	}
	const ranked = [...grouped.entries()]
		.filter(([, delta]) => Math.abs(delta) >= 0.005)
		.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
		.slice(0, 5);
	if (!ranked.length) return ['Nothing stands out. This looks like an average listing.'];
	return ranked.map(([group, delta]) => {
		const dir = delta >= 0 ? 'higher' : 'lower';
		return `${groupLabel(group, profile)} · ${dir} estimate`;
	});
}

function encodePetHash(profile) {
	const bytes = new TextEncoder().encode(JSON.stringify(profile));
	let bin = '';
	for (const b of bytes) bin += String.fromCharCode(b);
	return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function decodePetHash(hash) {
	if (!hash || !hash.startsWith('#pet=')) return null;
	if (hash.length > 85000) throw new Error('Oversized profile');
	const b64 = hash.slice(5).replace(/-/g, '+').replace(/_/g, '/');
	const bin = atob(b64);
	const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
	return JSON.parse(new TextDecoder().decode(bytes));
}

function readCosts() {
	const values = costInputs.map((input) => parseAmount(input.value, toLocal(MAX_COST_MYR)));
	const ok = !values.includes(null);
	showError($('cost-error'), ok ? '' : `Enter all costs from ${amountText(0)} to ${amountText(MAX_COST_MYR)} with up to two decimal places.`);
	if (ok) costInputs.forEach((input, i) => { costs[input.dataset.cost] = Number(toMyr(values[i])); });
	return ok;
}

function runAnalysis(v9Probability) {
	$('plan-stale').classList.add('hidden');
	if (!adoptionModel || scoring) return;
	if (ledger.length > 0) {
		showError($('form-error'), 'You’ve already given in this practice run. Press “Start again” at the end of the journey to try another pet.');
		return;
	}
	clearPlan();
	$('milestones-list').replaceChildren();
	const validation = validateProfileInput(readFormProfile());
	showError($('form-error'), validation.errors.join(' '));
	if (!readCosts() || !validation.ok) return;

	const { profile, display } = validation;
	const t0 = performance.now();
	localV9 = useV9 && Number.isFinite(v9Probability);
	const { prob, contributions } = localV9 ? {prob: v9Probability, contributions: []}
		: predictAdoptionRiskWithDrivers(adoptionModel, profile);
	const elapsed = performance.now() - t0;
	const lat = $('evidence-latency');
	if (lat) lat.textContent = localV9 ? 'V9 · local service' : `${elapsed < 0.1 ? '< 0.1' : elapsed.toFixed(1)} ms`;
	plan = computeCarePlan(profile, prob, costs);
	currentProfile = profile;
	currentDisplay = { Name: cleanShownText(display.Name), Description: cleanShownText(display.Description) };
	currentDrivers = localV9 ? ['V9 uses the profile, description and any supplied photo. Individual factor estimates are unavailable.'] : formatModelDrivers(profile, contributions);
	// The listing-count check compares two predictions from the same browser model.
	currentReview = reviewReasons(adoptionModel, profile,
		localV9 ? predictAdoptionRisk(adoptionModel, profile) : prob, plan.goalSen);
	const backup = backupFoodSen(profile, prob, costs);
	currentAdvisory = backup
		? [`Check food on day 21. If this listing is still open, a second month would cost ${formatMyr(backup)} extra. This reserve is outside the goal. In our study, 1,032 of 3,325 young listings with a one-month plan waited longer.`]
		: [];
	const textWarning = describeText(profile.Description, adoptionModel);
	$('text-warning').textContent = textWarning ? textWarning : '';
	$('text-warning').classList.toggle('hidden', !textWarning);
	renderPlan();
	renderPool();
}

// Only the unedited visual preset should reuse the seated, bandaged Max mesh.
function matchesMax(p, name, breed) {
	return name === 'Max' && breed === 'Mixed Breed' && Number(p.Type) === 1 &&
		Number(p.Age) === 84 && Number(p.Quantity) === 1 && Number(p.Health) === 3 &&
		Number(p.MaturitySize) === 2 && Number(p.Color1) === 2 && !Number(p.Color2) &&
		!Number(p.Color3) && Number(p.FurLength) === 1 && !Number(p.Breed2);
}

function shortName(name) {
	const plain = name.split(' · ')[0].replace(' (Your Pet)', '');
	return plain.length > 18 ? `${plain.slice(0, 17)}…` : plain;
}

function nameGift(sen) {
	const shown = sen >= MIN_PLEDGE_MYR * 100 && sen <= MAX_PLEDGE_MYR * 100 ? sen : ledger[0]?.donorSen;
	$('trail-give').textContent = shown ? `Your ${formatMyr(Math.round(shown)).replace('.00', '')}` : 'Your gift';
}

/** Information only: nothing here reaches the goal, the food budget or the sponsor order. */
function renderSlow() {
	$('slow-box').classList.toggle('hidden', localV9);
	$('slow-btn').classList.toggle('hidden', Boolean(slowModel));
	if (!slowModel || localV9) {
		$('slow-risk').textContent = '';
		return;
	}
	const shift = photo?.riskShift;
	const over30 = shift === undefined ? plan.longStayProb : riskWithPhoto(plan.longStayProb, shift, photoMeta.risk_head);
	const { prob } = predictSlowRisk(adoptionModel, slowModel, currentProfile,
		{ shift, kind: 'photo', ceiling: over30 });
	$('slow-risk').textContent = `Chance of still waiting after 100 days: ${roundedRisk(prob)}. In past data about 28 in 100 listings waited that long. This doesn’t change the goal or the sponsor order.`;
}

async function loadSlowModel() {
	const button = $('slow-btn');
	button.disabled = true;
	$('slow-risk').textContent = 'Loading the 100-day outlook…';
	try {
		const slow = await fetchJson('./models/slow/model.json');
		if (!Array.isArray(slow.trees) || !slow.heads?.profile
			|| slow.word?.length !== adoptionModel.text_head.word.coef.length) throw new Error('100-day model files do not match');
		slowModel = slow;
		if (plan) renderPlan();
	} catch (err) {
		console.error('100-day model loading failed:', err);
		$('slow-risk').textContent = 'The 100-day outlook did not load. You can try again.';
	} finally {
		button.disabled = false;
	}
}

function renderPlan() {
	const risk = roundedRisk(plan.longStayProb);
	$('plan-title').textContent = currentDisplay.Name ? `${'Care plan for'} ${currentDisplay.Name}` : 'Care plan';
	$('metric-risk').textContent = `${risk} (${plan.urgencyTier})`;
	// Quarter and three-quarter marks of the scores this model gave held-out photos.
	const PAW_BANDS = [31, 43];
	$('metric-paw').dataset.score = photo ? photo.score.toFixed(0) : '';
	$('metric-paw').textContent = !photo ? 'Not added' : photo.unusual ? 'Unsure' : photo.score < PAW_BANDS[0] ? 'Low' : photo.score < PAW_BANDS[1] ? 'Typical' : 'High';
	$('metric-goal').textContent = formatMyr(plan.goalSen);
	const months = foodMonths(plan.longStayProb);
	$('food-months').textContent = `Food is budgeted for ${months} month${months > 1 ? 's' : ''}.`;
	$('photo-risk').textContent = localV9 || photo?.riskShift === undefined ? ''
		: `With this photo, the estimate is ${roundedRisk(riskWithPhoto(plan.longStayProb, photo.riskShift, photoMeta.risk_head))}. The goal and sponsor order still use ${risk}.`;
	renderSlow();
	if (useV9) {
		$('v9-check').hidden = fromLink || ledger.length > 0 || Boolean(photo?.unusual);
		$('v9-gallery-label').hidden = $('v9-check').hidden || localV9;
		$('v9-check').textContent = localV9 ? 'Return to browser estimate' : 'Use V9 for this plan';
		$('v9-status').textContent = localV9
			? 'V9 is active for this pet. Editing the listing restores the browser estimate. Switch back to share a link.'
			: $('v9-check').hidden ? '' : 'V9 runs in Python on this computer. Supply up to 30 photos (12 MB total) or use the profile and listed photo count.';
		$('link-details').hidden = localV9;
	}
	const notes = localV9 ? ['V9 is experimental. Check the plan manually, especially for kittens and puppies.'] : groupNotes(currentProfile);
	if (Number(currentProfile.Age) < 4) {
		const singleKitten = Number(currentProfile.Type) === 2 && Number(currentProfile.Quantity) === 1;
		notes.push(singleKitten
			? 'Plan a backup for food. Of 2,051 kittens listed alone under four months old, 622 waited over a month. Only 56 of those 622 had a profile estimate of 50% or more.'
			: 'For pets under four months, the profile model missed about 6 in 10 long waits at a 50% cutoff. Review the food budget even when the estimate is low.');
	}
	$('group-notes').textContent = notes.join(' ');
	showList('review-list', 'review-box', currentReview);
	showList('donor-review-list', 'donor-review-box', currentReview);
	showList('advisory-list', 'advisory-box', currentAdvisory);
	showList('donor-advisory-list', 'donor-advisory-box', currentAdvisory);
	$('unverified-note').classList.toggle('hidden', !fromLink);
	$('risk-factors-list').replaceChildren(...currentDrivers.map((d) => element('li', d)));
	copySummaryBtn.disabled = false;
	copyLinkBtn.disabled = localV9;
	if (!localV9 && (!fromLink || opened)) prepareLink();
	for (const id of ['copy-chat', 'save-card', 'copy-widget']) $(id).disabled = localV9;
	if ($('link-details').open) previewLink();
	$('open-donor').disabled = false;

	$('donor-pet-name').textContent = currentDisplay?.Name || 'Unnamed Pet';
	const raised = plan.milestones.reduce((s, m) => s + m.fundedSen, 0);
	$('quick-gift').textContent = raised < plan.goalSen
		? 'Choose a need · ' + formatMyr(plan.goalSen - raised) + ' left'
		: 'View funded needs';
	$('donor-goal-summary').textContent = `${formatMyr(raised)} of ${formatMyr(plan.goalSen)} funded · ${formatMyr(plan.goalSen - raised)} to go`;
	const goalProg = $('donor-goal-progress');
	if (goalProg) {
		goalProg.max = Math.max(1, plan.goalSen);
		goalProg.value = Math.min(plan.goalSen, raised);
		goalProg.setAttribute('aria-valuetext', `${formatMyr(raised)} of ${formatMyr(plan.goalSen)} funded`);
	}
	$('donor-drivers-list').replaceChildren(...currentDrivers.slice(0, 3).map((d) => element('li', d)));
	renderMeet(risk);
	const donorPhoto = $('donor-pet-photo');
	const isCat = Number(currentProfile.Type) === 2;
	const p = currentProfile;
	const breedText = form.elements.Breed1?.selectedOptions?.[0]?.text || '';
	const breed2Text = form.elements.Breed2?.selectedOptions?.[0]?.text || '';
	const isMax = matchesMax(p, currentDisplay?.Name, breedText);
	const traitData = {
		type: p.Type, c1: p.Color1, c2: p.Color2, c3: p.Color3,
		fur: p.FurLength, age: p.Age, count: p.Quantity,
		size: p.MaturitySize, health: p.Health, breed: breedText, breed2: breed2Text,
		name: currentDisplay?.Name || 'This pet', max: isMax ? '1' : '',
	};
	Object.assign(donorPhoto.closest('figure').dataset, traitData);
	const rescuerStage = $('rescuer-stage');
	if (rescuerStage) {
		rescuerStage.classList.remove('stale');
		Object.assign(rescuerStage.dataset, traitData);
	}
	const traitsEl = $('rescuer-traits');
	if (traitsEl) {
		const sizeName = ['', 'Small', 'Medium', 'Large', 'Extra Large'][p.MaturitySize] || '';
		const furName = ['', 'Short fur', 'Medium fur', 'Long fur'][p.FurLength] || '';
		const healthName = ['', 'Healthy', 'Minor injury', 'Serious injury'][p.Health] || '';
		const breedLabel = breed2Text && !/None|Other/i.test(breed2Text) && breed2Text !== breedText ? `${breedText} × ${breed2Text}` : breedText;
		traitsEl.textContent = [isCat ? 'Cat' : 'Dog', breedLabel, sizeName, furName, healthName].filter(Boolean).join(' · ');
	}
	const donorPhotoNote = $('donor-photo-note');
	donorPhoto.decoding = 'async';
	if (previewUrl && !photo?.isSample) {
		donorPhoto.src = previewUrl;
		donorPhoto.alt = 'Uploaded pet preview';
		donorPhoto.classList.remove('hidden');
		donorPhotoNote.classList.add('hidden');
	} else {
		const isMochi = isCat && currentDisplay?.Name === 'Mochi & Siblings' && p.Color1 === 1 && p.Color2 === 7 && p.Quantity === 3;
		donorPhoto.src = `./assets/${isMax ? 'max' : isMochi ? 'mochi' : isCat ? 'fictional-cat' : 'fictional-dog'}.webp`;
		donorPhoto.alt = isCat ? 'Generated fictional cat illustration' : 'Generated fictional dog illustration';
		donorPhoto.classList.remove('hidden');
		donorPhotoNote.classList.remove('hidden');
	}
	$('donor-campaign-card').classList.remove('hidden');
	$('care-passport').classList.remove('hidden');
	$('copy-passport').disabled = localV9;
	$('passport-summary').textContent = `The care plan for ${currentDisplay?.Name || 'this pet'} comes to ${formatMyr(plan.goalSen)}. Pick any need below — you can’t give more than it still needs, and no real money moves here.`;
	renderProof();

	const noTips = !photo ? 'Choose a photo to check framing, eyes and anything covering the pet.'
		: 'The framing, eye, cover and text checks found nothing. We don’t check for blur, so look yourself.';
	const tips = photo?.tips?.length ? photo.tips : [noTips];
	if (photo?.unusual) tips.unshift('This picture looks unlike the pet photos the model learned from, such as a screenshot or a drawing. The score and tips may not apply.');
	$('photo-tips-list').replaceChildren(...tips.map((x) => element('li', x)));
	// Keep open whatever the donor had open; a first render opens the first need.
	const list = $('milestones-list');
	const open = list.querySelector('details') && new Set([...list.querySelectorAll('details[open]')].map((d) => d.dataset.need));
	list.replaceChildren(...plan.milestones.map((m, i) => renderMilestone(m, open ? open.has(m.id) : i === 0)));
}

const NEEDS = {
	food_shelter: ['i-food'],
	vaccination: ['i-vaccine', 'Vaccination'],
	deworming: ['i-pill', 'Deworming'],
	sterilization: ['i-spay', 'Spay or neuter'],
	vet_medical: ['i-vet', 'Vet treatment']
};
const needTitle = (m) => (m.id === 'food_shelter' ? m.title.split(' · ')[0] : NEEDS[m.id]?.[1] ?? m.title);

function needIcon(id) {
	const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
	svg.setAttribute('aria-hidden', 'true');
	svg.setAttribute('class', 'need-icon');
	const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
	use.setAttribute('href', `#${NEEDS[id]?.[0] ?? 'i-paw'}`);
	svg.append(use);
	return svg;
}

function renderMeet(risk) {
	const p = currentProfile;
	const many = Number(p.Quantity) > 1;
	const kind = Number(p.Type) === 2 ? 'cat' : 'dog';
	const health = ['', '', 'has a minor injury', 'has a serious injury'][Number(p.Health)] ?? '';
	const name = currentDisplay.Name || 'Unnamed Pet';
	const breedText = form.elements.Breed1?.selectedOptions?.[0]?.text || '';
	const breed2Text = form.elements.Breed2?.selectedOptions?.[0]?.text || '';
	const breedLabel = breed2Text && !/None|Other/i.test(breed2Text) && breed2Text !== breedText ? `${breedText} × ${breed2Text}` : breedText;
	$('donor-pet-facts').textContent = [many ? `${p.Quantity} ${kind}s` : kind[0].toUpperCase() + kind.slice(1), breedLabel, ageInWords(p.Age), health]
		.filter(Boolean).join(' · ');
	$('donor-pet-story').textContent = currentDisplay.Description;
	$('donor-pet-story').classList.toggle('hidden', !currentDisplay.Description);
	$('donor-wait-line').textContent = `${risk[0].toUpperCase()}${risk.slice(1)} likely to wait more than a month for a home.`;
	$('trail-meet').textContent = `Meet ${name}`;
}

/**
 * How far the road home is lit. It follows the steps taken, not the money raised:
 * a gift reaches the last stop, and receipts carry it to the end.
 */
function renderRoad() {
	const funded = plan.milestones.filter((m) => m.fundedSen > 0);
	const proven = funded.filter((m) => careStatus(m, receipts[m.id]).stage === 'proven').length;
	const lit = funded.length ? [1, 1, 0.15 + 0.85 * (proven / funded.length)] : [1, 0.5, 0];
	document.querySelectorAll('.road-lit').forEach((road, i) => road.style.setProperty('--lit', lit[i]));
}

function renderProof() {
	renderRoad();
	const months = foodMonths(plan.longStayProb);
	const totals = proofTotals(plan.milestones, receipts);
	$('proof-summary').textContent = totals.fundedSen === 0
		? 'Nothing has been given yet. Once you give, your money waits here until a receipt shows the care was done.'
		: `${formatMyr(totals.releasedSen)} released with a sample receipt. ${formatMyr(totals.heldSen)} still held.`;
	const waiting = currentReview.length > 0 && !reviewed;
	$('reviewer-box').classList.toggle('hidden', !currentReview.length || totals.fundedSen === 0);
	$('reviewer-state').textContent = waiting
		? 'Your practice gift is held until a person has checked the claim. In this demo you can play the reviewer.'
		: 'A simulated reviewer approved this campaign. Receipts can now release money.';
	$('review-approve').disabled = !waiting;
	$('proof-list').replaceChildren(...plan.milestones.filter((m) => m.fundedSen > 0).map((m) => {
		const state = careStatus(m, receipts[m.id]);
		const row = element('article', '', `proof-item proof-${state.stage}`);
		const steps = element('ol', '', 'proof-steps');
		const proven = state.stage === 'proven';
		for (const [label, note, done] of [
			['Given', formatMyr(state.fundedSen), true],
			['Held', proven ? 'No longer held' : `${formatMyr(state.heldSen)} waiting for a receipt`, true],
			['Proven', state.releasedSen > 0 ? `${formatMyr(state.releasedSen)} released` : 'No receipt yet', state.releasedSen > 0]
		]) {
			const step = element('li', '', done ? 'done' : '');
			step.append(element('strong', label), element('span', note));
			steps.append(step);
		}
		row.dataset.need = m.id;
		const head = element('h3', '');
		head.tabIndex = -1;
		head.append(needIcon(m.id), document.createTextNode(needTitle(m)));
		row.append(head, steps);
		if (!proven) {
			const amount = sampleReceiptSen(m, months);
			const add = element('button', `Add a sample receipt for ${formatMyr(amount)}`, 'btn-secondary');
			add.type = 'button';
			add.addEventListener('click', () => {
				receipts = addReceipt(receipts, m, amount);
				renderProof();
				const again = $('proof-list').querySelector(`[data-need="${m.id}"]`);
				(again.querySelector('button') ?? again.querySelector('h3')).focus();
			});
			add.disabled = waiting;
			row.append(add, element('p', waiting ? 'Waiting for the review above.'
				: `The receipt is for ${formatMyr(amount)}; it releases at most the ${formatMyr(state.heldSen)} held here.`, 'muted'));
		}
		return row;
	}));
}

function element(tag, text, className = '') {
	const el = document.createElement(tag);
	el.textContent = text;
	if (className) el.className = className;
	return el;
}

// Nothing here has been checked. Say what a real service would have to see before paying each need.
const EVIDENCE = {
	food_shelter: 'proof that the pet is in the rescuer’s care',
	vaccination: 'a vet record showing the vaccines are still needed',
	deworming: 'a vet record showing deworming is still needed',
	sterilization: 'a vet record showing the pet is not yet neutered',
	vet_medical: 'a vet’s report on the injury or illness'
};

function renderMilestone(m, open) {
	const row = element('details', '', 'milestone-item');
	row.dataset.need = m.id;
	row.open = open;
	const summary = element('summary', '', 'milestone-summary');
	const bar = element('progress', '');
	bar.max = Math.max(1, m.goalSen);
	bar.value = m.fundedSen;
	bar.setAttribute('aria-label', `${needTitle(m)} funding progress`);
	summary.append(needIcon(m.id), element('strong', needTitle(m)),
		element('span', `${formatMyr(m.fundedSen)} of ${formatMyr(m.goalSen)}`), bar);
	const info = element('div', '');
	info.append(
		element('p', m.reason),
		element('p', `Not checked. Still missing: ${EVIDENCE[m.id]}.`, 'unverified')
	);

	const remainingSen = m.goalSen - m.fundedSen;
	const pledge = element('form', '', 'pledge-form');
	const amount = document.createElement('input');
	amount.type = 'number';
	amount.min = String(toLocal(MIN_PLEDGE_MYR));
	amount.max = String(toLocal(MAX_PLEDGE_MYR));
	amount.step = '0.01';
	amount.value = String(toLocal(Math.max(MIN_PLEDGE_MYR, Math.min(20, Math.ceil(remainingSen / 100)))));
	amount.setAttribute('aria-label', `Pledge amount in ${unit} for ${m.title}`);
	const btn = element('button', remainingSen > 0 ? 'Give (practice)' : 'All paid for', 'btn-secondary');
	btn.type = 'submit';
	btn.disabled = amount.disabled = remainingSen <= 0;
	pledge.noValidate = true; // the safeguards module reports errors itself
	pledge.addEventListener('submit', (e) => {
		e.preventDefault();
		handlePledge(m.id, toMyr(amount.value));
	});
	const quick = element('div', '', 'quick-amounts');
	for (const rm of [10, 20, 50]) {
		if (remainingSen <= 0) break;
		const chip = element('button', amountText(rm), 'chip');
		chip.type = 'button';
		chip.addEventListener('click', () => { amount.value = String(toLocal(rm)); updatePreview(); nameGift(rm * 100); });
		quick.append(chip);
	}
	const preview = element('div', '', 'gift-preview');
	preview.id = 'preview-' + m.id;
	preview.setAttribute('role', 'status');
	amount.setAttribute('aria-describedby', preview.id);
	function updatePreview() {
		if (!remainingSen) return;
		const value = parseAmount(toMyr(amount.value), MAX_PLEDGE_MYR);
		if (value === null || value < MIN_PLEDGE_MYR) {
			preview.textContent = `Enter ${amountText(MIN_PLEDGE_MYR)} to ${amountText(MAX_PLEDGE_MYR)} with up to two decimal places.`;
			return;
		}
		if ($('sponsor-match').checked && poolLeftSen() === null) {
			preview.textContent = 'Fix the sponsor fund or turn off matching first.';
			return;
		}
		// The simulator returns new objects. Only handlePledge commits a ledger change.
		const result = simulateGift(m.id, toMyr(amount.value));
		if (!result.ok) { preview.textContent = result.error; return; }
		const e = result.entry;
		const capped = e.donorSen < Math.round(value * 100) ? ' (limited to the remaining need)' : '';
		preview.textContent = `Practice gift: ${formatMyr(e.donorSen)}${capped} from you + ${formatMyr(e.matchSen)} sponsor match − ${formatMyr(e.gatewayFeeSen)} fee = ${formatMyr(e.netSen)} for care.`;
		// Monthly giving makes sense for food alone, for the months in this plan, with no sponsor match assumed.
		const months = m.id === 'food_shelter' ? foodMonths(plan.longStayProb) : 1;
		if (months > 1) {
			const monthly = Math.min(remainingSen, (e.donorSen - e.gatewayFeeSen) * months);
			preview.textContent += ` Given each month for ${months} months, your gifts alone would add ${formatMyr(monthly)} (a projection only).`;
		}
	}
	amount.addEventListener('input', () => { updatePreview(); nameGift(Number(toMyr(amount.value)) * 100); });
	pledge.addEventListener('refresh-preview', updatePreview);
	updatePreview();
	pledge.append(quick, amount, preview, btn);
	row.append(summary, info, pledge);
	return row;
}

function setLocked(locked) {
	for (const input of costInputs) input.disabled = locked; // goals must not move under pledged money
	for (const input of form.elements) input.disabled = locked;
	photoInput.disabled = locked || !photoMeta;
	analyzeBtn.disabled = locked || !adoptionModel;
	for (const b of presetButtons) b.disabled = locked || !adoptionModel;
	resetCampaignBtn.classList.toggle('hidden', !locked);
	$('unlock-btn').classList.toggle('hidden', !locked); // beside the samples, where the lock is felt
	$('form-locked-note')?.classList.toggle('hidden', !locked);
	$('photo-clear')?.classList.toggle('hidden', locked || !photo);
	$('cost-note').textContent = locked
		? 'Locked because someone has given. Press “Start again” at the end of the journey to change these.'
		: 'Edit these to match your clinic. They lock after the first pledge.';
}

for (const id of ['pay-method', 'sponsor-match', 'pool-size']) {
	$(id).addEventListener(id === 'pool-size' ? 'input' : 'change', () => {
		for (const form of document.querySelectorAll('.pledge-form')) form.dispatchEvent(new Event('refresh-preview'));
	});
}

function simulateGift(milestoneId, amountMyr) {
	return applySimulatedPledge(plan.milestones, ledger, {
		milestoneId, amountMyr, donorName: cleanShownText($('donor-name').value),
		sponsorMatch: $('sponsor-match').checked, recipientId: 'the demo rescuer',
		method: $('pay-method').value, matchLimitSen: poolLeftSen()
	});
}

function handlePledge(milestoneId, amountMyr) {
	if (!plan || scoring) return;
	if (poolLeftSen() === null && $('sponsor-match').checked) {
		showError($('pledge-error'), 'Fix the sponsor fund or turn off matching first.');
		return;
	}
	const guard = checkPledgeRateLimit(rateState, Date.now(), amountMyr);
	if (!guard.allowed) {
		showError($('pledge-error'), guard.reason);
		return;
	}
	const result = simulateGift(milestoneId, amountMyr);
	showError($('pledge-error'), result.ok ? '' : result.error);
	if (!result.ok) return;
	rateState = guard.nextState;
	ledger = result.ledger;
	const before = plan.milestones.find((m) => m.id === milestoneId).fundedSen;
	plan.milestones = result.milestones;
	setLocked(true);
	renderPlan();
	renderLedger();
	renderPool();
	celebrate(milestoneId, before);
}

/** The gift lands: kibble falls on the need and its bar springs up to the new amount. */
function celebrate(milestoneId, before) {
	const bar = $('milestones-list').querySelector(`[data-need="${milestoneId}"] progress`);
	if (!bar) return;
	const after = bar.value;
	shower(bar);
	spring((t) => { bar.value = before + (after - before) * t; });
}

function resetCampaign({ keepAudit = false } = {}) {
	ledger = [];
	if (!keepAudit) auditLog = [];
	receipts = {};
	reviewed = false;
	$('review-result').classList.add('hidden');
	$('trail-give').textContent = 'Your gift';
	$('other-pet').classList.add('hidden');
	setLocked(false);
	$('pledge-receipt').textContent = '';
	$('donor-name').value = '';
	showError($('form-error'), '');
	showError($('pledge-error'), '');
	runAnalysis();
	renderLedger();
	renderPool();
}

function renderLedger() {
	if (ledger.length) {
		const latest = ledger[0];
		nameGift(latest.donorSen);
		$('pledge-receipt').textContent = `Simulated · ${formatMyr(latest.donorSen)} from you + ${formatMyr(latest.matchSen)} matched − ${formatMyr(latest.gatewayFeeSen)} fee = ${formatMyr(latest.netSen)} for care`;
	}
	const rows = [
		...ledger.map((e) => {
			const reduced = e.donorSen < e.requestedSen ? ` (reduced from ${formatMyr(e.requestedSen)}: goal reached)` : '';
			return element('div',
				`Practice: ${e.donorName} gave ${formatMyr(e.donorSen)}${reduced} to ${e.milestoneTitle}` +
				` + ${formatMyr(e.matchSen)} match - ${formatMyr(e.gatewayFeeSen)} fee` +
				` = ${formatMyr(e.netSen)} to ${e.recipientId}`,
				'ledger-entry');
		}),
		...auditLog.map((a) => element('div', a.text, 'ledger-entry ledger-entry-rejected'))
	];
	$('ledger-list').replaceChildren(...(rows.length ? rows : [element('p', 'No practice gifts yet.', 'muted')]));
}

function clearPhoto() {
	photo = null;
	if (previewUrl) URL.revokeObjectURL(previewUrl);
	previewUrl = null;
	$('photo-preview').removeAttribute('src');
	$('photo-preview').classList.add('hidden');
	$('photo-preview-wrap').classList.add('hidden');
	$('photo-clear')?.classList.add('hidden');
	$('photo-count-note').textContent = '';
}

let settleConsent = null;

function askPhotoConsent() {
	if (photoConsent || checker.ready) return Promise.resolve(true);
	settleConsent?.(false); // a newer photo replaces the question still on screen
	const box = $('photo-consent');
	box.classList.remove('hidden');
	$('photo-consent-yes').focus();
	return new Promise((resolve) => {
		const onKey = (e) => { if (e.key === 'Escape') done(false); };
		const done = (ok) => {
			box.classList.add('hidden');
			$('photo-consent-yes').onclick = $('photo-consent-no').onclick = null;
			document.removeEventListener('keydown', onKey);
			photoConsent = ok;
			settleConsent = null;
			resolve(ok);
		};
		settleConsent = done;
		document.addEventListener('keydown', onKey);
		$('photo-consent-yes').onclick = () => done(true);
		$('photo-consent-no').onclick = () => done(false);
	});
}

function showProgress(loaded) {
	const bar = $('photo-progress');
	bar.value = Math.min(loaded, PHOTO_DOWNLOAD_BYTES);
	$('photo-progress-text').textContent = loaded >= PHOTO_DOWNLOAD_BYTES ? 'Checking the photo…'
		: `${'Downloading the photo check'}: ${(loaded / 1e6).toFixed(1)} / ${(PHOTO_DOWNLOAD_BYTES / 1e6).toFixed(1)} MB`;
}

async function handlePhoto() {
	const isSample = pendingSample;
	pendingSample = false;
	if (ledger.length) return;
	settleConsent?.(false); // the question on screen belongs to the previous file
	const request = ++photoRequest; // a slower earlier upload must not overwrite a later one
	if (scoring) checker.cancel();
	scoring = false;
	analyzeBtn.disabled = !adoptionModel;
	clearPhoto();
	clearPlan();
	const file = photoInput.files?.[0];
	if (!file) {
		showError($('form-error'), '');
		return;
	}
	const fail = (message) => {
		if (request !== photoRequest) return;
		scoring = false;
		analyzeBtn.disabled = !adoptionModel;
		$('photo-busy').classList.add('hidden');
		$('metric-paw').textContent = '—';
		photoInput.value = '';
		showError($('form-error'), message);
	};
	let error = validateImageFile(file).error;
	if (error) return fail(error);
	if (!photoMeta) return fail('The photo check is not available in this browser.');
	// Refuse very large pictures before decoding them: decoding needs 4 bytes per pixel.
	const size = imageSize(new Uint8Array(await file.arrayBuffer()));
	if (request !== photoRequest) return;
	if (!size) return fail('This photo’s size could not be read. Save it again as JPEG or PNG.');
	if (size.width * size.height > MAX_PHOTO_PIXELS) {
		return fail(`${'This photo is too large to check, or the file is damaged'} (${Math.round(size.width * size.height / 1e6)} MP). ${'Use a photo under 50 megapixels.'}`);
	}
	if (!(await askPhotoConsent())) {
		if (request === photoRequest) { photoInput.value = ''; runAnalysis(); }
		return;
	}
	if (request !== photoRequest) return;
	scoring = true;
	analyzeBtn.disabled = true;
	$('metric-paw').textContent = 'Scoring…';
	$('photo-busy').classList.remove('hidden');
	showProgress(0);
	let result;
	try {
		result = await checker.check(file, photoMeta, (loaded) => { if (request === photoRequest) showProgress(loaded); });
	} catch (err) {
		if (request !== photoRequest) return;
		console.error('Photo check failed:', err);
		const why = err.message;
		if (why === 'cancelled') return fail('');
		if (why === 'worker_failed') return fail('The photo check stopped unexpectedly. Choose your photo again or continue with the profile alone.');
		if (why === 'stalled') return fail('The photo check download stopped. Check the connection and choose the photo again.');
		if (/decode|image|source/i.test(why)) return fail('This file could not be read as an image. Please try another photo.');
		if (/do not match/.test(why)) return fail('The photo check was updated while this page was open. Reload the page.');
		return fail('The photo model could not run in this browser. Please try again.');
	}
	if (request !== photoRequest) return;
	checker.cancel(); // free the large network's memory; its files stay in the browser cache
	if (result.blank) return fail('This picture looks blank. Choose a photo of the pet.');
	scoring = false;
	analyzeBtn.disabled = !adoptionModel;
	$('photo-busy').classList.add('hidden');
	photo = { ...result, file, isSample };
	previewUrl = URL.createObjectURL(file);
	$('photo-preview').src = previewUrl;
	$('photo-preview').classList.remove('hidden');
	$('photo-preview-wrap').classList.remove('hidden');
	$('photo-clear')?.classList.toggle('hidden', Boolean(ledger.length));
	// The listing has at least this photo, so a count of 0 would be false.
	if (Number(form.elements.PhotoAmt.value) < 1) {
		form.elements.PhotoAmt.value = '1';
		$('photo-count-note').textContent = 'Photos in listing set to 1, because you added a photo.';
	}
	runAnalysis();
}

function poolLeftSen() {
	const size = parseAmount(toMyr($('pool-size').value), MAX_POOL_MYR);
	const matched = ledger.reduce((sum, e) => sum + e.matchSen, 0);
	if (size === null || Math.round(size * 100) < matched) return null;
	return Math.round(size * 100) - matched;
}

let poolTable;
let spotPetName = '';
function showSponsorSpotlight(r) {
	const stage = $('sponsor-stage'), box = $('sponsor-spotlight');
	if (!stage || !box) return;
	box.classList.toggle('hidden', !r);
	if (!r) return;
	spotPetName = r.name;
	const breedRow = breedList(Number(r.Type)).find((b) => Number(b.BreedID) === Number(r.Breed1));
	const isMax = matchesMax(r, shortName(r.name), breedRow?.BreedName);
	Object.assign(stage.dataset, {
		type: r.Type, c1: r.Color1, c2: r.Color2 || 0, c3: r.Color3 || 0,
		fur: r.FurLength || 1, age: r.Age, count: r.Quantity || 1,
		size: r.MaturitySize || 2, health: r.Health || 1, breed: breedRow?.BreedName || '',
		name: shortName(r.name), max: isMax ? '1' : '',
	});
	$('sponsor-spot-name').textContent = r.name;
	$('sponsor-spot-facts').textContent = [Number(r.Type) === 2 ? 'Cat' : 'Dog', ageInWords(r.Age), r.Description].filter(Boolean).join(' · ');
	$('sponsor-spot-funding').textContent = `Wait over 30 days: ${Math.round(r.longStayProb * 100)}% · Needs ${formatMyr(r.needSen)} · Gets ${formatMyr(r.netSen)}`;
	for (const tr of document.querySelectorAll('#pool-rows tr')) tr.classList.toggle('row-active', tr.dataset.pet === r.name);
}
function renderPool() {
	if (!adoptionModel) return;
	const available = poolLeftSen();
	const committed = ledger.reduce((sum, e) => sum + e.matchSen, 0);
	const invalid = available === null || costInputs.some((input) => parseAmount(input.value, toLocal(MAX_COST_MYR)) === null);
	showError($('pool-error'), invalid ? `Check care costs and enter a pool between ${formatMyr(committed)} and ${amountText(MAX_POOL_MYR)} with up to two decimal places.` : '');
	if (invalid) {
		$('pool-summary').textContent = '';
		$('litter-rule').classList.add('hidden');
		$('pool-rows').replaceChildren();
		$('pool-comparison').replaceChildren();
		drawRibbon($('pool-ribbon'), 0, []);
		return;
	}
	if (!demoRiskCache || demoRiskCache.model !== adoptionModel) {
		demoRiskCache = {
			model: adoptionModel,
			entries: DEMO_PETS.map((pet) => ({ pet, longStayProb: predictAdoptionRisk(adoptionModel, pet) }))
		};
	}
	const pets = demoRiskCache.entries.map(({ pet, longStayProb }) => {
		const needSen = computeCarePlan(pet, longStayProb, costs).goalSen;
		const review = reviewReasons(adoptionModel, pet, longStayProb, needSen).length;
		return { ...pet, name: `${pet.Name}${review ? ` · ${'needs review'}` : ''}`, longStayProb, needSen };
	});
	if (plan && currentDisplay) {
		const stillNeededSen = plan.milestones.reduce((s, m) => s + Math.max(0, m.goalSen - m.fundedSen), 0);
		pets.push({
			...currentProfile,
			name: `${currentDisplay.Name || 'Unnamed Pet'} (${'Your Pet'})${currentReview.length ? ` · ${'needs review'}` : ''}`,
			longStayProb: plan.longStayProb,
			needSen: stillNeededSen
		});
	}
	const filtered = filterSponsorPets(pets, {
		species: $('pool-species')?.value || 'all',
		need: $('pool-need')?.value || 'all'
	});
	const policy = $('pool-policy').value;
	$('pool-caution').classList.toggle('hidden', policy === 'risk' || policy === 'protected');
	const { rows, leftSen, fallback } = allocateSponsorPool(filtered, available, policy);
	$('litter-rule').classList.toggle('hidden', policy !== 'protected');
	$('litter-rule').textContent = fallback
		? 'Using longest wait first because the balanced mix would pay a litter less.'
		: 'Using the balanced mix. Each listed litter gets at least as much as with longest wait first.';
	const wasOpen = $('pool-comparison').querySelector('details')?.open;
	const cards = Object.entries({
		risk: 'Longest wait first', balanced: 'Balanced', efficiency: 'Per ringgit', protected: 'Protect litters'
	}).map(([key, label]) => {
		const comparison = allocateSponsorPool(filtered, available, key);
		const complete = comparison.rows.filter(r => r.needSen > 0 && r.netSen >= r.needSen).length;
		const unmet = comparison.rows.reduce((sum, r) => sum + r.needSen - r.netSen, 0);
		const card = element('button', '', 'policy-result');
		card.type = 'button';
		card.addEventListener('click', () => {
			$('pool-policy').value = key;
			$('pool-policy').dispatchEvent(new Event('change'));
			$('pool-comparison').querySelector('[aria-current]')?.focus();
		});
		card.append(element('strong', label), element('span', complete + ' fully funded'),
			element('span', 'Pays ' + (comparison.rows.filter((r) => r.netSen).map((r) => shortName(r.name) + (r.netSen < r.needSen ? ' (part)' : ' (full)')).join(', ') || 'nobody')),
			element('span', formatMyr(unmet) + ' still needed'), element('span', formatMyr(comparison.leftSen) + ' unused'));
		if (key === policy) card.setAttribute('aria-current', 'true');
		return card;
	});
	const more = element('details', '', 'more-splits');
	more.open = wasOpen || policy === 'efficiency' || policy === 'protected';
	more.append(element('summary', 'Other ways to split'), ...cards.slice(2));
	$('pool-comparison').replaceChildren(...cards.slice(0, 2), more);
	const gets = (key) => allocateSponsorPool(filtered, available, key).rows.map((r) => `${r.name} ${r.netSen}`).sort().join();
	$('pool-same').classList.toggle('hidden', gets('risk') !== gets('balanced'));
	const activeSpot = rows.find((r) => r.name === spotPetName) || (spotPetName.includes('(Your Pet)') && rows.find((r) => r.name.includes('(Your Pet)'))) || rows[0] || null;
	reorder($('pool-rows'), 'pet', () => $('pool-rows').replaceChildren(...rows.map((r, i) => {
		const tr = document.createElement('tr');
		tr.dataset.pet = r.name;
		if (activeSpot && r.name === activeSpot.name) tr.className = 'row-active';
		tr.addEventListener('click', () => showSponsorSpotlight(r));
		const cells = [
			i + 1, r.name, `${Math.round(r.longStayProb * 100)}%`, formatMyr(r.needSen),
			r.netSen >= r.needSen ? `${formatMyr(r.netSen)} (covered)` : formatMyr(r.netSen)
		].map((v) => element('td', String(v)));
		const tags = petCareTags(r);
		const backup = $('pool-young').checked ? backupFoodSen(r, r.longStayProb, costs) : 0;
		// Surface care tags via CSS attr() on narrow phones without duplicating text in cells[1].
		cells[1].dataset.tags = tags.join(' · ');
		if (backup) cells[1].append(element('small', `backup food to hold: ${formatMyr(backup)}`));
		cells.push(element('td', tags.join(' · '), 'care-tag-cell'));
		tr.append(...cells);
		return tr;
	})));
	showSponsorSpotlight(activeSpot);
	drawRibbon($('pool-ribbon'), available, [
		...rows.map((r) => ({
			label: shortName(r.name), value: r.netSen, kind: 'care', fill: r.needSen ? r.netSen / r.needSen : 1,
			note: `${formatMyr(r.netSen)} of ${formatMyr(r.needSen).slice(3)}`
		})),
		...(rows.length && leftSen > 0 ? [{ label: 'Not used', value: leftSen, kind: 'left', note: formatMyr(leftSen) }] : [])
	]);
	poolTable = [['Order', 'Pet', 'Chance of waiting over 30 days', `Still needed (${currency.code})`, `Gets (${currency.code})`, 'Care'],
		...rows.map((r, i) => [i + 1, r.name, `${Math.round(r.longStayProb * 100)}%`, toLocal(r.needSen / 100).toFixed(2), toLocal(r.netSen / 100).toFixed(2), petCareTags(r).join('; ')])];
	const covered = rows.filter((r) => r.needSen > 0 && r.netSen >= r.needSen).length;
	const totalNet = rows.reduce((s,r) => s + r.netSen, 0);
	const matchNote = committed > 0 ? ` (${formatMyr(committed)} committed to donor matches.)` : '';
	$('pool-summary').textContent = rows.length
		? `${covered} of ${rows.length} plans covered · ${formatMyr(totalNet)} for care · ${formatMyr(available - leftSen - totalNet)} in transfer fees · ${formatMyr(leftSen)} unused.${matchNote}`
		: `No pets match these choices.${matchNote}`;
}

$('slow-btn').addEventListener('click', loadSlowModel);
$('pool-young').addEventListener('change', renderPool);
$('pool-csv').addEventListener('click', () => {
	if (poolTable) download('sponsor-allocation.csv', new Blob([toCsv(poolTable)], { type: 'text/csv' }));
});
localise(document.body);
for (const [id, max] of [['pool-size', MAX_POOL_MYR], ['calc-avg-pledge', MAX_PLEDGE_MYR], ['pet-fee', MAX_COST_MYR]]) {
	$(id).max = String(toLocal(max));
	if (id !== 'pet-fee') $(id).value = String(toLocal(Number($(id).value)));
}
$('currency-code').value = currency.code;
$('currency-rate').value = String(currency.rate);
$('currency-apply').addEventListener('click', () => {
	if (setCurrency($('currency-code').value.trim().toUpperCase(), Number($('currency-rate').value))) location.reload();
	else showError($('currency-error'), 'Enter a three-letter currency code and how much one ringgit is worth in it.');
});
const costInputs = [...document.querySelectorAll('[data-cost]')];
for (const input of costInputs) {
	input.value = String(toLocal(costs[input.dataset.cost]));
	input.addEventListener('input', () => {
		if (!readCosts()) { clearPlan(); return; }
		runAnalysis();
		saveDraft();
		renderPool();
	});
}
$('pool-size').addEventListener('input', renderPool);
$('pool-policy').addEventListener('change', renderPool);
$('pool-species').addEventListener('change', renderPool);
$('pool-need').addEventListener('change', renderPool);

let ownPet = false; // set once the visitor edits, picks, restores or opens a pet
const home = initHome(costs);
const viewButtons = [...document.querySelectorAll('[data-view]')];
function switchView(target) {
	if (target === 'home') home.refresh();
	// An edited pet reaches these views without a reload or a second press of the button.
	if ((target === 'donor' || target === 'sponsor') && !ledger.length && !$('plan-stale').classList.contains('hidden')) {
		runAnalysis();
		// An edit that does not pass the checks is never shown as the earlier pet.
		if (!plan) {
			$('plan-stale').classList.remove('hidden');
			renderPool();
			if (target === 'donor') target = 'rescuer';
		}
	}
	for (const btn of viewButtons) {
		const active = btn.dataset.view === target;
		btn.setAttribute('aria-pressed', String(active));
		$(`view-${btn.dataset.view}`).classList.toggle('hidden', !active);
	}
	document.querySelector('.badge-sim').classList.toggle('hidden', target === 'home');
	markStop();
}
for (const btn of viewButtons) {
	btn.addEventListener('click', () => {
		if (btn.dataset.view === 'donor' && !ownPet && !ledger.length && !$('door-help').disabled) applyPreset(home.preset(), false);
		visit(btn.dataset.view);
	});
}
const shownView = () => [...viewButtons].find((b) => b.getAttribute('aria-pressed') === 'true')?.dataset.view;
// A tab the visitor opens gets a history entry, so Back returns to the one before. The address is unchanged.
function visit(view) {
	const was = shownView();
	switchView(view);
	const now = shownView();
	if (now === was) return;
	history.replaceState({ view: was }, '');
	history.pushState({ view: now }, '');
}
window.addEventListener('popstate', (e) => { if (e.state?.view) switchView(e.state.view); });
function goTo(view) {
	visit(view);
	document.querySelector(`[data-view=${view}]`).focus();
	window.scrollTo(0, 0);
}
for (const btn of document.querySelectorAll('[data-go]')) btn.addEventListener('click', () => goTo(btn.dataset.go));
document.querySelector('[data-blank]').addEventListener('click', () => { if (!ownPet) $('preset-blank').click(); });
for (const btn of document.querySelectorAll('[data-stop]')) {
	btn.addEventListener('click', () => {
		const stop = $(btn.dataset.stop);
		stop.scrollIntoView();
		stop.tabIndex = -1;
		stop.focus({ preventScroll: true });
	});
}
// The start page's gift lands on the food need with that amount filled in; nothing is given until it is confirmed.
$('door-help').addEventListener('click', () => {
	const wanted = home.preset();
	if (!ledger.length) applyPreset(wanted, false);
	goTo('donor');
	// A plan with gifts stays as it is; say why, where it is seen, and offer the pet that was asked for.
	const kept = ledger.length > 0 && Number(currentProfile.Type) !== PRESETS[wanted].values.Type;
	$('other-pet').classList.toggle('hidden', !kept);
	if (kept) return;
	const food = document.querySelector('.milestone-item[data-need="food_shelter"]');
	const input = food?.querySelector('input[type="number"]');
	if (!input || input.disabled) return;
	food.open = true;
	input.value = String(home.amount());
	input.dispatchEvent(new Event('input'));
	$('stop-give').scrollIntoView();
	input.focus({ preventScroll: true });
});
$('open-donor').addEventListener('click', () => {
	goTo('donor');
});

function updateCostCalculator() {
	const visitors = Number($('calc-visitors').value) || 0;
	const photoPct = Number($('calc-photo-pct').value) || 0;
	const convPct = Number($('calc-conv-pct').value) || 0;
	const avgPledge = parseAmount(toMyr($('calc-avg-pledge').value), MAX_PLEDGE_MYR);

	$('calc-visitors-val').textContent = visitors.toLocaleString('en-MY');
	$('calc-photo-pct-val').textContent = `${photoPct}%`;
	$('calc-conv-pct-val').textContent = `${convPct.toFixed(1)}%`;

	// Decimal MB/GB. Round the two measured payloads up to 0.1 MB.
	const bandwidthGb = visitors * (1.2 + photoPct / 100 * 113) / 1000;
	$('calc-bandwidth').textContent = `${bandwidthGb.toFixed(1)} GB a month`;
	$('calc-tier-status').textContent = bandwidthGb > 1000
		? 'Heavy for a free plan: confirm the host’s fair-use terms before relying on a zero bill'
		: `${amountText(0)} on Cloudflare Pages Free`;
	drawVisitors($('visitor-dots'), photoPct, convPct);

	if (avgPledge === null || avgPledge < 1) {
		$('calc-net-raised').textContent = '—';
		$('calc-pledge-count').textContent = `Enter ${amountText(1)} to ${amountText(MAX_PLEDGE_MYR)}, up to two decimals.`;
		for (const id of ['opt-a-net', 'opt-b-infra', 'opt-b-net', 'opt-b-breakeven']) $(id).textContent = '—';
		$('opt-a-note').textContent = '';
		drawFlows(null, 0);
		return;
	}
	const cmp = compareDeploymentOptions({
		visitors,
		photoPct,
		convPct,
		avgPledgeMyr: avgPledge,
		method: $('calc-method').value
	});
	drawFlows(cmp, cmp.pledges * Math.round(avgPledge * 100));
	$('calc-net-raised').textContent = formatMyr(cmp.grossAfterGatewaySen);
	const giftWord = (n) => `${n.toLocaleString('en-MY')} ${n === 1 ? 'gift' : 'gifts'}`;
	$('calc-pledge-count').textContent = `about ${giftWord(cmp.pledges)} a month`;
	$('opt-a-infra').textContent = formatMyr(cmp.optionA.monthlyInfraSen);
	$('opt-a-net').textContent = formatMyr(cmp.optionA.netForCareSen);
	$('opt-a-breakeven').textContent = '0, it’s on a free plan';
	$('opt-a-note').textContent = cmp.optionA.activationPledgesOnce !== null
		? `The QR payment activation fee is ${amountText(50)}, about ${giftWord(cmp.optionA.activationPledgesOnce)}. This saves ${formatMyr(cmp.monthlySavingsSen)} a month over a server. Taking real payments would add a small server, about ${giftWord(cmp.optionA.paidWebhookBreakEvenPledges)} a month.`
		: 'The gift is too small to cover the payment fee.';
	$('opt-b-infra').textContent = formatMyr(cmp.optionB.monthlyInfraSen);
	$('opt-b-net').textContent = formatMyr(cmp.optionB.netForCareSen);
	$('opt-b-breakeven').textContent = cmp.optionB.breakEvenMonthlyPledges !== null
		? `${cmp.optionB.breakEvenMonthlyPledges} a month`
		: 'Never, at this gift size';
}
function drawFlows(cmp, giftsSen) {
	const fee = cmp ? giftsSen - cmp.grossAfterGatewaySen : 0;
	const rent = cmp ? cmp.optionB.monthlyInfraSen : 0;
	const paid = cmp ? Math.min(rent, cmp.grossAfterGatewaySen) : 0;
	const part = (label, value, kind) => ({ label, value, kind, note: formatMyr(value) });
	const feePart = part('Payment fees', fee, 'fee');
	drawRibbon($('flow-browser'), giftsSen, cmp ? [feePart, part('Server', 0, 'server'), part('Care', cmp.grossAfterGatewaySen, 'care')] : []);
	drawRibbon($('flow-server'), giftsSen, cmp ? [feePart, part('Server', paid, 'server'), part('Care', cmp.grossAfterGatewaySen - paid, 'care')] : []);
	$('flow-note').textContent = !cmp ? ''
		: giftsSen === 0 ? 'No gifts, so there is nothing to draw.'
			: rent > paid ? `The server costs ${formatMyr(rent - paid)} more than the gifts bring in.` : '';
}
watchRibbons([$('pool-ribbon'), $('flow-browser'), $('flow-server')]);

for (const id of ['calc-visitors', 'calc-photo-pct', 'calc-conv-pct', 'calc-avg-pledge', 'calc-method']) {
	$(id).addEventListener('input', updateCostCalculator);
}
updateCostCalculator();

const PRESETS = {
	'preset-senior-dog': {
		breed: 'Mixed Breed',
		values: {
			Name: 'Max', Type: 1, Breed2: 0, Gender: 1, Color1: 2, Color2: 0, Color3: 0, Age: 84, AgeUnit: 'months', Quantity: 1,
			MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 3, Fee: 0,
			PhotoAmt: 2, VideoAmt: 0,
			Description: 'Senior rescued dog with a chronic leg injury. Needs veterinary care and long-term food support.'
		}
	},
	'preset-kitten-litter': {
		breed: 'Domestic Short Hair',
		values: {
			Name: 'Mochi & Siblings', Type: 2, Breed2: 0, Gender: 3, Color1: 1, Color2: 7, Color3: 0, Age: 2, AgeUnit: 'months', Quantity: 3,
			MaturitySize: 1, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1, Fee: 0,
			PhotoAmt: 3, VideoAmt: 0,
			Description: 'Three rescued kittens needing deworming, first vaccinations, and kitten formula.'
		}
	}
};

let pendingSample = false;

// A sample's name, story and sample photo describe one species. Clear them when species changes.
function dropMismatchedSample() {
	const { Name, Description, Type } = form.elements;
	const page = { Name: Name.defaultValue, Description: Description.defaultValue, Type: 1 };
	const samples = [page, ...Object.values(PRESETS).map((p) => p.values)];
	if (samples.some((s) => s.Name === Name.value && String(s.Type) !== Type.value)) {
		Name.value = '';
	}
	if (samples.some((s) => s.Description === Description.value && String(s.Type) !== Type.value)) {
		Description.value = '';
	}
	if (photo?.isSample) {
		clearPhoto();
		photoInput.value = '';
		if (plan) renderPlan();
	}
}

function stopPhotoWork() {
	settleConsent?.(false);
	photoRequest++;
	if (scoring) checker.cancel();
	scoring = false;
	$('photo-busy').classList.add('hidden');
	analyzeBtn.disabled = !adoptionModel;
	photoInput.value = '';
	clearPhoto();
}

function applyPreset(id, keepDraft = true) {
	const { breed, values } = PRESETS[id];
	form.elements.Type.value = values.Type;
	fillBreeds();
	for (const [key, value] of Object.entries(values)) form.elements[key].value = String(value);
	selectByText(form.elements.Breed1, breed);
	selectByText(form.elements.State, 'Selangor');
	leaveLink();
	stopPhotoWork(); // a sample pet must not inherit the previous pet's photo
	updateAgeWords();
	runAnalysis();
	if (keepDraft) saveDraft(); // meeting Max must not replace a rescuer's own saved form
}

// Costs that came with a link must not become this person's own.
function leaveLink() {
	keepSaved = false;
	if (!fromLink) return;
	fromLink = false;
	let saved;
	try { saved = JSON.parse(localStorage.getItem(DRAFT_KEY))?.costs; } catch { saved = null; }
	for (const input of costInputs) {
		const val = saved?.[input.dataset.cost];
		input.value = String(toLocal(typeof val === 'number' && parseAmount(val, MAX_COST_MYR) !== null ? val : CARE_COSTS_MYR[input.dataset.cost]));
	}
	readCosts();
}

// A draft of the form is kept on this device only, so a reload does not lose it. The photo is never stored.
function saveDraft() {
	if (ledger.length || fromLink || keepSaved) return;
	try {
		const fields = {};
		for (const input of form.elements) if (input.name && input.type !== 'file') fields[input.name] = input.name === 'Fee' ? toMyr(input.value) : input.value;
		localStorage.setItem(DRAFT_KEY, JSON.stringify({ v: LINK_VERSION, fields, costs }));
		$('draft-note').classList.remove('hidden');
	} catch { /* storage may be full or switched off */ }
}

function restoreDraft() {
	let draft;
	try { draft = JSON.parse(localStorage.getItem(DRAFT_KEY)); } catch { draft = null; }
	if (!draft || draft.v !== LINK_VERSION || !draft.fields || typeof draft.fields !== 'object') return false;
	form.elements.Type.value = String(draft.fields.Type ?? 1);
	fillBreeds();
	for (const input of form.elements) {
		const val = draft.fields[input.name];
		if (!input.name || input.type === 'file' || typeof val !== 'string') continue;
		input.value = input.name === 'Fee' ? toLocal(Number(val)) : val;
	}
	for (const input of costInputs) {
		const val = draft.costs?.[input.dataset.cost];
		if (typeof val === 'number' && parseAmount(val, MAX_COST_MYR) !== null) input.value = String(toLocal(val));
	}
	dropMismatchedSample();
	readCosts();
	$('draft-note').classList.remove('hidden');
	return true;
}

$('clear-draft').addEventListener('click', () => {
	try { localStorage.removeItem(DRAFT_KEY); } catch { /* nothing stored */ }
	$('draft-note').classList.add('hidden');
	if (ledger.length) return;
	for (const input of costInputs) input.value = String(toLocal(CARE_COSTS_MYR[input.dataset.cost]));
	readCosts();
	ownPet = false;
	applyPreset('preset-senior-dog', false);
	$('draft-note').classList.add('hidden');
	try { localStorage.removeItem(DRAFT_KEY); } catch { /* nothing stored */ }
});

form.addEventListener('submit', (e) => {
	e.preventDefault();
	runAnalysis();
});
function syncLiveRescuer3d() {
	const stage = $('rescuer-stage');
	if (!stage || !labels) return;
	const p = readFormProfile();
	const isCat = Number(p.Type) === 2;
	const breedText = form.elements.Breed1?.selectedOptions?.[0]?.text || '';
	const breed2Text = form.elements.Breed2?.selectedOptions?.[0]?.text || '';
	const isMax = matchesMax(p, p.Name, breedText);
	Object.assign(stage.dataset, {
		type: p.Type, c1: p.Color1, c2: p.Color2, c3: p.Color3,
		fur: p.FurLength, age: p.Age, count: p.Quantity || 1,
		size: p.MaturitySize || 2, health: p.Health || 1, breed: breedText, breed2: breed2Text,
		name: p.Name || 'This pet', max: isMax ? '1' : '',
	});
	const traitsEl = $('rescuer-traits');
	if (traitsEl) {
		const sizeName = ['', 'Small', 'Medium', 'Large', 'Extra Large'][p.MaturitySize] || '';
		const furName = ['', 'Short fur', 'Medium fur', 'Long fur'][p.FurLength] || '';
		const healthName = ['', 'Healthy', 'Minor injury', 'Serious injury'][p.Health] || '';
		const breedLabel = breed2Text && !/None|Other/i.test(breed2Text) && breed2Text !== breedText ? `${breedText} × ${breed2Text}` : breedText;
		traitsEl.textContent = [isCat ? 'Cat' : 'Dog', breedLabel, sizeName, furName, healthName].filter(Boolean).join(' · ');
	}
}
function handleProfileInput(e) {
	ownPet = true;
	if (e.target === form.elements.Age || e.target === form.elements.AgeUnit) updateAgeWords();
	if (e.target !== photoInput && !ledger.length) {
		clearPlan();
		syncLiveRescuer3d();
		$('rescuer-stage')?.classList.add('stale');
		$('plan-stale').classList.remove('hidden');
		clearTimeout(draftTimer);
		draftTimer = setTimeout(saveDraft, 500);
	}
}
form.addEventListener('input', handleProfileInput);
form.addEventListener('change', (e) => {
	ownPet = true;
	// Some controls commit a selection with only change. Invalidate the
	// previous plan just as input does before another view can reuse it.
	if (plan && !ledger.length && e.target.matches('select')) {
		handleProfileInput(e);
		return;
	}
	if (e.target !== photoInput && !ledger.length) syncLiveRescuer3d();
});
form.elements.AgeUnit.addEventListener('change', updateAgeWords);
form.elements.Type.addEventListener('change', () => { if (labels) fillBreeds(); dropMismatchedSample(); syncLiveRescuer3d(); });
photoInput.addEventListener('change', handlePhoto);
$('photo-clear')?.addEventListener('click', () => {
	if (ledger.length) return;
	clearPhoto();
	photoInput.value = '';
	if (plan && !localV9 && !v9Request) renderPlan();
	else runAnalysis();
});
for (const button of document.querySelectorAll('[data-sample]')) {
	button.addEventListener('click', async () => {
		if (photoInput.disabled) return;
		const files = new DataTransfer();
		files.items.add(await samplePhoto(button.dataset.sample));
		photoInput.files = files.files;
		pendingSample = true;
		photoInput.dispatchEvent(new Event('change', { bubbles: true }));
	});
}
$('review-approve').addEventListener('click', () => { reviewed = true; renderProof(); });
// On a phone, keeps giving one tap away between the first button and the needs.
const floatGive = $('give-float');
floatGive.addEventListener('click', () => $('quick-gift').click());
addEventListener('scroll', () => {
	floatGive.classList.toggle('hidden', !(plan && !ledger.length && $('quick-gift').offsetParent
		&& $('quick-gift').getBoundingClientRect().bottom < 0 && $('milestones-list').getBoundingClientRect().top > innerHeight * 0.85));
}, { passive: true });
function markStop() {
	const at = [...document.querySelectorAll('.stop')].findLastIndex((s) => s.getBoundingClientRect().top < innerHeight / 2);
	document.querySelectorAll('.trail button').forEach((b, i) => b.toggleAttribute('aria-current', i === Math.max(0, at)));
}
addEventListener('scroll', markStop, { passive: true });
markStop();
$('review-reject').addEventListener('click', () => {
	const totalDonor = ledger.reduce((s, e) => s + e.donorSen, 0);
	const totalMatch = ledger.reduce((s, e) => s + e.matchSen, 0);
	const count = ledger.length;
	const petName = currentDisplay?.Name || 'this pet';
	if (count > 0) {
		auditLog.unshift({
			text: `Rejected & returned: ${count} practice gift${count === 1 ? '' : 's'} for ${petName} (${formatMyr(totalDonor)} donor + ${formatMyr(totalMatch)} match) returned by simulated reviewer.`
		});
	}
	resetCampaign({ keepAudit: true });
	showError($('review-result'), 'The reviewer rejected the claim, so your practice gift was returned.');
});
const dropzone = $('photo-dropzone');
if (dropzone) {
	dropzone.addEventListener('dragover', (e) => {
		e.preventDefault();
		dropzone.classList.add('dropzone-active');
	});
	dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dropzone-active'));
	dropzone.addEventListener('drop', (e) => {
		e.preventDefault();
		dropzone.classList.remove('dropzone-active');
		if (photoInput.disabled || !e.dataTransfer?.files?.length) return;
		photoInput.files = e.dataTransfer.files;
		handlePhoto();
	});
}
$('photo-cancel').addEventListener('click', () => {
	stopPhotoWork();
	$('metric-paw').textContent = '—';
	runAnalysis();
});
analyzeBtn.addEventListener('click', runAnalysis);
resetCampaignBtn.addEventListener('click', resetCampaign);
$('unlock-btn').addEventListener('click', resetCampaign);
$('other-pet-btn').addEventListener('click', () => {
	resetCampaign();
	applyPreset(home.preset(), false);
	goTo('donor');
});
async function retryLoad() {
	const button = $('home-retry');
	const fromHome = document.activeElement === button;
	button.disabled = true;
	const ok = await loadModels();
	button.disabled = false;
	if (ok && !plan) start();
	if (ok && fromHome && !$('view-home').classList.contains('hidden')) $('door-help').focus();
}
$('retry-load').addEventListener('click', retryLoad);
$('home-retry').addEventListener('click', retryLoad);
copySummaryBtn.addEventListener('click', async () => {
	if (!plan || !currentDisplay) return;
	const lines = [
		`Practice campaign (no real money) for ${currentDisplay.Name || 'Unnamed Pet'}`,
		`Chance of waiting over 30 days: ${roundedRisk(plan.longStayProb)} (${plan.urgencyTier})`,
		`Care goal: ${formatMyr(plan.goalSen)}`,
		...(currentReview.length ? [`Needs review: ${currentReview.join(' ')}`] : []),
		'Milestones:',
		...plan.milestones.map((m) => `- ${m.title}: ${formatMyr(m.fundedSen)} / ${formatMyr(m.goalSen)}`)
	];
	try {
		await navigator.clipboard.writeText(lines.join('\n'));
		$('copy-status').textContent = 'Summary copied.';
	} catch {
		$('copy-status').textContent = 'Clipboard unavailable in this browser.';
	}
});
/** A link carries the name and story as typed, so it is not made while they hold contact details. */
const hasContacts = () => [currentProfile.Name, currentProfile.Description].some((t) => cleanShownText(t) !== t);
const CONTACT_WARNING = 'Take the phone number, account number, e-mail, handle or web address out of the name and story first. The link would carry it.';
async function previewLink() {
	if (!currentProfile) {
		$('link-preview').textContent = '';
		$('link-length').textContent = '';
		return;
	}
	const ready = await readyLink();
	if (!currentProfile) return;
	const data = ready?.data ?? { v: LINK_VERSION, ...currentProfile, costs };
	const url = ready?.url ?? (() => {
		const u = new URL(location.href);
		u.hash = 'pet=' + encodePetHash(data);
		return u;
	})();
	$('link-preview').textContent = JSON.stringify(data, null, 2);
	$('link-length').textContent = hasContacts() ? CONTACT_WARNING
		: url.href.length + ' characters (signed link). Check the story for private details before sharing.';
}
$('link-details').addEventListener('toggle', () => {
	if ($('link-details').open) previewLink();
});
const campaignKey = () => JSON.stringify({ ...currentProfile, costs, localV9 });
const CHANGED = 'This link was changed after it was signed. Do not trust its details or pass it on.';
function showCode(code) {
	$('campaign-code').textContent = code ? `Campaign code ${code}. A rescuer can publish it in their listing so donors can compare.` : '';
}
/**
 * Makes the link for this campaign before it is asked for, so copying can follow the click at once.
 * A campaign opened from a link and left as it was keeps that link's signature: forwarding must not
 * put the forwarder's code in the rescuer's place.
 */
async function prepareLink() {
	if (localV9) return null;
	const key = campaignKey();
	if (link?.key === key) { showCode(link.code); return link; }
	const same = opened?.key === key;
	if (same && (opened.status === 'changed' || opened.status === 'checking')) { showCode(null); return null; }
	const fresh = { v: LINK_VERSION, ...currentProfile, costs };
	// A browser that cannot sign still shares the plan, unsigned.
	const data = same ? opened.data : await signed(fresh).catch(() => fresh);
	const { code } = await checkCampaign(data);
	if (!plan || campaignKey() !== key) return null; // edited while signing
	const url = new URL(location.href);
	url.hash = 'pet=' + encodePetHash(data);
	showCode(code);
	return (link = { key, url, code, data });
}
const readyLink = () => (link?.key === campaignKey() ? link : prepareLink());
function noteLink() {
	const { status, code } = opened;
	$('unverified-note').textContent = status === 'changed' ? `${CHANGED} Never send money outside a verified payment page.`
		: 'This campaign came from a shared link. PetFinder.my has not verified the rescuer, the pet or the costs. '
			+ (code ? `Check that its code, ${code}, is in the rescuer’s own listing. `
				: status === 'unchecked' ? 'This browser cannot check its signature. ' : 'It has no campaign code, so edits to it cannot be spotted. ')
			+ 'Never send money outside a verified payment page.';
}
copyLinkBtn.addEventListener('click', async () => {
	if (!plan || !currentDisplay) return;
	if (hasContacts()) {
		$('copy-link-status').textContent = CONTACT_WARNING;
		return;
	}
	const ready = await readyLink();
	if (!ready) { $('copy-link-status').textContent = CHANGED; return; }
	const { url } = ready;
	try {
		await navigator.clipboard.writeText(url.href);
		$('copy-link-status').textContent = 'Copied campaign link.';
	} catch {
		history.replaceState(history.state, '', url.href);
		$('copy-link-status').textContent = 'Link ready in address bar.';
	}
});
$('copy-passport').addEventListener('click', async () => {
	if (!plan || !currentDisplay) return;
	if (hasContacts()) {
		$('passport-copy-status').textContent = CONTACT_WARNING;
		return;
	}
	const ready = await readyLink();
	if (!ready) { $('passport-copy-status').textContent = CHANGED; return; }
	const { url } = ready;
	const needs = plan.milestones.map((m) => `${m.title}: ${formatMyr(m.goalSen)}`).join('; ');
	const message = `${currentDisplay.Name}'s care plan (a demo, not verified). Estimated goal: ${formatMyr(plan.goalSen)}. Needs: ${needs}. No real payments: ${url.href}`;
	try {
		await navigator.clipboard.writeText(message);
		$('passport-copy-status').textContent = 'Care story copied.';
	} catch {
		$('passport-copy-status').textContent = 'Clipboard unavailable. Use Copy campaign link above.';
	}
});
const NEED_LINES = () => plan.milestones.map((m) => `${needTitle(m)}: ${formatMyr(m.goalSen)}`);
function share(id, action) {
	$(id).addEventListener('click', async () => {
		if (!plan || !currentDisplay) return;
		if (hasContacts()) { $('passport-copy-status').textContent = CONTACT_WARNING; return; }
		try { $('passport-copy-status').textContent = await action(); }
		catch { $('passport-copy-status').textContent = 'That did not work in this browser.'; }
	});
}
share('copy-chat', async () => {
	const ready = await readyLink();
	if (!ready) return CHANGED;
	const { url, code } = ready;
	await navigator.clipboard.writeText([
		`*${currentDisplay.Name || 'A rescued pet'} needs care*`, ...NEED_LINES(), `*Goal ${formatMyr(plan.goalSen)}*`,
		`Demo only: not verified, no real payments.${code ? ` Code ${code}` : ''}`, url.href,
	].join('\n'));
	return 'Message copied. Paste it into a chat.';
});
share('save-card', async () => {
	const ready = await readyLink();
	if (!ready) return CHANGED;
	const { code } = ready;
	// Use the pet's uploaded photo, sample portrait, or live 3D portrait for custom pets.
	const img = $('donor-pet-photo');
	const stage = document.querySelector('.meet-photo.has3d .stage3d');
	if (stage && stage.width <= 16) document.dispatchEvent(new Event('petshot'));
	const picture = !/fictional-/.test(img.src) ? img : (stage?.width > 16 && Number(stage.dataset.drawn || 0) > 0 ? stage : img);
	const card = await careCard({
		name: currentDisplay.Name || 'A rescued pet', wait: $('donor-wait-line').textContent, lines: NEED_LINES(),
		goal: formatMyr(plan.goalSen), code, picture,
	});
	download('pet-care-card.png', card);
	return 'Pet card saved.';
});
share('copy-widget', async () => {
	const ready = await readyLink();
	if (!ready) return CHANGED;
	const { url } = ready;
	const at = new URL('./widget.html', location.href);
	at.hash = 'pet=' + url.hash.slice(5);
	await navigator.clipboard.writeText(`<iframe src="${at.href}" width="320" height="210" title="Pet care card"></iframe>`);
	return 'Add-on code copied. Paste it into a listing page.';
});
for (const id of ['preset-senior-dog', 'preset-kitten-litter']) {
	$(id).addEventListener('click', () => { ownPet = true; applyPreset(id); });
}
$('preset-blank').addEventListener('click', () => {
	if (ledger.length) return;
	ownPet = true;
	leaveLink();
	stopPhotoWork();
	form.elements.Name.value = '';
	form.elements.Type.value = '1';
	fillBreeds();
	form.elements.Age.value = '12';
	form.elements.AgeUnit.value = 'months';
	form.elements.Quantity.value = '1';
	form.elements.Gender.value = '1';
	form.elements.Vaccinated.value = '2';
	form.elements.Dewormed.value = '2';
	form.elements.Sterilized.value = '2';
	form.elements.Health.value = '1';
	form.elements.Fee.value = '0';
	form.elements.PhotoAmt.value = '1';
	form.elements.VideoAmt.value = '0';
	form.elements.Description.value = '';
	selectByText(form.elements.State, 'Selangor');
	updateAgeWords();
	clearPlan();
	syncLiveRescuer3d();
	$('plan-stale').classList.remove('hidden');
	form.elements.Name.focus();
});

function applyPetFromHash() {
	if (!location.hash.startsWith('#pet=')) return false;
	try {
		const decoded = decodePetHash(window.location.hash);
		const raw = migrateLink(decoded);
		if (!raw || ![1, 2].includes(raw.Type) || typeof raw.Name !== 'string' || raw.Name.length > 80 ||
				typeof raw.Description !== 'string' || !validateProfileInput(raw).ok) throw new Error('Profile');
		stopPhotoWork();
		form.elements.Type.value = String(raw.Type);
		fillBreeds();
		for (const input of form.elements) {
			if (!input.name || input.type === 'file') continue;
			if (input.name === 'AgeUnit') { input.value = 'months'; continue; }
			const val = raw[input.name];
			if (!['number', 'string'].includes(typeof val)) throw new Error('Field');
			input.value = String(input.name === 'Fee' ? toLocal(Number(val)) : val);
			if (input.tagName === 'SELECT' && !input.value) throw new Error('Option');
		}
		if (raw.costs !== undefined) {
			for (const input of costInputs) {
				const val = raw.costs[input.dataset.cost];
				if (typeof val !== 'number' || parseAmount(val, MAX_COST_MYR) === null) throw new Error('Cost');
				input.value = String(toLocal(val));
			}
		}
		fromLink = true;
		opened = null;
		link = null;
		showCode(null);
		ownPet = true;
		updateAgeWords();
		runAnalysis();
		if (!plan) throw new Error('No campaign');
		const key = campaignKey();
		// Until the signature is checked nothing may be passed on.
		opened = { key, data: decoded, status: 'checking', code: null };
		link = null;
		checkCampaign(decoded).then((check) => {
			if (opened?.key !== key) return; // another link was opened meanwhile
			opened = { key, data: decoded, ...check };
			noteLink();
			prepareLink();
		});
		switchView('donor');
		return true;
	} catch {
		fromLink = false;
		try { keepSaved = !!localStorage.getItem(DRAFT_KEY); } catch { keepSaved = false; }
		form.reset();
		fillBreeds();
		for (const input of costInputs) input.value = String(toLocal(CARE_COSTS_MYR[input.dataset.cost]));
		readCosts();
		clearPlan();
		showError($('form-error'), 'Invalid or incomplete campaign link. Check the profile before creating a new plan.');
		switchView('rescuer');
		$('form-error').focus();
		return true;
	}
}

// Opening another campaign link in the same tab changes only the address, so listen for it.
window.addEventListener('hashchange', () => {
	// An entry with a view is one of ours, reached by Back: its pet is already open.
	if (!location.hash.startsWith('#pet=') || history.state?.view || !adoptionModel) return;
	if (ledger.length) {
		showError($('pledge-error'), 'You’ve already given in this practice run. Press “Start again” before opening another link.');
		switchView('donor');
		return;
	}
	applyPetFromHash();
});

const themeButton = $('theme-toggle');
function showTheme() {
	const dark = document.documentElement.dataset.theme === 'dark';
	themeButton.setAttribute('aria-pressed', String(dark));
	themeButton.querySelector('span').textContent = dark ? 'Light' : 'Dark';
	themeButton.querySelector('use').setAttribute('href', dark ? '#i-sun' : '#i-moon');
}
themeButton.addEventListener('click', () => {
	const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
	document.documentElement.dataset.theme = next;
	try { localStorage.setItem('fur-raiser-theme', next); } catch { /* not stored */ }
	showTheme();
});
showTheme();

const evidenceDialog = $('evidence-dialog');
$('evidence-btn')?.addEventListener('click', () => evidenceDialog?.showModal());
$('evidence-close')?.addEventListener('click', () => evidenceDialog?.close());
evidenceDialog?.addEventListener('click', (e) => { if (e.target === evidenceDialog) evidenceDialog.close(); });

function start() {
	selectByText(form.elements.State, 'Selangor');
	if (!applyPetFromHash()) {
		ownPet = restoreDraft();
		if (ownPet) runAnalysis();
		else applyPreset('preset-senior-dog', false);
	}
	updateAgeWords();
}

loadModels().then((ok) => { if (ok) start(); });
