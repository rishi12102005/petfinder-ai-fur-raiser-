/**
 * Checks that make the estimate harder to misuse or misread.
 * All of them are pure functions, so tests/test_app_logic.mjs covers them in Node.
 */
import { amountText } from './currency.js';
import { predictAdoptionRisk } from './inference.js';

/** Goals above this need a vet quote or a person's review before money is paid out. */
export const REVIEW_GOAL_MYR = 2500;
/** Photo and video counts may not move the estimate by more than this on their own. */
export const MAX_COUNT_EFFECT = 0.10;
/** The usual listing in the training data had 3 photos and no video. */
export const TYPICAL_COUNTS = Object.freeze({ PhotoAmt: 3, VideoAmt: 0 });
/** Share of a description's character groups the text model knows. Nonsense scored below 0.10, Malay above 0.17. */
export const MIN_TEXT_COVERAGE = 0.12;

/**
 * Groups whose estimates were off on development rescuers, from the group table in the notebook.
 * "actual" and "predicted" are long-stay rates in percent. tools/verify_run.py checks these against the notebook.
 */
export const WEAK_GROUPS = Object.freeze([
	Object.freeze({ key: 'no_photo', label: 'Listings without a photo', actual: 71.1, predicted: 66.3, auc: 0.648,
		test: (p) => Number(p.PhotoAmt) === 0 }),
	Object.freeze({ key: 'chinese', label: 'Descriptions with Chinese characters', actual: 66.7, predicted: 59.8, auc: 0.832,
		test: (p) => /[\u4e00-\u9fff]/.test(p.Description ?? '') }),
	Object.freeze({ key: 'malay', label: 'Descriptions with Malay words', actual: 43.1, predicted: 43.9, auc: 0.662,
		test: (p) => /\b(?:kucing|anjing|saya|untuk|yang|dan)\b/i.test(p.Description ?? '') })
]);

/** "about 85%": the estimate is not exact enough for decimals (the calibration is close, not exact). */
export const roundedRisk = (prob) => `about ${Math.round(prob * 100)}%`;

function charGroups(text) {
	const words = String(text).toLowerCase().replace(/\s\s+/g, ' ').trim().split(/\s+/).filter(Boolean);
	const out = [];
	for (const word of words) {
		const chars = [' ', ...Array.from(word), ' '];
		for (let n = 3; n <= 5; n++) {
			if (chars.length <= n) { out.push(chars.join('')); break; }
			for (let i = 0; i + n <= chars.length; i++) out.push(chars.slice(i, i + n).join(''));
		}
	}
	return out;
}

export function textCoverage(text, charVocab) {
	const groups = charGroups(text);
	if (!groups.length || !charVocab) return null;
	return groups.filter((g) => Object.prototype.hasOwnProperty.call(charVocab, g)).length / groups.length;
}

/** A warning for an empty or unrecognised description, or null. Never blocks: the text may be in another language. */
export function describeText(text, model) {
	const coverage = textCoverage(text, model?.text_head?.char?.vocab);
	if (coverage === null) return 'The description is empty. The estimate is less reliable without one.';
	if (coverage < MIN_TEXT_COVERAGE) {
		return 'The model recognises little of this description, so the text barely affects the estimate. Check that it says what you meant.';
	}
	return null;
}

/**
 * Reasons a person should review the plan before any money moves.
 * The profile is self-reported, so a large swing from unverifiable counts is a warning sign.
 */
export function reviewReasons(model, profile, prob, goalSen) {
	const reasons = [];
	const typical = predictAdoptionRisk(model, { ...profile, ...TYPICAL_COUNTS });
	const effect = prob - typical;
	if (effect > MAX_COUNT_EFFECT) {
		reasons.push(`The photo and video counts raise the estimate by ${Math.round(effect * 100)} points. Check the listing has them.`);
	}
	if (Number(profile.Health) === 3) {
		reasons.push('A serious injury or illness is claimed. Ask for a vet report before paying out.');
	}
	const qty = Math.max(1, Number(profile.Quantity) || 1);
	if (goalSen > REVIEW_GOAL_MYR * 100) {
		reasons.push(`The goal is above ${amountText(REVIEW_GOAL_MYR)} (${amountText(Math.round(goalSen / 100 / qty))} per pet). Ask for a vet quote.`);
	}
	return reasons;
}

export function groupNotes(profile) {
	return WEAK_GROUPS.filter((g) => g.test(profile)).map((g) => g.actual > g.predicted + 2
		? `${g.label} waited longer than estimated (${g.actual.toFixed(0)}% against ${g.predicted.toFixed(0)}%). Treat this estimate as too low.`
		: `${g.label} are harder to judge: shown one that waited over 30 days and one that didn’t, the model picks the right one about ${Math.round(g.auc * 100)} times in 100, against 69 for all pets.`);
}

/**
 * Remove contact and payment details from text that a shared link shows.
 * A link is not verified, so it must not carry a phone number, account number, e-mail or web address.
 */
const DATE_OR_TIME = /^\(?(?:\d{1,2}([.\/-])\d{1,2}\1(?:19|20)\d\d|(?:19|20)\d\d([.\/-])\d{1,2}\2\d{1,2}|\d{1,2}\.\d\d\s?-\s?\d{1,2}\.\d\d)$/;

// A sum of money written in thousands, such as 1,000,000, is not a phone number.
const GROUPED = /^[1-9]\d{0,2}(?:,\d{3}){2,}(?:\.\d+)?$/;

export function cleanShownText(text) {
	const original = String(text ?? '');
	// Full-width digits and letters are matched in their plain form; clean text is returned untouched.
	const plain = original.normalize('NFKC');
	const cleaned = plain
		.replace(/\b(?:https?:\/\/|www\.)\S+/gi, '[link removed]')
		.replace(/\b[\w.+-]+@[\w-]+\.[\w.-]+\b/g, '[e-mail removed]')
		.replace(/\b(?:[\w-]+\.)+(?:(?:com|net|org|xyz|info)(?:\.my)?\b(?:\/\S*)?|(?:my|me|ly|io|co)\/\S*)/gi, '[link removed]')
		.replace(/(^|[\s(:])@[\w.]{3,}/g, '$1[handle removed]')
		// Eight or more digits, however they are spaced: a phone or account number.
		.replace(/\+?\(?\d(?:[\s().,\/-]{0,2}\d){7,}/g, (found) => (DATE_OR_TIME.test(found) || GROUPED.test(found) ? found : '[number removed]'));
	return cleaned === plain ? original : cleaned;
}

export function ageInMonths(value, unit) {
	const n = typeof value === 'string' && value.trim() === '' ? NaN : Number(value);
	return unit === 'years' ? n * 12 : n;
}

/** Text that says the age in words, so a wrong unit stands out. */
export function ageInWords(months) {
	if (!Number.isFinite(months) || months < 0) return '';
	if (months < 12) return `${months} month${months === 1 ? '' : 's'} old`;
	const years = Math.floor(months / 12);
	const rest = months % 12;
	return `${years} year${years === 1 ? '' : 's'}${rest ? ` ${rest} month${rest === 1 ? '' : 's'}` : ''} old`;
}

/** Current campaign link version. Version 1 had one food price for cats and dogs. */
export const LINK_VERSION = 2;

/** Bring an older campaign link up to the current version, or return null if it cannot be read. */
export function migrateLink(raw) {
	if (!raw || typeof raw !== 'object') return null;
	const version = raw.v ?? 1;
	if (version > LINK_VERSION) return null;
	const out = { ...raw, v: LINK_VERSION };
	if (version === 1 && raw.costs && typeof raw.costs === 'object') {
		const { foodPerPetMonth, ...rest } = raw.costs;
		out.costs = foodPerPetMonth === undefined ? rest : { ...rest, foodCatMonth: foodPerPetMonth, foodDogMonth: foodPerPetMonth };
	}
	return out;
}

export function imageSize(bytes) {
	const b = bytes;
	const u16 = (i) => (b[i] << 8) | b[i + 1];
	const u32 = (i) => ((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0;
	if (b.length > 24 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
		return { width: u32(16), height: u32(20) };
	}
	if (b.length > 4 && b[0] === 0xff && b[1] === 0xd8) {
		let i = 2;
		while (i + 9 < b.length) {
			if (b[i] !== 0xff) { i++; continue; }
			const marker = b[i + 1];
			if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0xff) { i += marker === 0xff ? 1 : 2; continue; }
			if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
				return { width: u16(i + 7), height: u16(i + 5) };
			}
			i += 2 + u16(i + 2);
		}
		return null;
	}
	const text = (i, n) => String.fromCharCode(...b.slice(i, i + n));
	if (b.length >= 30 && text(0, 4) === 'RIFF' && text(8, 4) === 'WEBP') {
		const kind = text(12, 4);
		if (kind === 'VP8X') return { width: 1 + (b[24] | (b[25] << 8) | (b[26] << 16)), height: 1 + (b[27] | (b[28] << 8) | (b[29] << 16)) };
		if (kind === 'VP8L') {
			const bits = b[21] | (b[22] << 8) | (b[23] << 16) | (b[24] << 24);
			return { width: 1 + (bits & 0x3fff), height: 1 + ((bits >>> 14) & 0x3fff) };
		}
		if (kind === 'VP8 ') return { width: (b[26] | (b[27] << 8)) & 0x3fff, height: (b[28] | (b[29] << 8)) & 0x3fff };
	}
	return null;
}

export function pixelSpread(pixels) {
	let sum = 0;
	let sq = 0;
	for (let i = 0; i < pixels.length; i++) { sum += pixels[i]; sq += pixels[i] * pixels[i]; }
	const mean = sum / pixels.length;
	return Math.sqrt(Math.max(0, sq / pixels.length - mean * mean));
}
