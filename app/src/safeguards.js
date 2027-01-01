import { amountText, currency } from './currency.js';
/**
 * Input validation and demo-level abuse guards for digital fundraising.
 * These run in the browser, so a reload resets them. A production deployment
 * must enforce the same rules on the server that handles payments.
 */

export const MAX_IMAGE_BYTES = 10 * 1024 * 1024; // 10 MB
export const ALLOWED_IMAGE_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
export const MAX_DESCRIPTION_CHARS = 10_000;
export const MIN_PLEDGE_MYR = 1;
export const MAX_PLEDGE_MYR = 2_000;

const NUMERIC_RULES = [
	// field, default, min, max, integer, message
	['Age', 0, 0, 360, true, 'Age must be a whole number between 0 and 360 months.'],
	['Quantity', 1, 1, 25, true, 'Quantity must be an integer between 1 and 25.'],
	['Fee', 0, 0, 5000, false, currency.code === 'MYR' ? 'Adoption fee must be between 0 and 5000.' : `Adoption fee must be between ${amountText(0)} and ${amountText(5000)}.`],
	['PhotoAmt', 0, 0, 30, true, 'Photo count must be a whole number between 0 and 30.'],
	['VideoAmt', 0, 0, 10, true, 'Video count must be a whole number between 0 and 10.']
];

/**
 * Validate a raw profile. `profile` holds the unmodified text the model must score
 * (the model was trained on unmodified text); `display` holds shortened text for the page.
 */
export function validateProfileInput(raw) {
	const errors = [];
	const profile = { ...raw };

	for (const [field, fallback, min, max, integer, message] of NUMERIC_RULES) {
		const given = raw[field] ?? fallback;
		// Number('') is 0, so a blank box has to be rejected explicitly.
		const value = typeof given === 'string' && given.trim() === '' ? NaN : Number(given);
		if (!Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
			errors.push(message);
		}
		profile[field] = value;
	}

	profile.Name = String(raw.Name ?? '');
	profile.Description = String(raw.Description ?? '');
	if (profile.Description.length > MAX_DESCRIPTION_CHARS) {
		errors.push(`Description must be at most ${MAX_DESCRIPTION_CHARS} characters.`);
	}

	return {
		ok: errors.length === 0,
		errors,
		profile,
		display: {
			Name: profile.Name.trim().slice(0, 80),
			Description: profile.Description.trim().slice(0, 2000)
		}
	};
}

/** Validate uploaded image metadata before decoding it. */
export function validateImageFile(file) {
	if (!file) return { ok: false, error: 'No image file selected.' };
	if (!ALLOWED_IMAGE_TYPES.has(file.type)) {
		return { ok: false, error: 'Unsupported file type. Please upload JPEG, PNG, or WebP.' };
	}
	if (file.size > MAX_IMAGE_BYTES) {
		return { ok: false, error: 'Image exceeds 10 MB limit.' };
	}
	return { ok: true, error: null };
}

/** Sliding-window rate limiter and velocity guard for simulated pledges. */
export function checkPledgeRateLimit(state, nowMs, amountMyr) {
	const amt = parseAmount(amountMyr, MAX_PLEDGE_MYR);
	if (amt === null || amt < MIN_PLEDGE_MYR) {
		return { allowed: false, reason: `Pledge ${amountText(MIN_PLEDGE_MYR)} to ${amountText(MAX_PLEDGE_MYR)} with up to two decimal places.` };
	}

	const windowMs = 60_000;
	const recent = (state.timestamps || []).filter((t) => nowMs - t < windowMs);
	if (recent.length >= 5) {
		return { allowed: false, reason: 'Rate limit exceeded: max 5 pledges per minute.' };
	}
	if (state.lastPledgeAt && nowMs - state.lastPledgeAt < 2_000) {
		return { allowed: false, reason: 'Cooldown active: please wait 2 seconds between pledges.' };
	}

	return {
		allowed: true,
		reason: null,
		nextState: {
			timestamps: [...recent, nowMs],
			lastPledgeAt: nowMs
		}
	};
}

export const MAX_COST_MYR = 5_000;
export const MAX_POOL_MYR = 100_000;

/** Parse a money box: a number from 0 to max, or null. A blank box is not zero. */
export function parseAmount(text, max) {
	if (!/^\d+(?:\.\d{1,2})?$/.test(String(text).trim())) return null;
	const value = Number(text);
	return Number.isFinite(value) && value >= 0 && value <= max ? value : null;
}
