import { cleanShownText, migrateLink, roundedRisk } from './checks.js';
import { CARE_COSTS_MYR, computeCarePlan, formatMyr } from './fundraising.js';
import { predictAdoptionRisk } from './inference.js';
import { MAX_COST_MYR, parseAmount, validateProfileInput } from './safeguards.js';
import { checkCampaign } from './sign.js';

/* Embeddable care card. Decodes and verifies #pet=<signed_payload> directly; never trusts unverified name/goal params. */
const $ = (id) => document.getElementById(id);

function extractToken(hash) {
	const raw = hash.startsWith('#') ? hash.slice(1) : hash;
	if (raw.startsWith('pet=')) return raw.slice(4).split('&')[0];
	return new URLSearchParams(raw).get('pet') || '';
}

function decodePayload(token) {
	if (!token || token.length > 85000 || !/^[A-Za-z0-9_-]+$/.test(token)) return null;
	const bin = atob(token.replace(/-/g, '+').replace(/_/g, '/'));
	return JSON.parse(new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0))));
}

async function render() {
	$('risk').hidden = true;
	$('status').hidden = true;
	$('open').hidden = false;
	$('open').href = './index.html';
	$('name').textContent = 'A pet in rescue';
	$('goal').textContent = '';
	const hash = location.hash;
	$('code').textContent = 'A demo, not verified. No real payments.';
	const token = extractToken(location.hash);
	if (!token) return;
	try {
		const decoded = decodePayload(token);
		const raw = migrateLink(decoded);
		const validated = raw ? validateProfileInput(raw) : null;
		const text = (v) => v === undefined || typeof v === 'string';
		if (!raw || !validated?.ok || ![1, 2].includes(raw.Type) || !text(raw.Name) || !text(raw.Description)
			|| (raw.costs !== undefined && (!raw.costs || typeof raw.costs !== 'object'))) throw new Error('Invalid campaign');
		const sig = await checkCampaign(decoded);
		if (hash !== location.hash) return;
		if (sig.status === 'changed') {
			$('name').textContent = 'Link changed after signing';
			$('goal').textContent = '';
			$('status').textContent = 'This link was changed after it was signed. Do not trust its details.';
			$('status').hidden = false;
			$('open').hidden = true;
			return;
		}
		const costs = { ...CARE_COSTS_MYR };
		if (raw.costs && typeof raw.costs === 'object') {
			for (const k of Object.keys(CARE_COSTS_MYR)) {
				const v = raw.costs[k];
				if (v !== undefined) {
					if (typeof v !== 'number' || parseAmount(v, MAX_COST_MYR) === null) throw new Error('Invalid cost');
					costs[k] = v;
				}
			}
		}
		const res = await fetch('./models/adoption_risk_model.json', { cache: 'no-cache' });
		if (!res.ok) throw new Error('Model unavailable');
		const model = await res.json();
		if (hash !== location.hash) return;
		const prob = predictAdoptionRisk(model, validated.profile);
		const plan = computeCarePlan(validated.profile, prob, costs);
		const name = cleanShownText(validated.display.Name).trim();
		$('name').textContent = name ? `Help care for ${name}` : 'Help care for a rescued pet';
		$('risk').textContent = `${roundedRisk(plan.longStayProb)} likely to wait >30 days (${plan.urgencyTier})`;
		$('risk').hidden = false;
		$('goal').textContent = `Care plan estimate: ${formatMyr(plan.goalSen)}`;
		$('open').href = `./index.html#pet=${token}`;
		$('code').textContent = sig.code
			? `Code ${sig.code} · Demo, not verified. No real payments.`
			: 'Unsigned link · Demo, not verified. No real payments.';
	} catch {
		$('name').textContent = 'Care plan unavailable';
		$('status').textContent = 'This care card link is invalid or incomplete.';
		$('status').hidden = false;
		$('open').hidden = true;
	}
}

window.addEventListener('hashchange', render);
render();
