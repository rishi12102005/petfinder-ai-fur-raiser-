import { amountText, currency, unit } from './currency.js';
/**
 * Care-need planner and simulated pledge ledger.
 * Money is held as integer sen (1 MYR = 100 sen) so totals never drift.
 */

/** Published Billplz Basic plan rates, read December 17, 2026. See docs/COST_SOURCES.md. Tax is not included. */
export const PAYMENT_METHODS = Object.freeze({
	wallet: Object.freeze({ label: 'DuitNow QR or e-wallet', permille: 15, flatSen: 0 }),
	fpx: Object.freeze({ label: 'FPX online banking', permille: 0, flatSen: 125 }),
	card: Object.freeze({ label: 'Malaysian card', permille: 18, flatSen: 0 })
});
export const PAYOUT_FEE_SEN = 125; // one bank transfer from the sponsor pool to a rescuer
export const PLATFORM_FEE_RATE = 0; // PetFinder.my takes nothing
export const SPONSOR_MATCH_RATE = 0.5; // simulated corporate match per donor ringgit
export const CLOUD_API_FIXED_MYR = 180; // illustrative always-on managed container + model endpoint baseline
export const CLOUD_PHOTO_CALL_SEN = 10; // RM 0.10 assumed server cost of one check by the large photo network
export const WORKERS_PAID_MYR = 22.5; // ~USD 5/mo Cloudflare Workers Paid tier if exceeding free webhook quota
export const QR_ACTIVATION_ONCE_MYR = 50; // published Billplz DuitNow QR activation fee

/**
 * Default planning costs in MYR, editable in the app. They are not quotes.
 * They are our own assumptions; docs/COST_SOURCES.md records what each cited page states.
 */
export const CARE_COSTS_MYR = Object.freeze({
	foodCatMonth: 60,
	foodDogMonth: 150,
	vaccinationPerPet: 60,
	dewormingPerPet: 5,
	sterilizationPerPet: 150,
	minorInjury: 100,
	seriousInjury: 600
});

export const formatMyr = (sen) =>
	`${unit} ${(sen / 100 * currency.rate).toLocaleString('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

/**
 * Months of food to budget. The cut-offs were chosen on grouped out-of-fold predictions so that the
 * total budget matches an earlier rule, 1 + round(3 x risk), while covering more of the real long waits.
 * The notebook shows the comparison. Four months is a cap: the data only says "not adopted after 100 days".
 */
export const FOOD_MONTH_CUTS = Object.freeze([0.39, 0.515, 0.63]);
export const foodMonths = (longStayProb) => 1 + FOOD_MONTH_CUTS.filter((cut) => longStayProb > cut).length;

// Review aid only. Never add speculative costs to pledges or sponsor priority.
export function backupFoodSen(profile, risk, costs = CARE_COSTS_MYR) {
	if (!(Number(profile.Age) < 4) || foodMonths(risk) !== 1) return 0;
	const price = Number(profile.Type) === 1 ? costs.foodDogMonth : costs.foodCatMonth;
	return Math.round(price * Math.max(1, Number(profile.Quantity ?? 1)) * 100);
}

export function computeCarePlan(profile, longStayProb, costs = CARE_COSTS_MYR) {
	const qty = Math.max(1, Number(profile.Quantity ?? 1));
	const health = Number(profile.Health ?? 1);
	const months = foodMonths(longStayProb);
	const food = Number(profile.Type) === 1 ? costs.foodDogMonth : costs.foodCatMonth;
	const milestones = [];
	const add = (id, title, amountMyr, reason) =>
		milestones.push({ id, title, goalSen: Math.round(amountMyr * 100), fundedSen: 0, reason });

	add(
		'food_shelter',
		`Food for ${months} ${months === 1 ? 'month' : 'months'} · ${qty} ${qty > 1 ? 'pets' : 'pet'}`,
		food * qty * months,
		`We budget ${amountText(food)} a month for each pet. A longer expected wait means more months, up to four.`
	);
	if (Number(profile.Vaccinated ?? 1) !== 1) {
		add('vaccination', 'Vaccination Package', costs.vaccinationPerPet * qty,
			'Profile indicates vaccination is incomplete or unverified.');
	}
	if (Number(profile.Dewormed ?? 1) !== 1) {
		add('deworming', 'Deworming & Parasite Care', costs.dewormingPerPet * qty,
			'Profile indicates deworming is incomplete or unverified.');
	}
	if (Number(profile.Sterilized ?? 1) !== 1) {
		add('sterilization', 'Spay / Neuter Sponsorship', costs.sterilizationPerPet * qty,
			'Profile indicates sterilization is incomplete or unverified.');
	}
	if (health >= 2) {
		add('vet_medical', health === 3 ? 'Urgent Veterinary Treatment' : 'Minor Injury Recovery Fund',
			health === 3 ? costs.seriousInjury : costs.minorInjury,
			'Health status indicates active medical need.');
	}

	return {
		longStayProb,
		urgencyTier: longStayProb >= 0.65 ? 'High' : longStayProb >= 0.4 ? 'Medium' : 'Standard',
		milestones,
		goalSen: milestones.reduce((sum, m) => sum + m.goalSen, 0)
	};
}

export function feeOn(grossSen, method = 'wallet') {
	const { permille, flatSen } = PAYMENT_METHODS[method];
	return flatSen + Math.floor((grossSen * permille + 500) / 1000);
}

function grossNeededFor(netSen, method) {
	const { permille, flatSen } = PAYMENT_METHODS[method];
	let gross = Math.max(0, Math.floor((netSen + flatSen) / (1 - permille / 1000)) - 2);
	while (gross - feeOn(gross, method) < netSen) gross++;
	return gross;
}

/**
 * Apply a simulated pledge to one milestone. Never charges more than the milestone
 * still needs: the donor is charged first, and the sponsor match covers only what is left.
 * The payment fee applies once, to the donor's payment. The match is already in the pool.
 * Returns new objects; the inputs are not changed.
 */
export function applySimulatedPledge(milestones, ledger, { milestoneId, amountMyr, donorName, sponsorMatch, recipientId, matchLimitSen = Infinity, method = 'wallet' }) {
	if (!Object.hasOwn(PAYMENT_METHODS, method)) return { ok: false, error: 'Unknown payment method.' };
	const milestone = milestones.find((m) => m.id === milestoneId);
	if (!milestone) return { ok: false, error: 'Unknown milestone.' };
	const requestedSen = Math.round(Number(amountMyr) * 100);
	if (!Number.isFinite(requestedSen) || requestedSen <= 0) return { ok: false, error: 'Enter a valid pledge amount.' };
	const remainingSen = milestone.goalSen - milestone.fundedSen;
	if (remainingSen <= 0) return { ok: false, error: 'This milestone is already fully funded.' };

	const donorSen = Math.min(requestedSen, grossNeededFor(remainingSen, method));
	const gatewayFeeSen = feeOn(donorSen, method);
	const donorNetSen = donorSen - gatewayFeeSen;
	if (donorNetSen <= 0) {
		return { ok: false, error: `The ${formatMyr(gatewayFeeSen)} fee would use up this pledge. Choose a larger amount or another payment method.` };
	}
	const matchSen = sponsorMatch
		? Math.max(0, Math.min(Math.round(donorSen * SPONSOR_MATCH_RATE), remainingSen - donorNetSen, matchLimitSen))
		: 0;
	const grossSen = donorSen + matchSen;
	const netSen = donorNetSen + matchSen;

	const entry = {
		id: `SIM-${Date.now()}-${ledger.length + 1}`,
		simulated: true,
		milestoneId,
		milestoneTitle: milestone.title,
		donorName: String(donorName || '').trim().slice(0, 60) || 'Anonymous Supporter',
		recipientId: String(recipientId || 'RESCUER-DEMO'),
		requestedSen,
		donorSen,
		matchSen,
		method,
		grossSen,
		gatewayFeeSen,
		netSen,
		timestampIso: new Date().toISOString()
	};
	return {
		ok: true,
		entry,
		ledger: [entry, ...ledger],
		milestones: milestones.map((m) => (m.id === milestoneId ? { ...m, fundedSen: m.fundedSen + netSen } : m))
	};
}

/**
 * Preview two sponsor policies. Ranking by risk per remaining ringgit favors smaller plans.
 * Ties keep their listed order.
 * Each funded pet gets one bank transfer: its remaining need plus the transfer fee, until the pool runs out.
 */
export function allocateSponsorPool(pets, poolSen, policy = 'risk') {
	if (policy === 'protected') {
		const indexed = pets.map((pet, slot) => ({ ...pet, slot }));
		const baseline = allocateSponsorPool(indexed, poolSen, 'risk');
		const mixed = allocateSponsorPool(indexed, poolSen, 'balanced');
		const paid = new Map(mixed.rows.map(r => [r.slot, r.netSen]));
		const fallback = baseline.rows.some(r => r.Quantity > 1 && paid.get(r.slot) < r.netSen);
		const chosen = fallback ? baseline : mixed;
		return { ...chosen, fallback, rows: chosen.rows.map(({ slot, ...row }) => row) };
	}
	const priority = (pet) => {
		if (policy === 'risk') return pet.longStayProb;
		if (pet.needSen <= 0) return -1;
		if (policy === 'efficiency') return pet.longStayProb / pet.needSen;
		if (policy === 'balanced') return pet.longStayProb / Math.pow(pet.needSen / 100, 0.1);
		return pet.longStayProb;
	};
	let leftSen = Math.max(0, Math.floor(poolSen));
	const rows = [...pets]
		.sort((a, b) => priority(b) - priority(a))
		.map((pet) => {
			const needSen = Math.max(0, pet.needSen);
			const grantSen = needSen > 0 && leftSen > PAYOUT_FEE_SEN ? Math.min(needSen + PAYOUT_FEE_SEN, leftSen) : 0;
			leftSen -= grantSen;
			return { ...pet, needSen, grantSen, netSen: Math.max(0, grantSen - PAYOUT_FEE_SEN) };
		});
	return { rows, leftSen };
}

export function petCareTags(pet) {
	const tags = [Number(pet.Type) === 2 ? 'Cat' : 'Dog'];
	if (Number(pet.Health ?? 1) >= 2) tags.push('Medical care');
	if (Number(pet.Vaccinated ?? 1) !== 1 || Number(pet.Dewormed ?? 1) !== 1 || Number(pet.Sterilized ?? 1) !== 1) {
		tags.push('Preventive care');
	}
	if (Number(pet.Quantity ?? 1) > 1) tags.push(`Litter (${Number(pet.Quantity)})`);
	return tags;
}

export function filterSponsorPets(pets, { species = 'all', need = 'all' } = {}) {
	return pets.filter((pet) => {
		if (species === 'dog' && Number(pet.Type) !== 1) return false;
		if (species === 'cat' && Number(pet.Type) !== 2) return false;
		if (need === 'medical' && Number(pet.Health ?? 1) < 2) return false;
		if (need === 'preventive' &&
			!(Number(pet.Vaccinated ?? 1) !== 1 || Number(pet.Dewormed ?? 1) !== 1 || Number(pet.Sterilized ?? 1) !== 1)) {
			return false;
		}
		if (need === 'litter' && Number(pet.Quantity ?? 1) <= 1) return false;
		return true;
	});
}

/**
 * Compare Option A (proposed static browser ONNX judge demo on Cloudflare Pages Free) vs.
 * Option B (illustrative hosted Cloud Inference API + managed backend), returning
 * monthly infrastructure cost, net funds for care after gateway fees, and break-even pledges.
 */
export function compareDeploymentOptions({ visitors, photoPct, convPct, avgPledgeMyr, method = 'wallet' }) {
	const safeVisitors = Math.max(0, Number(visitors) || 0);
	const safePhotoPct = Math.max(0, Math.min(100, Number(photoPct) || 0));
	const safeConvPct = Math.max(0, Math.min(100, Number(convPct) || 0));
	const pledges = Math.round(safeVisitors * (safeConvPct / 100));
	const photoChecks = Math.round(safeVisitors * (safePhotoPct / 100));
	const amountSen = Math.max(0, Math.round((Number(avgPledgeMyr) || 0) * 100));
	const activeMethod = Object.hasOwn(PAYMENT_METHODS, method) ? method : 'wallet';
	const netPerPledgeSen = amountSen > 0 ? Math.max(0, amountSen - feeOn(amountSen, activeMethod)) : 0;
	const grossAfterGatewaySen = pledges * netPerPledgeSen;

	const optionAInfraSen = 0;
	const optionBInfraSen = Math.round(CLOUD_API_FIXED_MYR * 100) + photoChecks * CLOUD_PHOTO_CALL_SEN;
	const activationOnceSen = Math.round(QR_ACTIVATION_ONCE_MYR * 100);
	const workersPaidSen = Math.round(WORKERS_PAID_MYR * 100);

	return {
		pledges,
		photoChecks,
		netPerPledgeSen,
		grossAfterGatewaySen,
		optionA: {
			monthlyInfraSen: optionAInfraSen,
			netForCareSen: grossAfterGatewaySen - optionAInfraSen,
			breakEvenMonthlyPledges: 0,
			activationPledgesOnce: netPerPledgeSen > 0 ? Math.ceil(activationOnceSen / netPerPledgeSen) : null,
			paidWebhookBreakEvenPledges: netPerPledgeSen > 0 ? Math.ceil(workersPaidSen / netPerPledgeSen) : null
		},
		optionB: {
			monthlyInfraSen: optionBInfraSen,
			netForCareSen: grossAfterGatewaySen - optionBInfraSen,
			breakEvenMonthlyPledges: netPerPledgeSen > 0 ? Math.ceil(optionBInfraSen / netPerPledgeSen) : null
		},
		monthlySavingsSen: optionBInfraSen - optionAInfraSen
	};
}
