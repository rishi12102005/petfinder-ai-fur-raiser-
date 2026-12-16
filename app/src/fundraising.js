/**
 * Care-need planner and simulated pledge ledger.
 * Money is held as integer sen (1 MYR = 100 sen) so totals never drift.
 */

export const GATEWAY_FEE_RATE = 0.03; // assumed payment processor fee
export const PLATFORM_FEE_RATE = 0; // PetFinder.my takes nothing
export const SPONSOR_MATCH_RATE = 0.5; // simulated corporate match per donor ringgit

/**
 * Default planning costs in MYR, editable in the app. They are not quotes.
 * Sources and the parts that remain assumptions are listed in docs/COST_SOURCES.md.
 */
export const CARE_COSTS_MYR = Object.freeze({
  foodPerPetMonth: 50,
  vaccinationPerPet: 60,
  dewormingPerPet: 5,
  sterilizationPerPet: 150,
  minorInjury: 100,
  seriousInjury: 400
});

export const formatMyr = (sen) =>
  `RM ${(sen / 100).toLocaleString('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

/** Turn the long-stay risk and medical flags into fundable milestones. */
export function computeCarePlan(profile, longStayProb, costs = CARE_COSTS_MYR) {
  const qty = Math.max(1, Number(profile.Quantity ?? 1));
  const health = Number(profile.Health ?? 1);
  const months = 1 + Math.round(longStayProb * 3);
  const milestones = [];
  const add = (id, title, amountMyr, reason) =>
    milestones.push({ id, title, goalSen: Math.round(amountMyr * 100), fundedSen: 0, reason });

  add(
    'food_shelter',
    `${months}-Month Food & Shelter Care (${qty} ${qty > 1 ? 'pets' : 'pet'})`,
    costs.foodPerPetMonth * qty * months,
    `Predicted ${(longStayProb * 100).toFixed(0)}% probability of a stay longer than 30 days.`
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

const feeOn = (grossSen) => Math.round(grossSen * GATEWAY_FEE_RATE);

/** Smallest gross amount whose net after the gateway fee covers netSen. */
function grossNeededFor(netSen) {
  let gross = Math.floor(netSen / (1 - GATEWAY_FEE_RATE)) - 2;
  while (gross - feeOn(gross) < netSen) gross++;
  return gross;
}

/**
 * Apply a simulated pledge to one milestone. Never charges more than the milestone
 * still needs: the donor is charged first, and the sponsor match covers only what is left.
 * Returns new objects; the inputs are not changed.
 */
export function applySimulatedPledge(milestones, ledger, { milestoneId, amountMyr, donorName, sponsorMatch, recipientId, matchLimitSen = Infinity }) {
  const milestone = milestones.find((m) => m.id === milestoneId);
  if (!milestone) return { ok: false, error: 'Unknown milestone.' };
  const requestedSen = Math.round(Number(amountMyr) * 100);
  if (!Number.isFinite(requestedSen) || requestedSen <= 0) return { ok: false, error: 'Enter a valid pledge amount.' };
  const remainingSen = milestone.goalSen - milestone.fundedSen;
  if (remainingSen <= 0) return { ok: false, error: 'This milestone is already fully funded.' };

  const maxGrossSen = grossNeededFor(remainingSen);
  const donorSen = Math.min(requestedSen, maxGrossSen);
  const matchSen = sponsorMatch
    ? Math.max(0, Math.min(Math.round(donorSen * SPONSOR_MATCH_RATE), maxGrossSen - donorSen, matchLimitSen))
    : 0;
  const grossSen = donorSen + matchSen;
  const gatewayFeeSen = feeOn(grossSen);
  const netSen = grossSen - gatewayFeeSen;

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
 * Share a sponsor pool across pets, highest long-stay risk first. Ties keep their listed order.
 * Each pet gets its remaining need (plus the gateway fee) until the pool runs out.
 */
export function allocateSponsorPool(pets, poolSen) {
  let leftSen = Math.max(0, Math.floor(poolSen));
  const rows = [...pets]
    .sort((a, b) => b.longStayProb - a.longStayProb)
    .map((pet) => {
      const needSen = Math.max(0, pet.needSen);
      const grantSen = needSen > 0 ? Math.min(grossNeededFor(needSen), leftSen) : 0;
      leftSen -= grantSen;
      return { ...pet, needSen, grantSen, netSen: Math.min(needSen, grantSen - feeOn(grantSen)) };
    });
  return { rows, leftSen };
}
