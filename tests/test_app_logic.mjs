import assert from 'node:assert/strict';
import {
  buildAdoptionFeatureVector,
  computeTfidf,
  interpretPhoto,
  photoInput,
  predictAdoptionRisk,
  predictLightGBM,
  predictTextLogit
} from '../app/src/inference.js';
import { allocateSponsorPool, applySimulatedPledge, computeCarePlan } from '../app/src/fundraising.js';
import {
  checkPledgeRateLimit,
  parseAmount,
  validateImageFile,
  validateProfileInput
} from '../app/src/safeguards.js';

// 1. TF-IDF L2 normalization check
const tfidf = computeTfidf('Friendly dog needs vaccine', { friendly: 0, dog: 1, vaccine: 2 }, [1.5, 1.2, 2.0]);
const norm = Math.sqrt(tfidf.reduce((s, v) => s + v * v, 0));
assert.ok(Math.abs(norm - 1.0) < 1e-9, 'TF-IDF vector must be L2-normalized');

// 2. Photo input and interpretation of the network's outputs
const rgba = new Uint8ClampedArray(4 * 4 * 4).fill(255);
assert.equal(photoInput(rgba, 4, 4, 2).length, 12);
const meta = { tips: [
  { index: 1, bad: 1, threshold: 0.5, advice: 'blurry' },
  { index: 2, bad: 0, threshold: 0.5, advice: 'no face' }
] };
assert.deepEqual(interpretPhoto([0, 3, 3], meta), { score: 50, tips: ['blurry'] });
assert.deepEqual(interpretPhoto([-20, -3, -3], meta), { score: 1, tips: ['no face'] });

// 3. Care plan & simulated pledge routing
const plan = computeCarePlan(
  { Quantity: 2, Health: 2, Vaccinated: 2, Dewormed: 1, Sterilized: 2 },
  0.72
);
assert.equal(plan.urgencyTier, 'High');
assert.ok(plan.milestones.some((m) => m.id === 'vaccination'));
assert.ok(plan.milestones.some((m) => m.id === 'sterilization'));
assert.ok(plan.milestones.some((m) => m.id === 'vet_medical'));

const pledge = (milestones, opts) => applySimulatedPledge(milestones, [], {
  milestoneId: 'vaccination', donorName: 'Test Donor', sponsorMatch: true, recipientId: 'SHELTER-1', ...opts
});
const first = pledge(plan.milestones, { amountMyr: 20 });
assert.equal(first.entry.simulated, true);
assert.equal(first.entry.grossSen, 3000);
assert.equal(first.entry.netSen, 2910);
assert.equal(first.milestones.find((m) => m.id === 'vaccination').fundedSen, 2910);
assert.equal(plan.milestones.find((m) => m.id === 'vaccination').fundedSen, 0, 'inputs must not be mutated');

// A milestone lands exactly on its goal, whatever the pledge size, and then refuses more.
for (const sponsorMatch of [true, false]) {
  for (const amountMyr of [1, 7.77, 63, 99.99, 2000]) {
    let ms = plan.milestones;
    for (let i = 0; i < 500; i++) {
      const res = pledge(ms, { amountMyr, sponsorMatch });
      if (!res.ok) break;
      assert.ok(res.entry.donorSen <= res.entry.requestedSen && res.entry.matchSen >= 0);
      assert.equal(res.entry.donorSen + res.entry.matchSen, res.entry.netSen + res.entry.gatewayFeeSen);
      ms = res.milestones;
    }
    const done = ms.find((m) => m.id === 'vaccination');
    assert.equal(done.fundedSen, done.goalSen);
  }
}
assert.equal(pledge(plan.milestones, { amountMyr: 5, milestoneId: 'nope' }).ok, false);

// The largest allowed litter can still be funded with allowed pledges.
const litter = computeCarePlan({ Quantity: 25, Health: 3, Vaccinated: 2, Dewormed: 2, Sterilized: 2 }, 0.99);
assert.ok(litter.milestones.every((m) => pledge(litter.milestones, { milestoneId: m.id, amountMyr: 100 }).ok));

// Sponsor pool: highest risk first, ties keep order, never overspent, funded pets skipped.
const pets = [
  { name: 'low', longStayProb: 0.2, needSen: 10000 },
  { name: 'high', longStayProb: 0.9, needSen: 10000 },
  { name: 'done', longStayProb: 0.95, needSen: 0 },
  { name: 'tie-a', longStayProb: 0.5, needSen: 10000 },
  { name: 'tie-b', longStayProb: 0.5, needSen: 10000 }
];
const shared = allocateSponsorPool(pets, 25000);
assert.deepEqual(shared.rows.map((r) => r.name), ['done', 'high', 'tie-a', 'tie-b', 'low']);
assert.deepEqual(shared.rows.map((r) => r.netSen >= r.needSen), [true, true, true, false, false]);
assert.equal(shared.rows.reduce((s, r) => s + r.grantSen, 0) + shared.leftSen, 25000);
assert.equal(shared.rows[0].grantSen, 0);
assert.equal(shared.rows[4].grantSen, 0);
assert.equal(allocateSponsorPool(pets, -5).leftSen, 0);

// A sponsor match cannot exceed what the pool still holds, and edited costs change goals.
assert.equal(pledge(plan.milestones, { amountMyr: 20, matchLimitSen: 250 }).entry.matchSen, 250);
assert.equal(pledge(plan.milestones, { amountMyr: 20, matchLimitSen: 0 }).entry.matchSen, 0);
const custom = computeCarePlan({ Quantity: 2, Health: 1, Vaccinated: 2 }, 0.5, {
  foodPerPetMonth: 10, vaccinationPerPet: 7, dewormingPerPet: 0, sterilizationPerPet: 0, minorInjury: 0, seriousInjury: 0
});
assert.equal(custom.milestones.find((m) => m.id === 'vaccination').goalSen, 1400);
assert.equal(parseAmount('', 10), null);
assert.equal(parseAmount('-1', 10), null);
assert.equal(parseAmount('11', 10), null);
assert.equal(parseAmount('2.5', 10), 2.5);

// 4. Safeguards: input validation, file guard, rate limiter
assert.equal(validateProfileInput({ Age: -5, Quantity: 1, Fee: 0 }).ok, false);
for (const bad of [{ Age: '' }, { Age: 'abc' }, { Quantity: 1.5 }, { Quantity: 26 }, { Fee: -1 }, { PhotoAmt: '' }]) {
  assert.equal(validateProfileInput(bad).ok, false, JSON.stringify(bad));
}
const longText = '<i>' + 'dog '.repeat(700);
const checked = validateProfileInput({ Age: '12', Quantity: '1', Fee: '0', Description: longText });
assert.equal(checked.ok, true);
assert.equal(checked.profile.Description, longText, 'the model must score the unmodified text');
assert.equal(checked.display.Description.length, 2000);
assert.equal(validateImageFile({ type: 'application/pdf', size: 100 }).ok, false);
assert.equal(validateImageFile({ type: 'image/jpeg', size: 1024 }).ok, true);

let state = { timestamps: [], lastPledgeAt: 0 };
for (let i = 0; i < 5; i++) {
  const res = checkPledgeRateLimit(state, 10_000 + i * 3_000, 10);
  assert.equal(res.allowed, true);
  state = res.nextState;
}
const blocked = checkPledgeRateLimit(state, 25_000, 10);
assert.equal(blocked.allowed, false);

// 5. LightGBM tree prediction sanity
const mockModel = {
  objective: 'binary',
  trees: [{ split_feature: 0, decision_type: '<=', threshold: 5, default_left: true, left_child: { leaf_value: -1.0 }, right_child: { leaf_value: 1.0 } }]
};
assert.ok(predictLightGBM(mockModel, [10]) > 0.7);
assert.equal(buildAdoptionFeatureVector({ Type: 1, Age: 12, Description: 'dog' }, { tfidf_vocab: {}, tfidf_idf: [] }).length, 36);
const mockTextHead = {
  alpha: 0.2,
  intercept: -0.5,
  word: { vocab: { dog: 0 }, idf: [1.0], coef: [2.0] },
  char: { vocab: { ' do': 0 }, idf: [1.0], coef: [1.5] }
};
assert.ok(Math.abs(predictTextLogit('dog', mockTextHead) - 3.0) < 1e-9);
assert.ok(predictAdoptionRisk({ ...mockModel, text_head: mockTextHead }, { Type: 10, Age: 10, Description: 'dog' }) > 0.7);

console.log('ALL JS TESTS PASSED');
