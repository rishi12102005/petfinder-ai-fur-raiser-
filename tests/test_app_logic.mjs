import assert from 'node:assert/strict';
import { PhotoChecker } from '../app/src/photo.js';
{
  const original = globalThis.Worker;
  try {
    globalThis.Worker = class { terminate() {} postMessage() {} };
    for (const reason of ['cancelled','stalled','worker_failed']) {
      const checker = new PhotoChecker();
      const pending = checker.check(null, {}, () => {}, 10);
      if (reason === 'cancelled') checker.cancel();
      if (reason === 'worker_failed') checker.worker.onerror();
      await assert.rejects(pending, { message: reason });
      assert.equal(checker.worker, null);
    }
  } finally {
    if (original === undefined) delete globalThis.Worker;
    else globalThis.Worker = original;
  }
}
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildAdoptionFeatureVector,
  computeTfidf,
  interpretPhoto,
  photoInput,
  predictAdoptionRisk,
  predictAdoptionRiskWithDrivers,
  predictLightGBM,
  predictTextLogit,
  riskWithPhoto
} from '../app/src/inference.js';
import { lapCenter50 } from '../app/src/photo.js';
import { strandLayout } from '../app/src/ribbon.js';
import { DEMO_PETS as SAMPLE_PETS } from '../app/src/demoPets.js';
import {
  ageInMonths, ageInWords, cleanShownText, describeText, groupNotes, imageSize, migrateLink, pixelSpread,
  reviewReasons, roundedRisk, textCoverage
} from '../app/src/checks.js';
import {
  allocateSponsorPool,
  applySimulatedPledge,
  compareDeploymentOptions,
  computeCarePlan,
  feeOn,
  filterSponsorPets,
  foodMonths,
  petCareTags
} from '../app/src/fundraising.js';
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

// Photo-adjusted risk: the shift is centred and capped, and better photos lower the estimate
const riskHead = { index: 3, centre: 0.5, low: -1, high: 1, intercept: 0, coef_profile: 1, coef_photo: 0.5 };
assert.deepEqual([-9, 0.7, 9].map((v) => +interpretPhoto([0, 0, 0, v], { ...meta, risk_head: riskHead }).riskShift.toFixed(6)), [-1, 0.2, 1]);
assert.ok(Math.abs(riskWithPhoto(0.6, 0, riskHead) - 0.6) < 1e-12);
assert.ok(riskWithPhoto(0.6, -1, riskHead) < 0.6 && riskWithPhoto(0.6, 1, riskHead) > 0.6);

// 2b. Native center-50% Laplacian sharpness and optional blur_calibrator
const flatRgba = new Uint8ClampedArray(16 * 16 * 4).fill(128);
assert.equal(lapCenter50(flatRgba, 16, 16), 0);
assert.equal(lapCenter50(rgba, 4, 4), 0, '2x2 center crop has no interior pixels');
const sharpRgba = new Uint8ClampedArray(20 * 20 * 4).fill(255);
for (let y = 0; y < 20; y++) {
  for (let x = 0; x < 20; x++) {
    const v = ((x + y) % 2) * 200;
    const i = (y * 20 + x) * 4;
    sharpRgba[i] = sharpRgba[i + 1] = sharpRgba[i + 2] = v;
  }
}
const sharpLap = lapCenter50(sharpRgba, 20, 20);
assert.ok(sharpLap > 5, `sharp checkerboard should have high lapCenter50 (got ${sharpLap})`);

const blurMeta = {
  outputs: ['Pawpularity', 'Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory', 'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur'],
  tips: [],
  blur_calibrator: { index: 12, intercept: 2.0, coef_logit: 1.0, coef_lap: -1.0, threshold: 0.5, advice: 'Blurry photo.' }
};
const logitsWithBlur = new Array(13).fill(0);
logitsWithBlur[12] = 0.5;
assert.deepEqual(interpretPhoto(logitsWithBlur, blurMeta, 0.2).tips, ['Blurry photo.']);
assert.deepEqual(interpretPhoto(logitsWithBlur, blurMeta, 6.0).tips, []);
assert.deepEqual(interpretPhoto(logitsWithBlur, blurMeta, null).tips, []);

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
assert.equal(first.entry.gatewayFeeSen, 30);
assert.equal(first.entry.netSen, 2970);
assert.equal(first.milestones.find((m) => m.id === 'vaccination').fundedSen, 2970);
assert.equal(plan.milestones.find((m) => m.id === 'vaccination').fundedSen, 0, 'inputs must not be mutated');

// A milestone lands exactly on its goal, whatever the pledge size, and then refuses more.
for (const [sponsorMatch, method] of [[true, 'wallet'], [false, 'wallet'], [true, 'fpx'], [false, 'fpx'], [true, 'card']]) {
  for (const amountMyr of [2, 7.77, 63, 99.99, 2000]) {
    let ms = plan.milestones;
    for (let i = 0; i < 500; i++) {
      const res = pledge(ms, { amountMyr, sponsorMatch, method });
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
// Flat bank fees eat very small gifts. A pledge that would deliver nothing is refused.
assert.equal(feeOn(2000, 'fpx'), 125);
assert.equal(feeOn(2000, 'wallet'), 30);
assert.equal(feeOn(2000, 'card'), 36);
assert.equal(pledge(plan.milestones, { amountMyr: 1, method: 'fpx' }).ok, false);
assert.equal(pledge(plan.milestones, { amountMyr: 1, method: 'wallet' }).ok, true);
assert.equal(pledge(plan.milestones, { amountMyr: 20, method: 'toString' }).ok, false);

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
const alternative = allocateSponsorPool([
  { name: 'costly', longStayProb: 0.9, needSen: 48000 },
  { name: 'small', longStayProb: 0.6, needSen: 3000 }
], 4500, 'efficiency');
assert.equal(alternative.rows[0].name, 'small');
assert.equal(alternative.rows[0].netSen, 3000);
assert.equal(alternative.rows.reduce((s, row) => s + row.grantSen, 0), 4500);
const balanced = allocateSponsorPool([
  { name: 'high costly', longStayProb: 0.8, needSen: 90000 },
  { name: 'near high small', longStayProb: 0.7, needSen: 10000 }
], 12000, 'balanced');
assert.equal(balanced.rows[0].name, 'near high small');
assert.equal(balanced.rows[0].netSen, 10000);

// A sponsor match cannot exceed what the pool still holds, and edited costs change goals.
assert.equal(pledge(plan.milestones, { amountMyr: 20, matchLimitSen: 250 }).entry.matchSen, 250);
assert.equal(pledge(plan.milestones, { amountMyr: 20, matchLimitSen: 0 }).entry.matchSen, 0);
const custom = computeCarePlan({ Quantity: 2, Health: 1, Vaccinated: 2 }, 0.5, {
  foodCatMonth: 10, foodDogMonth: 20, vaccinationPerPet: 7, dewormingPerPet: 0, sterilizationPerPet: 0, minorInjury: 0, seriousInjury: 0
});
assert.equal(custom.milestones.find((m) => m.id === 'vaccination').goalSen, 1400);
assert.deepEqual([0.1, 0.39, 0.4, 0.52, 0.63, 0.64, 1].map(foodMonths), [1, 1, 2, 3, 3, 4, 4]);
const foodGoal = (Type) => computeCarePlan({ Type, Quantity: 2 }, 0.7).milestones[0].goalSen;
assert.deepEqual([foodGoal(1), foodGoal(2)], [120000, 48000]);
assert.equal(parseAmount('', 10), null);
assert.equal(parseAmount('-1', 10), null);
assert.equal(parseAmount('11', 10), null);
assert.equal(parseAmount('2.5', 10), 2.5);
assert.equal(parseAmount('1.001', 10), null);
assert.equal(checkPledgeRateLimit({}, 10000, '13.333').allowed, false);
assert.equal(checkPledgeRateLimit({}, 10000, '1e2').allowed, false);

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

// 6. Exact LightGBM + text_head attributions
const mockProfile = { Type: 10, Age: 10, Description: 'dog' };
const mockWithDrivers = predictAdoptionRiskWithDrivers({ ...mockModel, text_head: mockTextHead }, mockProfile);
assert.ok(Math.abs(mockWithDrivers.prob - predictAdoptionRisk({ ...mockModel, text_head: mockTextHead }, mockProfile)) < 1e-12);
const mockSum = mockWithDrivers.baseline + mockWithDrivers.contributions.reduce((s, c) => s + c.delta, 0);
assert.ok(Math.abs(mockSum - mockWithDrivers.raw) < 1e-12, 'mock baseline + deltas must equal raw logit');

const realModelPath = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'app', 'models', 'adoption_risk_model.json');
const realModel = JSON.parse(fs.readFileSync(realModelPath, 'utf8'));
const realProfile = {
  Name: 'Max', Type: 1, Breed1: 307, Breed2: 0, Gender: 1, Color1: 2, Color2: 0, Color3: 0,
  Age: 84, Quantity: 1, MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2,
  Health: 3, Fee: 0, State: 41326, PhotoAmt: 2, VideoAmt: 0,
  Description: 'Senior rescued dog with chronic leg injury needing urgent veterinary care.'
};
const realProb = predictAdoptionRisk(realModel, realProfile);
const realWithDrivers = predictAdoptionRiskWithDrivers(realModel, realProfile);
assert.ok(Math.abs(realWithDrivers.prob - realProb) < 1e-12, 'attributed prob must match predictAdoptionRisk');
const realSum = realWithDrivers.baseline + realWithDrivers.contributions.reduce((s, c) => s + c.delta, 0);
assert.ok(Math.abs(realSum - realWithDrivers.raw) < 1e-11, 'real baseline + deltas must equal raw logit');
assert.ok(realWithDrivers.contributions.length > 0, 'real model must produce non-empty feature attributions');

// Hardening checks (docs/HARDENING_PLAN.md)
{
  const shippedModel = JSON.parse(fs.readFileSync(realModelPath, 'utf8'));
  // Image sizes come from the header, before any decoding.
  const png = new Uint8Array(33);
  png.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0x2e, 0xe0, 0, 0, 0x23, 0x28]);
  assert.deepEqual(imageSize(png), { width: 12000, height: 9000 });
  const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xc0, 0, 17, 8, 0x0b, 0xb8, 0x0f, 0xa0, 3, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(imageSize(jpeg), { width: 4000, height: 3000 });
  const webp = new Uint8Array(30);
  webp.set([...Buffer.from('RIFF'), 0, 0, 0, 0, ...Buffer.from('WEBPVP8X'), 0, 0, 0, 0, 0, 0, 0, 0, 0x9f, 0x0f, 0, 0xb7, 0x0b, 0]);
  assert.deepEqual(imageSize(webp), { width: 4000, height: 3000 });
  assert.equal(imageSize(new Uint8Array([1, 2, 3])), null);
  assert.equal(pixelSpread(new Float32Array(300).fill(250)), 0);
  // Old links keep their single food price for both species; newer versions are refused.
  assert.deepEqual(migrateLink({ Name: 'A', costs: { foodPerPetMonth: 70, vaccinationPerPet: 60 } }).costs,
    { vaccinationPerPet: 60, foodCatMonth: 70, foodDogMonth: 70 });
  assert.equal(migrateLink({ v: 99 }), null);
  assert.equal(cleanShownText('Call +60 12-345 6789 or a@b.com, see www.x.my'),
    'Call [number removed] or [e-mail removed], see [link removed]');
  assert.equal(cleanShownText('Milo 猫 (2)'), 'Milo 猫 (2)');
  // Ordinary text must not read as a contact: money, a site's name, a missing space after a full stop.
  for (const text of ['RM 1,000,000', 'Found through PetFinder.my', 'vaccinated.My dog is calm', 'seen 12/05/2026']) {
    assert.equal(cleanShownText(text), text, text);
  }
  for (const text of ['call 012,345,6789', 'call 012/345/6789', 'call 012,345,678', '０１２３４５６７８９', 'evil.com', 'wa.me/x']) {
    assert.notEqual(cleanShownText(text), text, text);
  }
  for (const text of ['012.345.6789', '(012) 345 6789', 't.me/abc', 'IG @rescuer_kl', 'Maybank 1234 5678 9012']) {
    assert.notEqual(cleanShownText(text), text, text);
  }
  for (const text of ['Vaccinated 12.10.2023.', 'Born 2023-10-12', 'Visit 10.30-12.30', 'About 2 to 3 years, RM 150']) {
    assert.equal(cleanShownText(text), text);
  }
  assert.equal(ageInMonths('7', 'years'), 84);
  assert.ok(Number.isNaN(ageInMonths('', 'months')));
  assert.equal(ageInWords(30), '2 years 6 months old');
  assert.equal(roundedRisk(0.8549), 'about 85%');
  // Nonsense text is not recognised; English and Malay are.
  const vocab = shippedModel.text_head.char.vocab;
  assert.ok(textCoverage('qzxv wkpj hgrt bnmq zzvx plkj', vocab) < 0.12);
  assert.ok(textCoverage('Anak kucing comel perlukan rumah baru', vocab) > 0.12);
  assert.ok(describeText('', shippedModel) !== null);
  assert.equal(describeText('Friendly dog, good with children.', shippedModel), null);
  // Counts that move the estimate a lot, and large goals, need a person's review.
  const kitten = { ...SAMPLE_PETS[0], Type: 2, Breed1: 266, Age: 2, Quantity: 3, PhotoAmt: 0 };
  const withPhotos = { ...kitten, PhotoAmt: 3 };
  const pWith = predictAdoptionRisk(shippedModel, withPhotos);
  assert.ok(reviewReasons(shippedModel, kitten, predictAdoptionRisk(shippedModel, kitten), 10000).some((r) => /photo and video counts/.test(r)));
  assert.ok(reviewReasons(shippedModel, withPhotos, pWith, 300000).some((r) => /vet quote/.test(r)));
  assert.deepEqual(reviewReasons(shippedModel, { ...withPhotos, Health: 1 }, pWith, 10000), []);
  assert.ok(reviewReasons(shippedModel, { ...withPhotos, Health: 3 }, pWith, 10000).some((r) => /vet report/.test(r)));
  assert.equal(groupNotes({ PhotoAmt: 0, Description: '' }).length, 1);
  // Mismatched photo files raise an error instead of a number; a far-off photo is marked, not scored.
  const meta = JSON.parse(fs.readFileSync(new URL('../app/models/photo_model.json', import.meta.url)));
  assert.throws(() => interpretPhoto(new Array(meta.outputs.length - 1).fill(0), meta), /do not match/);
  assert.throws(() => interpretPhoto(new Array(meta.outputs.length).fill(0), { ...meta, preprocess: 'centre-crop' }), /do not match/);
  const base = meta.out_of_range ? { ...meta, outputs: meta.outputs.slice(0, -1) } : meta;
  const far = { ...base, outputs: [...base.outputs, 'OutOfRange'], out_of_range: { index: base.outputs.length, threshold: 2 } };
  const unusual = interpretPhoto([...new Array(base.outputs.length).fill(0), 5], far);
  assert.ok(unusual.unusual && Number.isFinite(unusual.score) && unusual.riskShift === undefined);
  const usual = interpretPhoto([...new Array(base.outputs.length).fill(0), 1], far);
  assert.ok(!usual.unusual && Number.isFinite(usual.riskShift));
}

// 2-option deployment cost & break-even comparison
{
  const cmp = compareDeploymentOptions({ visitors: 1000, photoPct: 30, convPct: 2, avgPledgeMyr: 20, method: 'wallet' });
  assert.equal(cmp.pledges, 20);
  assert.equal(cmp.photoChecks, 300);
  assert.equal(cmp.netPerPledgeSen, 1970);
  assert.equal(cmp.grossAfterGatewaySen, 39400);
  assert.equal(cmp.optionA.monthlyInfraSen, 0);
  assert.equal(cmp.optionA.breakEvenMonthlyPledges, 0);
  assert.equal(cmp.optionA.activationPledgesOnce, 3); // ceil(5000 / 1970)
  assert.equal(cmp.optionB.monthlyInfraSen, 21000); // RM 180 + 300 * RM 0.10
  assert.equal(cmp.optionB.netForCareSen, 18400);
  assert.equal(cmp.optionB.breakEvenMonthlyPledges, 11); // ceil(21000 / 1970)
  assert.equal(cmp.monthlySavingsSen, 21000);
  const zero = compareDeploymentOptions({ visitors: 1000, photoPct: 30, convPct: 0, avgPledgeMyr: 20, method: 'wallet' });
  assert.equal(zero.optionA.netForCareSen, 0);
  assert.equal(zero.optionB.netForCareSen, -21000);
}

// Supporter cause & species filtering in Sponsor Studio
{
  assert.equal(filterSponsorPets(SAMPLE_PETS, { species: 'all', need: 'all' }).length, SAMPLE_PETS.length);
  assert.ok(filterSponsorPets(SAMPLE_PETS, { species: 'dog' }).every((p) => p.Type === 1));
  assert.ok(filterSponsorPets(SAMPLE_PETS, { species: 'cat' }).every((p) => p.Type === 2));
  assert.ok(filterSponsorPets(SAMPLE_PETS, { need: 'medical' }).every((p) => p.Health >= 2));
  assert.ok(filterSponsorPets(SAMPLE_PETS, { need: 'litter' }).every((p) => p.Quantity > 1));
  assert.deepEqual(petCareTags({ Type: 2, Quantity: 3, Health: 2, Vaccinated: 2, Dewormed: 1, Sterilized: 1 }),
    ['Cat', 'Medical care', 'Preventive care', 'Litter (3)']);
}

const strands = strandLayout(150000, [{ value: 148750 }, { value: 0 }, { value: 1250 }], 240);
assert.equal(strands[0].width + strands[2].width, 240);
assert.deepEqual([strands[1].width, strands[2].at], [0, 238]);
assert.equal(strandLayout(0, [{ value: 0 }], 240)[0].width, 0);
// Every breed in the form has its own shape row, and a breed the model never learned changes nothing.
{
  const { breedList, breedSpec } = await import('../app/src/breeds.js');
  const shipped = JSON.parse(fs.readFileSync(realModelPath));
  const names = JSON.parse(fs.readFileSync(path.join(path.dirname(realModelPath), 'labels.json'))).breeds;
  for (const type of [1, 2]) {
    const list = breedList(type);
    assert.ok(list.length >= (type === 1 ? 120 : 60));
    assert.equal(new Set(list.map((b) => b.BreedID)).size, list.length);
    for (const b of list) {
      const spec = breedSpec(b.BreedName, type);
      if (b.BreedID !== 999) assert.equal(spec.id, b.BreedID, b.BreedName);
      for (const [key, value] of Object.entries(spec)) if (typeof value === 'number') assert.ok(Number.isFinite(value), `${b.BreedName} ${key}`);
      assert.ok(spec.ear && spec.tail && spec.coat && spec.pattern, b.BreedName);
      assert.match(spec.eye + spec.nose, /^(#[0-9a-f]{6}){2}$/, b.BreedName);
    }
    for (const b of names.filter((n) => n.Type === type)) assert.ok(list.some((x) => x.BreedID === b.BreedID), b.BreedName);
    const unseen = list.filter((b) => !shipped.breeds.includes(b.BreedID));
    const risk = (Breed1) => predictAdoptionRisk(shipped, { Type: type, Age: 12, Breed1, Breed2: 0, Name: 'A', Description: 'calm' });
    for (const b of unseen) assert.equal(risk(b.BreedID), risk(unseen[0].BreedID), b.BreedName);
  }
}

console.log('ALL JS TESTS PASSED');

{
  const { backupFoodSen } = await import('../app/src/fundraising.js');
  const kitten = { Type: 2, Age: 3, Quantity: 2 };
  assert.equal(backupFoodSen(kitten, .39), 12000);
  assert.equal(backupFoodSen(kitten, .39001), 0);
  assert.equal(backupFoodSen({...kitten, Age: 4}, .25), 0);
  assert.equal(backupFoodSen({...kitten, Type: 1}, .25), 30000);
  assert.equal(backupFoodSen(kitten, .25, {foodCatMonth: 40}), 8000);
}

// A recovery cone is fitted round the ears too, so they cannot pass through its wall.
{
  const { buildCone } = await import('../app/src/stand.js?v=9');
  const { place } = await import('../app/src/sculpt.js?v=9');
  const widest = (m) => Math.max(...Array.from({ length: m.pos.length / 3 }, (_, i) => Math.abs(m.pos[i * 3])));
  const none = { pos: new Float32Array(0) };
  assert.ok(widest(buildCone(none, none, false, 0.29, 0.66, [])) < 0.7);
  assert.ok(widest(buildCone(none, none, false, 0.29, 0.66, [[{ pos: new Float32Array([1.2, 0, 0.1]) }, place()]])) >= 1.2);
  const { buildCat } = await import('../app/src/cat.js?v=9');
  const kitten = await buildCat({ breed: '', age: 2, health: 3, c1: 2, fur: 2, stand: false }, 0.4);
  assert.ok(widest(kitten.cone) > 0.75, 'the kitten cone reaches past its ears');
  const { buildDog } = await import('../app/src/dog.js?v=9');
  const hound = await buildDog({ breed: 'Dachshund', age: 36, health: 3, c1: 2, fur: 2, stand: true }, 0.4);
  assert.ok(widest(hound.cone) > 1, 'the cone of a long-eared dog is wide enough for its ears');
}
