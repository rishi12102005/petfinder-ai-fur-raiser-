// Proof of care and signed links. Run: node tests/test_trust.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { addReceipt, careStatus, proofTotals, sampleReceiptSen } from '../app/src/proof.js';
import { campaignCode, canonical, checkCampaign, createKeys, signCampaign } from '../app/src/sign.js';

const food = { id: 'food_shelter', goalSen: 60000, fundedSen: 2970 };
const jab = { id: 'vaccination', goalSen: 6000, fundedSen: 6000 };

test('money is held until a receipt covers it', () => {
  assert.deepEqual(careStatus(jab), { fundedSen: 6000, releasedSen: 0, heldSen: 6000, stage: 'held' });
  assert.equal(careStatus(jab, 6000).stage, 'proven');
  assert.equal(careStatus({ ...jab, fundedSen: 0 }, 6000).stage, 'open');
});

test('a receipt never releases more than was funded or more than the need costs', () => {
  assert.equal(careStatus(food, 15000).releasedSen, 2970);
  assert.equal(addReceipt({}, jab, 999999).vaccination, 6000);
  const none = {};
  for (const bad of [0, -5, 1.5, NaN]) assert.equal(addReceipt(none, jab, bad), none);
});

test('held plus released always equals funded', () => {
  const receipts = addReceipt({}, food, sampleReceiptSen(food, 4));
  assert.equal(sampleReceiptSen(food, 4), 15000);
  assert.equal(sampleReceiptSen(jab), 6000);
  const totals = proofTotals([food, jab], receipts);
  assert.equal(totals.heldSen + totals.releasedSen, totals.fundedSen);
  assert.equal(totals.releasedSen, 2970);
});

const campaign = { v: 2, Name: 'Max', Age: 84, costs: { foodDogMonth: 150, seriousInjury: 600 } };

test('an untouched link is intact, whatever the key order', async () => {
  const signed = await signCampaign(campaign, await createKeys());
  const reordered = JSON.parse(JSON.stringify({ signature: signed.signature, costs: { seriousInjury: 600, foodDogMonth: 150 }, Age: 84, key: signed.key, Name: 'Max', v: 2 }));
  for (const link of [signed, reordered]) assert.equal((await checkCampaign(link)).status, 'intact');
  assert.equal(canonical({ b: 1, a: [2, { d: 3, c: 4 }] }), '{"a":[2,{"c":4,"d":3}],"b":1}');
});

test('every edit, a missing signature and a broken one are reported', async () => {
  const signed = await signCampaign(campaign, await createKeys());
  const edits = [{ Name: 'Maxi' }, { Age: 12 }, { costs: { foodDogMonth: 900, seriousInjury: 600 } }, { extra: 1 },
    { signature: signed.signature.slice(0, -4) + 'AAAA' }, { signature: '!!' }, { signature: undefined }, { key: 'AAAA' }];
  for (const edit of edits) assert.equal((await checkCampaign({ ...signed, ...edit })).status, 'changed', JSON.stringify(edit));
  assert.equal((await checkCampaign(campaign)).status, 'unsigned');
});

test('a re-signed edit passes the signature but shows a different code', async () => {
  const honest = await signCampaign(campaign, await createKeys());
  const forged = await signCampaign({ ...campaign, costs: { foodDogMonth: 900 } }, await createKeys());
  const [a, b] = [await checkCampaign(honest), await checkCampaign(forged)];
  assert.equal(b.status, 'intact'); // not caught by the signature: only the code differs
  assert.notEqual(a.code, b.code);
  assert.match(a.code, /^[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$/);
  assert.equal(await campaignCode(honest.key), a.code);
});
