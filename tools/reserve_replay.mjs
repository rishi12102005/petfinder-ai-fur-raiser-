import fs from 'node:fs';
import assert from 'node:assert/strict';
import { allocateSponsorPool, computeCarePlan, backupFoodSen } from '../app/src/fundraising.js';

const {pools, profiles, risks, y} = JSON.parse(fs.readFileSync(0, 'utf8'));
const pets = profiles.map((p,i) => ({
  i, longStayProb: risks[i], needSen: computeCarePlan(p, risks[i]).goalSen,
  extra: backupFoodSen(p, risks[i])
}));
for (const fraction of [0, .05, .10, .20]) {
  const stats = {fraction, plans:0, litterPlans:0, noPhotoPlans:0, longPlans:0,
    extraMonths:0, needed:0, reserveSen:0, totalSpentSen:0};
  for (const ids of pools) {
    const pool = ids.map(i => pets[i]);
    const budget = 150000;
    // Only extend fully funded plans. Release unused reserve back to the pool.
    const initial = allocateSponsorPool(pool, budget*(1-fraction));
    let spent = 0;
    const extraIds = new Set();
    for (const p of initial.rows) {
      if (p.extra && p.netSen === p.needSen && spent+p.extra <= budget*fraction) {
        extraIds.add(p.i);
        spent += p.extra;
      }
    }
    const final = allocateSponsorPool(pool, budget-spent);
    assert.equal(final.rows.reduce((s,p)=>s+p.grantSen, spent+final.leftSen), budget);
    stats.reserveSen += spent;
    stats.totalSpentSen += budget-final.leftSen;
    for (const p of final.rows) {
      if (extraIds.has(p.i)) {
        assert.equal(p.netSen, p.needSen);
        stats.extraMonths++;
        stats.needed += Number(y[p.i]);
      }
      if (p.netSen === p.needSen) {
        stats.plans++;
        stats.longPlans += Number(y[p.i]);
        stats.litterPlans += Number(profiles[p.i].Quantity > 1);
        stats.noPhotoPlans += Number(!profiles[p.i].PhotoAmt);
      }
    }
  }
  console.log(JSON.stringify(stats));
}
