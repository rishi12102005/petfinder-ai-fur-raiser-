import assert from 'node:assert/strict';
import { allocateSponsorPool } from '../app/src/fundraising.js';
let fallback = 0;
for (let i=0; i<300; i++) {
  const pets = Array.from({length:7}, (_,n)=>({id:n,Quantity:n%3===0?3:1,
    needSen:(i*1027+n*8009)%75000,longStayProb:((i+n*37)%101)/100}));
  const pool = i*600;
  const base = allocateSponsorPool(pets,pool,'risk');
  const safe = allocateSponsorPool(pets,pool,'protected');
  if(safe.fallback) fallback++;
  assert.equal(safe.rows.reduce((s,r)=>s+r.grantSen,0)+safe.leftSen,pool);
  for(const r of safe.rows) {
    assert(r.netSen<=r.needSen);
    if(r.Quantity>1) assert(r.netSen>=base.rows.find(p=>p.id===r.id).netSen);
  }
}
assert(fallback>0 && fallback<300);
console.log('300 litter protection cases passed',fallback);
