"""Replay all 1,825 simulated RM 1,500 sponsor pools directly through the app's exact JS
care-plan & allocation functions (app/src/fundraising.js, read-only!) comparing:
  - Shipped Profile (0.694) vs Shipped Closer (0.7192) vs NextGen 52MB 0-Leak vs
    NextGen Offline 0-Leak Fusion (0.7258) vs NextGen Live Returning-Rescuer (0.7681)
  - Policies: risk, balanced, efficiency, protected (litter protection), AND
    protected_medical_15pct (15% ring-fenced for serious-injury cases + litter protection on 85%)!
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from verify_run import DATA, ROOT, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'nextgen_unified'


def main():
    df = development_rows().reset_index(drop=True)
    y = (df.AdoptionSpeed >= 3).to_numpy(dtype=int)
    oof = np.load(DEST / 'oof.npz')
    np.testing.assert_array_equal(oof['pet'], df.PetID.to_numpy(str))

    rng = np.random.default_rng(42)
    pools = []
    for _, v in GroupKFold(5).split(df, y, df.RescuerID):
        pools.extend([a.tolist() for a in np.array_split(rng.permutation(v), round(len(v) / 7))])

    profiles = df[['Type', 'Quantity', 'Health', 'Vaccinated', 'Dewormed', 'Sterilized']].to_dict(orient='records')
    models = {
        'shipped_profile': oof['shipped_profile'].tolist(),
        'shipped_closer': oof['shipped_closer'].tolist(),
        'nextgen_0leak_browser_52mb': oof['nextgen_0leak_browser_52mb'].tolist(),
        'nextgen_0leak_offline_fusion': oof['nextgen_0leak_offline_fusion'].tolist(),
        'nextgen_live_browser_52mb': oof['nextgen_live_browser_52mb'].tolist(),
        'nextgen_live_offline_fusion': oof['nextgen_live_offline_fusion'].tolist(),
    }

    js_script = """
    import fs from 'node:fs';
    import { computeCarePlan, allocateSponsorPool, PAYOUT_FEE_SEN } from './app/src/fundraising.js';
    const { pools, profiles, models, y } = JSON.parse(fs.readFileSync(0, 'utf8'));
    const goalScores = models.shipped_profile; // fixed profile costs so policies compare ranking cleanly
    const out = {};

    function allocateProtectedMedical(pets, totalSen, medFrac = 0.15) {
      const medBudget = Math.floor(totalSen * medFrac);
      const serious = pets.filter(p => p.Health === 3 && p.needSen > 0);
      const paidByIdx = new Map();
      let medUsed = 0;
      if (serious.length && medBudget > PAYOUT_FEE_SEN) {
        const medAlloc = allocateSponsorPool(serious, medBudget, 'risk');
        for (const r of medAlloc.rows) {
          paidByIdx.set(r.i, (paidByIdx.get(r.i) || 0) + r.netSen);
        }
        medUsed = medBudget - medAlloc.leftSen;
      }
      const remainingPool = totalSen - medUsed;
      const remPets = pets.map(p => ({ ...p, needSen: Math.max(0, p.needSen - (paidByIdx.get(p.i) || 0)) }));
      const mainAlloc = allocateSponsorPool(remPets, remainingPool, 'protected');
      const rows = mainAlloc.rows.map(r => {
        const extra = paidByIdx.get(r.i) || 0;
        return { ...r, needSen: r.needSen + extra, netSen: r.netSen + extra };
      });
      return { rows, leftSen: mainAlloc.leftSen };
    }

    for (const [mName, risk] of Object.entries(models)) {
      const pets = profiles.map((p, i) => ({
        i, Quantity: p.Quantity, Health: p.Health, longStayProb: risk[i],
        needSen: computeCarePlan(p, goalScores[i]).goalSen, many: p.Quantity > 1, serious: p.Health === 3
      }));
      out[mName] = {};
      for (const policy of ['risk', 'balanced', 'efficiency', 'protected', 'protected_medical_15pct']) {
        let net = 0, longNet = 0, covered = 0, longCovered = 0, litNeed = 0, litGot = 0, medNeed = 0, medGot = 0;
        for (const ids of pools) {
          const subset = ids.map(i => pets[i]);
          const alloc = policy === 'protected_medical_15pct'
            ? allocateProtectedMedical(subset, 150000, 0.15)
            : allocateSponsorPool(subset, 150000, policy);
          for (const r of alloc.rows) {
            net += r.netSen;
            longNet += y[r.i] * r.netSen;
            const full = r.netSen >= r.needSen && r.needSen > 0 ? 1 : 0;
            covered += full;
            longCovered += full * y[r.i];
            if (r.many) { litNeed += r.needSen; litGot += r.netSen; }
            if (r.serious) { medNeed += r.needSen; medGot += r.netSen; }
          }
        }
        out[mName][policy] = {
          long_share_pct: Number((100 * longNet / net).toFixed(2)),
          covered,
          long_covered: longCovered,
          litter_funded_pct: Number((100 * litGot / litNeed).toFixed(2)),
          serious_med_funded_pct: Number((100 * medGot / medNeed).toFixed(2)),
        };
      }
    }
    console.log(JSON.stringify(out));
    """

    proc = subprocess.run(
        ['node', '--input-type=module', '-e', js_script],
        input=json.dumps(dict(pools=pools, profiles=profiles, models=models, y=y.tolist())),
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    report = json.loads(proc.stdout)
    (DEST / 'sponsor_replay.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    print('=== 1,825-POOL RM 1,500 SPONSOR UPGRADE REPLAY (FIXED PROFILE COSTS) ===')
    for m_name, pols in report.items():
        r = pols['risk']
        p = pols['protected']
        pm = pols['protected_medical_15pct']
        b = pols['balanced']
        print(
            f"{m_name:30s} | Risk: {r['long_share_pct']:5.2f}% ({r['long_covered']:,} long, lit {r['litter_funded_pct']:4.1f}%, med {r['serious_med_funded_pct']:4.1f}%)"
            f" | Prot: {p['long_share_pct']:5.2f}% ({p['long_covered']:,}, lit {p['litter_funded_pct']:4.1f}%)"
            f" | Prot+Med15%: {pm['long_share_pct']:5.2f}% ({pm['long_covered']:,}, lit {pm['litter_funded_pct']:4.1f}%, med {pm['serious_med_funded_pct']:4.1f}%)"
            f" | Bal: {b['long_share_pct']:5.2f}% ({b['long_covered']:,})"
        )


if __name__ == '__main__':
    main()
