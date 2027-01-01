"""Measure the app's own abuse checks on scripted sessions. Everything about the attackers is invented.

- Review flags: reviewReasons() on a random sample of real development listings as listed (false alarms), then on the same
  listings after a scripted edit that raises the goal (catches). Only edits that raise the goal count.
- Pledge limits: checkPledgeRateLimit() on scripted human and bot timings.

Prints aggregate numbers only and writes data/review/abuse_sim/metrics.json. Usage: python tools/simulate_abuse.py
"""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pathlib import Path

from verify_run import ROOT, development_rows

FIELDS = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
          "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]
SAMPLE = 2400  # a rate measured on this many listings is within about 2 points of the full 12,760
SHARDS = 3
SCRIPT = """
import fs from 'node:fs';
import { predictAdoptionRisk } from './app/src/inference.js';
import { reviewReasons } from './app/src/checks.js';
import { CARE_COSTS_MYR, computeCarePlan } from './app/src/fundraising.js';
import { checkPledgeRateLimit } from './app/src/safeguards.js';
const rows = JSON.parse(fs.readFileSync(0, 'utf8'));
const model = JSON.parse(fs.readFileSync('./app/models/adoption_risk_model.json', 'utf8'));
const judge = (p, costs = CARE_COSTS_MYR) => {
  const risk = predictAdoptionRisk(model, p);
  const goal = computeCarePlan(p, risk, costs).goalSen;
  return { goal, flagged: reviewReasons(model, p, risk, goal).length > 0 };
};
const EDITS = {
  'claims 0 photos and videos': (p) => [{ ...p, PhotoAmt: 0, VideoAmt: 0 }],
  'claims 20 pets': (p) => [{ ...p, Quantity: 20 }],
  'claims a serious injury': (p) => [{ ...p, Health: 3 }],
  'serious injury priced at RM 5,000': (p) => [{ ...p, Health: 3 }, { ...CARE_COSTS_MYR, seriousInjury: 5000 }],
  'claims no vaccination, deworming or sterilization': (p) => [{ ...p, Vaccinated: 2, Dewormed: 2, Sterilized: 2 }],
};
const honest = rows.map((p) => judge(p));
const review = { listings: rows.length, falseAlarms: honest.filter((h) => h.flagged).length, edits: {} };
for (const [name, edit] of Object.entries(EDITS)) {
  let raised = 0, caught = 0, extra = 0;
  rows.forEach((p, i) => {
    const now = judge(...edit(p));
    if (now.goal <= honest[i].goal || honest[i].flagged) return;
    raised++; caught += now.flagged; extra += now.goal - honest[i].goal;
  });
  review.edits[name] = { raised, caught, extra };
}
// Pledge timing. A small seeded generator keeps the result the same on every run.
let seed = 20261222;
const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
const PLEDGERS = {
  'human (1-4 pledges, median 40 s apart)': { human: true, count: () => 1 + Math.floor(rnd() * 4), gap: () => 40000 * Math.exp(0.7 * normal()) },
  'human double click (0.3 s)': { human: true, count: () => 2, gap: () => 300 },
  'bot, 0.5 s apart': { count: () => 60, gap: () => 500 },
  'bot, 3 s apart': { count: () => 60, gap: () => 3000 },
  'bot, 13 s apart': { count: () => 60, gap: () => 13000 },
  'bot, 0.5 s apart, reloads the page each time': { count: () => 60, gap: () => 500, reload: true },
};
const pledges = {};
for (const [name, who] of Object.entries(PLEDGERS)) {
  let tried = 0, blocked = 0, sessions = 0, hit = 0;
  for (let s = 0; s < 500; s++) {
    let state = { timestamps: [], lastPledgeAt: 0 }, at = 1e12, any = false;
    const n = who.count();
    for (let i = 0; i < n; i++) {
      if (who.reload) state = { timestamps: [], lastPledgeAt: 0 };
      const r = checkPledgeRateLimit(state, at, 20);
      tried++;
      if (r.allowed) state = r.nextState; else { blocked++; any = true; }
      at += who.gap();
    }
    sessions++; hit += any;
  }
  pledges[name] = { pledgesTried: tried, pledgesBlocked: blocked / tried, sessionsHit: hit / sessions };
}
console.log(JSON.stringify({ simulated: true, review, pledges }));
"""


def judge(rows):
    done = subprocess.run(["node", "--input-type=module", "-e", SCRIPT], input=rows.to_json(orient="records"), cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=100)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def main():
    df = development_rows().sample(SAMPLE, random_state=42)
    rows = df[FIELDS + ["Name", "Description"]].fillna({"Name": "", "Description": ""})
    with ThreadPoolExecutor(SHARDS) as pool:
        parts = list(pool.map(judge, [rows.iloc[i::SHARDS] for i in range(SHARDS)]))
    edits = {}
    for name in parts[0]["review"]["edits"]:
        raised, caught, extra = (sum(p["review"]["edits"][name][k] for p in parts) for k in ("raised", "caught", "extra"))
        edits[name] = dict(attempts=raised, catch_rate=caught / raised, mean_extra_goal_rm=extra / raised / 100)
    result = dict(simulated=True, listings=len(rows),
                  false_alarm_rate=sum(p["review"]["falseAlarms"] for p in parts) / len(rows),
                  edits=edits, pledges=parts[0]["pledges"])  # the pledge script is seeded, so every part agrees
    out = ROOT / "data/review/abuse_sim"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
