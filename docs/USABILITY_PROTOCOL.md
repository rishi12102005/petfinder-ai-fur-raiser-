# AI Fur-Raiser usability and impact pilot

This protocol is ready for a consent-based pilot with at least five rescuers and
five potential donors (ideally 3–5 rescuers and 8–12 potential supporters for
formative discovery). **Current status: deferred / 0 participants recruited and
no responses collected.** Do not treat the demo's simulated pledges as real gifts.

## Session

Ask each participant to use their own device or a provided browser. Explain
that the tool is a research demo, saves draft data locally, sends no photo to a
server, and takes no payment. Do not collect real pet contact information or
payment details. Record consent to observe and to quote anonymous feedback.

### Rescuer tasks

1. Start with a fresh pet profile, enter a genuine but non-identifying case,
   and explain what the risk estimate means.
2. Edit food and clinic costs to local quotes; explain the care goal and which
   values are assumptions.
3. Review or replace a photo and understand the optional model download.
4. Generate the donor-facing care plan and identify how to correct a mistake.

### Donor tasks

1. Open a shared campaign and identify whether the pet and rescuer are verified.
2. Choose a milestone and make a simulated RM 20 pledge; explain fees, matching,
   and whether money actually moved.
3. Read the receipt and locate the remaining care need.

### Blind supporter relevance & simulation-clarity check

For optional campaign-discovery evaluation (adapted from the local CareMatch
rating instrument), show randomized fictional or partner-authorized campaigns
without displaying model risk scores or ranking reasons. Ask each consenting
participant to state broad interests (`dogs`, `cats`, `medical care`,
`preventive care`, `litters`) and rate each campaign blindly:

- **Relevance scale:** `0` Not relevant · `1` Slightly relevant · `2` Somewhat relevant · `3` Very relevant · `Skip / not enough information`
- **Simulation-clarity checks (Yes / No):**
  1. Could you tell which campaigns and portraits were fictional / demo illustrations?
  2. Could you tell whether any real money would be taken or transferred?
- Keep development and held-out participants strictly separate before tuning any
  discovery weights; compare `nDCG@3` and top-1 relevance against chronological
  and random baselines using participant-level bootstrap intervals.

## Measurements

For each task record completion without help, completion time, number of
misunderstandings, and any accessibility or language obstacle. Afterward ask
participants to rate clarity and trust on a 1–5 scale and give one concrete
change they would want. Record device/browser and language, without names.

## Acceptance and response

Fix any issue where a participant believes a simulated pledge charged them or
that a pet is verified. Prioritize tasks completed without help by fewer than
8 of 10 participants, then repeat those tasks with new participants. Report
counts and verbatim anonymous quotes only with consent. No conversion or
adoption-impact claim is supported by this pilot; those need a live deployment
and a separate ethical evaluation.
