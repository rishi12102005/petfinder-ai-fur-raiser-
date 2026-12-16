import { buildAdoptionFeatureVector, predictLightGBM } from './inference.js';
import { readPhoto, scorePhoto } from './photo.js';
import {
  CARE_COSTS_MYR,
  allocateSponsorPool,
  applySimulatedPledge,
  computeCarePlan,
  formatMyr
} from './fundraising.js';
import { DEMO_PETS } from './demoPets.js';
import {
  MAX_COST_MYR,
  MAX_PLEDGE_MYR,
  MAX_POOL_MYR,
  MIN_PLEDGE_MYR,
  checkPledgeRateLimit,
  parseAmount,
  validateImageFile,
  validateProfileInput
} from './safeguards.js';

let adoptionModel = null;
let photoMeta = null;
let labels = null;
let photo = null; // { score, tips } for the current upload
let photoRequest = 0;
let previewUrl = null;
let plan = null;
let ledger = [];
const costs = { ...CARE_COSTS_MYR };
let rateState = { timestamps: [], lastPledgeAt: 0 };

const $ = (id) => document.getElementById(id);
const form = $('pet-form');
const photoInput = $('photo-input');
const analyzeBtn = $('analyze-btn');
const presetButtons = [$('preset-senior-dog'), $('preset-kitten-litter')];

async function fetchJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

async function loadModels() {
  const badge = $('model-status-badge');
  try {
    [adoptionModel, photoMeta, labels] = await Promise.all([
      fetchJson('./models/adoption_risk_model.json'),
      fetchJson('./models/photo_model.json'),
      fetchJson('./models/labels.json')
    ]);
    fillSelect(form.elements.State, labels.states, 'StateID', 'StateName');
    fillSelect(form.elements.Color1, labels.colors, 'ColorID', 'ColorName');
    fillSelect(form.elements.Color2, labels.colors, 'ColorID', 'ColorName', 'None');
    fillSelect(form.elements.Color3, labels.colors, 'ColorID', 'ColorName', 'None');
    fillBreeds();
  } catch (err) {
    console.error('Model loading failed:', err);
    adoptionModel = photoMeta = labels = null;
    badge.textContent = 'Model Unavailable: No Predictions Shown';
    badge.className = 'badge badge-warn';
    for (const b of presetButtons) b.disabled = true;
    return false;
  }
  badge.textContent = 'Trained Browser Models Loaded';
  badge.className = 'badge badge-ok';
  analyzeBtn.disabled = false;
  renderPool();
  return true;
}

function fillSelect(select, rows, idKey, nameKey, emptyLabel = null) {
  const options = rows.map((r) => new Option(r[nameKey], r[idKey]));
  if (emptyLabel) options.unshift(new Option(emptyLabel, 0));
  select.replaceChildren(...options);
}

function fillBreeds() {
  const type = Number(form.elements.Type.value);
  const breeds = labels.breeds
    .filter((b) => Number(b.Type) === type)
    .sort((a, b) => String(a.BreedName).localeCompare(String(b.BreedName)));
  fillSelect(form.elements.Breed1, breeds, 'BreedID', 'BreedName');
  fillSelect(form.elements.Breed2, breeds, 'BreedID', 'BreedName', 'None');
  selectByText(form.elements.Breed1, type === 1 ? 'Mixed Breed' : 'Domestic Short Hair');
}

function selectByText(select, text) {
  const match = [...select.options].find((o) => o.text.trim() === text);
  if (match) select.value = match.value;
}

function readFormProfile() {
  const fd = new FormData(form);
  const profile = Object.fromEntries(
    ['Name', 'Description', 'Age', 'Quantity', 'Fee', 'PhotoAmt', 'VideoAmt'].map((k) => [k, fd.get(k)])
  );
  for (const k of ['Type', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3', 'MaturitySize',
    'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State']) {
    profile[k] = Number(fd.get(k));
  }
  return profile;
}

function showError(el, msg) {
  el.classList.toggle('hidden', !msg);
  el.textContent = msg || '';
}

function clearPlan() {
  plan = null;
  for (const id of ['metric-risk', 'metric-paw', 'metric-goal']) $(id).textContent = '—';
  $('photo-tips-list').replaceChildren();
  $('milestones-list').replaceChildren(element('p', 'No campaign yet. Run the analysis in the rescuer view.', 'muted'));
  showError($('pledge-error'), '');
}

function runAnalysis() {
  if (!adoptionModel) return;
  clearPlan();
  const validation = validateProfileInput(readFormProfile());
  showError($('form-error'), validation.errors.join(' '));
  if (!validation.ok) return;

  const { profile } = validation;
  const longStayProb = predictLightGBM(adoptionModel, buildAdoptionFeatureVector(profile, adoptionModel));
  plan = computeCarePlan(profile, longStayProb, costs);
  renderPlan();
}

function renderPlan() {
  $('metric-risk').textContent = `${(plan.longStayProb * 100).toFixed(1)}% (${plan.urgencyTier})`;
  $('metric-paw').textContent = photo ? `${photo.score.toFixed(0)} / 100` : 'No Photo';
  $('metric-goal').textContent = formatMyr(plan.goalSen);
  const noTips = photo ? 'No photo problem detected.' : 'No photo analysed. Upload one to get tips.';
  const tips = photo?.tips.length ? photo.tips : [noTips];
  $('photo-tips-list').replaceChildren(...tips.map((t) => element('li', t)));
  $('milestones-list').replaceChildren(...plan.milestones.map(renderMilestone));
}

function element(tag, text, className = '') {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

function renderMilestone(m) {
  const row = element('div', '', 'milestone-item');
  const info = element('div', '');
  const bar = element('progress', '');
  bar.max = m.goalSen;
  bar.value = m.fundedSen;
  bar.setAttribute('aria-label', `${m.title} funding progress`);
  info.append(
    element('strong', m.title),
    element('p', m.reason),
    element('p', `${formatMyr(m.fundedSen)} of ${formatMyr(m.goalSen)} funded`),
    bar
  );

  const remainingSen = m.goalSen - m.fundedSen;
  const pledge = element('form', '', 'pledge-form');
  const amount = document.createElement('input');
  amount.type = 'number';
  amount.min = String(MIN_PLEDGE_MYR);
  amount.max = String(MAX_PLEDGE_MYR);
  amount.step = '0.01';
  amount.value = String(Math.max(MIN_PLEDGE_MYR, Math.min(20, Math.ceil(remainingSen / 100))));
  amount.setAttribute('aria-label', `Pledge amount in ringgit for ${m.title}`);
  const btn = element('button', remainingSen > 0 ? 'Simulate Pledge (RM)' : 'Fully Funded', 'btn-secondary');
  btn.type = 'submit';
  btn.disabled = amount.disabled = remainingSen <= 0;
  pledge.noValidate = true; // the safeguards module reports errors itself
  pledge.addEventListener('submit', (e) => {
    e.preventDefault();
    handlePledge(m.id, amount.value);
  });
  pledge.append(amount, btn);
  row.append(info, pledge);
  return row;
}

function handlePledge(milestoneId, amountMyr) {
  const guard = checkPledgeRateLimit(rateState, Date.now(), amountMyr);
  if (!guard.allowed) {
    showError($('pledge-error'), guard.reason);
    return;
  }
  const result = applySimulatedPledge(plan.milestones, ledger, {
    milestoneId,
    amountMyr,
    donorName: $('donor-name').value,
    sponsorMatch: $('sponsor-match').checked,
    recipientId: 'PETFINDER-SHELTER-DEMO',
    matchLimitSen: poolLeftSen()
  });
  showError($('pledge-error'), result.ok ? '' : result.error);
  if (!result.ok) return;
  rateState = guard.nextState;
  ledger = result.ledger;
  plan.milestones = result.milestones;
  for (const input of costInputs) input.disabled = true; // goals must not move under pledged money
  $('cost-note').textContent = 'Costs are locked because a pledge exists. Reload the page to start again.';
  renderPlan();
  renderLedger();
  renderPool();
}

function renderLedger() {
  $('ledger-list').replaceChildren(...ledger.map((e) => {
    const reduced = e.donorSen < e.requestedSen ? ` (reduced from ${formatMyr(e.requestedSen)}: goal reached)` : '';
    return element('div',
      `[SIMULATED] ${e.donorName} pledged ${formatMyr(e.donorSen)}${reduced} to ${e.milestoneTitle}` +
      ` + ${formatMyr(e.matchSen)} match - ${formatMyr(e.gatewayFeeSen)} gateway fee` +
      ` = ${formatMyr(e.netSen)} to ${e.recipientId}`,
      'ledger-entry');
  }));
}

function clearPhoto() {
  photo = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $('photo-preview').removeAttribute('src');
  $('photo-preview-wrap').classList.add('hidden');
}

async function handlePhoto() {
  const request = ++photoRequest; // a slower earlier upload must not overwrite a later one
  clearPhoto();
  clearPlan();
  const file = photoInput.files?.[0];
  if (!file) {
    showError($('form-error'), '');
    return;
  }
  let error = validateImageFile(file).error;
  let pixels = null;
  if (!error && photoMeta) {
    try {
      pixels = await readPhoto(file, photoMeta.size);
    } catch {
      error = 'This file could not be read as an image. Please try another photo.';
    }
    if (request !== photoRequest) return;
  }
  if (!error && pixels) {
    $('metric-paw').textContent = 'Scoring…';
    try {
      const result = await scorePhoto(pixels, photoMeta);
      if (request !== photoRequest) return;
      photo = result;
      previewUrl = URL.createObjectURL(file);
      $('photo-preview').src = previewUrl;
      $('photo-preview-wrap').classList.remove('hidden');
    } catch (err) {
      console.error('Photo scoring failed:', err);
      if (request !== photoRequest) return;
      $('metric-paw').textContent = '—';
      error = 'The photo model could not run in this browser. Please try again.';
    }
  }
  if (error) {
    photoInput.value = '';
    showError($('form-error'), error);
    return;
  }
  runAnalysis();
}

/** The pool left after the matches already given on pledges. */
function poolLeftSen() {
  const size = parseAmount($('pool-size').value, MAX_POOL_MYR) ?? 0;
  const matched = ledger.reduce((sum, e) => sum + e.matchSen, 0);
  return Math.max(0, Math.round(size * 100) - matched);
}

function renderPool() {
  if (!adoptionModel) return;
  const size = parseAmount($('pool-size').value, MAX_POOL_MYR);
  showError($('pool-error'), size === null ? `Pool size must be between 0 and ${MAX_POOL_MYR}.` : '');
  const pets = DEMO_PETS.map((pet) => {
    const longStayProb = predictLightGBM(adoptionModel, buildAdoptionFeatureVector(pet, adoptionModel));
    return { name: pet.Name, longStayProb, needSen: computeCarePlan(pet, longStayProb, costs).goalSen };
  });
  const { rows, leftSen } = allocateSponsorPool(pets, poolLeftSen());
  $('pool-rows').replaceChildren(...rows.map((r, i) => {
    const tr = document.createElement('tr');
    tr.append(...[
      i + 1, r.name, `${(r.longStayProb * 100).toFixed(1)}%`, formatMyr(r.needSen),
      r.netSen >= r.needSen ? `${formatMyr(r.netSen)} (covered)` : formatMyr(r.netSen)
    ].map((v) => element('td', String(v))));
    return tr;
  }));
  const covered = rows.filter((r) => r.netSen >= r.needSen).length;
  $('pool-summary').textContent =
    `${covered} of ${rows.length} pets fully covered. ${formatMyr(leftSen)} of the pool is unused.`;
}

const costInputs = [...document.querySelectorAll('[data-cost]')];
for (const input of costInputs) {
  input.value = String(costs[input.dataset.cost]);
  input.addEventListener('input', () => {
    const value = parseAmount(input.value, MAX_COST_MYR);
    showError($('cost-error'), value === null ? `Each cost must be between 0 and ${MAX_COST_MYR}.` : '');
    if (value === null) return;
    costs[input.dataset.cost] = value;
    runAnalysis();
    renderPool();
  });
}
$('pool-size').addEventListener('input', renderPool);

const viewButtons = [...document.querySelectorAll('[data-view]')];
for (const btn of viewButtons) {
  btn.addEventListener('click', () => {
    for (const other of viewButtons) {
      other.setAttribute('aria-pressed', String(other === btn));
      $(`view-${other.dataset.view}`).classList.toggle('hidden', other !== btn);
    }
  });
}

const PRESETS = {
  'preset-senior-dog': {
    breed: 'Mixed Breed',
    values: {
      Name: 'Max', Type: 1, Breed2: 0, Gender: 1, Color1: 2, Color2: 0, Color3: 0, Age: 84, Quantity: 1,
      MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 3, Fee: 0,
      PhotoAmt: 2, VideoAmt: 0,
      Description: 'Senior rescued dog with chronic leg injury needing urgent veterinary care and long-term food support.'
    }
  },
  'preset-kitten-litter': {
    breed: 'Domestic Short Hair',
    values: {
      Name: 'Mochi & Siblings', Type: 2, Breed2: 0, Gender: 3, Color1: 1, Color2: 7, Color3: 0, Age: 2, Quantity: 3,
      MaturitySize: 1, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1, Fee: 0,
      PhotoAmt: 3, VideoAmt: 0,
      Description: 'Three rescued kittens needing deworming, first vaccinations, and kitten formula.'
    }
  }
};

function applyPreset(id) {
  const { breed, values } = PRESETS[id];
  form.elements.Type.value = values.Type;
  fillBreeds();
  for (const [key, value] of Object.entries(values)) form.elements[key].value = String(value);
  selectByText(form.elements.Breed1, breed);
  selectByText(form.elements.State, 'Selangor');
  photoRequest++;
  photoInput.value = '';
  clearPhoto(); // a sample pet must not inherit the previous pet's photo
  runAnalysis();
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  runAnalysis();
});
form.addEventListener('input', (e) => {
  if (e.target !== photoInput) clearPlan(); // results no longer match the form
});
form.elements.Type.addEventListener('change', () => labels && fillBreeds());
photoInput.addEventListener('change', handlePhoto);
analyzeBtn.addEventListener('click', runAnalysis);
for (const btn of presetButtons) btn.addEventListener('click', () => applyPreset(btn.id));

loadModels().then((ok) => {
  if (ok) {
    selectByText(form.elements.State, 'Selangor');
    runAnalysis();
  }
});
