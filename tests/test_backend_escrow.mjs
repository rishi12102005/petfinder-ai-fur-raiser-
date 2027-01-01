import test from 'node:test';
import assert from 'node:assert/strict';
import {
	buildBillplzSignatureSource,
	classifyTwoStageTriage,
	computeGatewayFeeSen,
	computeMedicalRingFenceBudget,
	createEscrowRouter,
	hmacSha256Hex,
	isValidMalaysianNgoReg,
	redactMalaysianPii,
	transitionEscrowState,
	verifyBillplzWebhook
} from '../reference-backend/cloudflare-worker.js';

function createMockDb() {
	const ngos = new Map([
		['NGO-SPCA-SEL', { ngo_id: 'NGO-SPCA-SEL', legal_name: 'SPCA Selangor', ros_reg_no: 'PPM-001-10-01011961', state_code: 41326, verification_status: 'verified', verified_at: '2026-12-20T00:00:00Z' }],
		['NGO-UNVERIFIED', { ngo_id: 'NGO-UNVERIFIED', legal_name: 'Unchecked Group', ros_reg_no: 'PPM-999-10-01012026', state_code: 41326, verification_status: 'pending', verified_at: null }]
	]);
	const campaigns = new Map([
		['CMP-MAX-1', { campaign_id: 'CMP-MAX-1', ngo_id: 'NGO-SPCA-SEL', goal_sen: 120000, funded_sen: 0, released_sen: 0, status: 'open', requires_human_review: 1, reviewer_approved: 0 }],
		['CMP-UNVER', { campaign_id: 'CMP-UNVER', ngo_id: 'NGO-UNVERIFIED', goal_sen: 50000, funded_sen: 0, released_sen: 0, status: 'open', requires_human_review: 0, reviewer_approved: 0 }]
	]);
	const pledges = new Map();
	const telemetry = new Map();
	const day7 = [];
	const photoCtr = [];

	return {
		campaigns,
		pledges,
		telemetry,
		day7,
		photoCtr,
		prepare(sql) {
			return {
				bind(...args) {
					return {
						async first() {
							if (sql.includes('FROM verified_ngos WHERE ngo_id')) return ngos.get(args[0]) ?? null;
							if (sql.includes('FROM escrow_pledges WHERE billplz_bill_id')) {
								return [...pledges.values()].find((p) => p.billplz_bill_id === args[0]) ?? null;
							}
							if (sql.includes('FROM escrow_pledges WHERE pledge_id')) return pledges.get(args[0]) ?? null;
							if (sql.includes('FROM campaigns c JOIN verified_ngos n')) {
								const c = campaigns.get(args[0]);
								if (!c) return null;
								const n = ngos.get(c.ngo_id);
								return { ...c, verification_status: n?.verification_status ?? 'pending' };
							}
							if (sql.includes('SELECT requires_human_review')) return campaigns.get(args[0]) ?? null;
							return null;
						},
						async run() {
							if (sql.includes('INSERT INTO escrow_pledges')) {
								const [pledge_id, campaign_id, milestone_id, billplz_bill_id, donor_display_name, payment_method, gross_sen, gateway_fee_sen, net_sen] = args;
								pledges.set(pledge_id, { pledge_id, campaign_id, milestone_id, billplz_bill_id, donor_display_name, payment_method, gross_sen, gateway_fee_sen, net_sen, escrow_state: 'held' });
							} else if (sql.includes('SET funded_sen = funded_sen +')) {
								campaigns.get(args[1]).funded_sen += args[0];
							} else if (sql.includes('SET escrow_state =')) {
								const p = pledges.get(args[2]);
								p.escrow_state = args[0];
								p.updated_at = args[1];
							} else if (sql.includes('SET released_sen = released_sen +')) {
								campaigns.get(args[1]).released_sen += args[0];
							} else if (sql.includes('INSERT INTO listing_telemetry')) {
								telemetry.set(args[0], { listing_id: args[0], temperament_tag: args[8], triage_stage: args[11], day21_kitten_flag: args[12] });
							} else if (sql.includes('INSERT INTO day7_engagement_snapshots')) {
								day7.push({ snapshot_id: args[0], listing_id: args[1], views_7d: args[4], unique_visitors_7d: args[5] });
							} else if (sql.includes('INSERT INTO photo_ctr_logs')) {
								photoCtr.push({ log_id: args[0], listing_id: args[1], feed_position: args[3], impressions: args[4], clicks: args[5] });
							}
							return { success: true };
						}
					};
				}
			};
		}
	};
}

test('Billplz X-Signature verification accepts authentic signatures and rejects tampering', async () => {
	const secret = 'test-x-sig-key-2026';
	const payload = {
		id: 'bill_abc123',
		paid: 'true',
		paid_amount: '2000',
		payment_method: 'wallet',
		reference_1: 'CMP-MAX-1',
		reference_2: 'food_shelter',
		name: 'Aiman'
	};
	const src = buildBillplzSignatureSource(payload);
	const sig = await hmacSha256Hex(secret, src);
	assert.equal(await verifyBillplzWebhook({ ...payload, x_signature: sig }, secret), true);
	assert.equal(await verifyBillplzWebhook({ ...payload, paid_amount: '9999', x_signature: sig }, secret), false);
	assert.equal(await verifyBillplzWebhook({ ...payload, x_signature: '0'.repeat(64) }, secret), false);
});

test('Gateway fee calculation matches published Billplz MYR rates', () => {
	assert.equal(computeGatewayFeeSen(2000, 'wallet'), 30); // 1.5% of RM 20 = RM 0.30
	assert.equal(computeGatewayFeeSen(2000, 'fpx'), 125);   // RM 1.25 flat
	assert.equal(computeGatewayFeeSen(2000, 'card'), 36);   // 1.8% of RM 20 = RM 0.36
});

test('PDPA PII redaction removes phones, MyKad IC numbers, emails, and links', () => {
	const raw = 'Call +6012-3456789 or 0198887766, IC 950101-14-5678, email test@shelter.my https://pay.me/x';
	const clean = redactMalaysianPii(raw);
	assert.doesNotMatch(clean, /3456789|8887766|950101|test@shelter|pay\.me/);
});

test('Malaysian NGO ROS/SSM registration validator works on real patterns', () => {
	assert.equal(isValidMalaysianNgoReg('PPM-001-10-01011961'), true);
	assert.equal(isValidMalaysianNgoReg('201801012345'), true);
	assert.equal(isValidMalaysianNgoReg('random-personal-name'), false);
});

test('Escrow state machine prevents double-release and enforces flagged campaign review', () => {
	const p0 = { pledge_id: 'P1', escrow_state: 'held' };
	// Cannot jump directly from held -> released
	assert.equal(transitionEscrowState(p0, 'released', { receiptUploaded: true }).ok, false);
	// Upload receipt
	const p1 = transitionEscrowState(p0, 'receipt_uploaded');
	assert.equal(p1.ok, true);
	// Reviewer approves
	const p2 = transitionEscrowState(p1.pledge, 'reviewer_approved');
	assert.equal(p2.ok, true);
	// Flagged campaign without approval cannot release
	assert.equal(transitionEscrowState(p2.pledge, 'released', { receiptUploaded: true, campaignRequiresReview: true, campaignReviewerApproved: false }).ok, false);
	// Approved flagged campaign with receipt releases cleanly
	const p3 = transitionEscrowState(p2.pledge, 'released', { receiptUploaded: true, campaignRequiresReview: true, campaignReviewerApproved: true });
	assert.equal(p3.ok, true);
	// Double release is blocked
	assert.equal(transitionEscrowState(p3.pledge, 'released', { receiptUploaded: true, campaignRequiresReview: true, campaignReviewerApproved: true }).ok, false);
});

test('Worker webhook ingestion is idempotent, verifies NGO status, and enforces reviewer auth', async () => {
	const router = createEscrowRouter();
	const DB = createMockDb();
	const env = { DB, BILLPLZ_X_SIGNATURE_KEY: 'secret-key', REVIEWER_API_TOKEN: 'rev-tok-123' };

	const payload = {
		id: 'bill_001',
		paid: 'true',
		paid_amount: '5000',
		payment_method: 'wallet',
		reference_1: 'CMP-MAX-1',
		reference_2: 'food_shelter',
		name: 'Siti 012-3456789'
	};
	payload.x_signature = await hmacSha256Hex(env.BILLPLZ_X_SIGNATURE_KEY, buildBillplzSignatureSource(payload));

	// First webhook succeeds and holds net RM 49.25 (5000 - 75 fee)
	const r1 = await router.fetch(new Request('https://escrow.example/api/webhooks/billplz', {
		method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload)
	}), env);
	assert.equal(r1.status, 201);
	const b1 = await r1.json();
	assert.equal(b1.net_sen, 4925);
	assert.equal(DB.campaigns.get('CMP-MAX-1').funded_sen, 4925);
	assert.doesNotMatch(DB.pledges.get('PLG-bill_001').donor_display_name, /012-3456789/);

	// Replay of identical webhook is idempotent (no double-credit!)
	const r2 = await router.fetch(new Request('https://escrow.example/api/webhooks/billplz', {
		method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload)
	}), env);
	assert.equal(r2.status, 200);
	assert.equal((await r2.json()).idempotent, true);
	assert.equal(DB.campaigns.get('CMP-MAX-1').funded_sen, 4925);

	// Unverified NGO campaign is rejected (403)
	const badNgo = { ...payload, id: 'bill_002', reference_1: 'CMP-UNVER' };
	delete badNgo.x_signature;
	badNgo.x_signature = await hmacSha256Hex(env.BILLPLZ_X_SIGNATURE_KEY, buildBillplzSignatureSource(badNgo));
	const r3 = await router.fetch(new Request('https://escrow.example/api/webhooks/billplz', {
		method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(badNgo)
	}), env);
	assert.equal(r3.status, 403);

	// Reviewer endpoint rejects missing auth (401)
	const r4 = await router.fetch(new Request('https://escrow.example/api/reviewer/transition', {
		method: 'POST', headers: { 'content-type': 'application/json' },
		body: JSON.stringify({ pledge_id: 'PLG-bill_001', next_state: 'receipt_uploaded' })
	}), env);
	assert.equal(r4.status, 401);

	// Authenticated reviewer advances held -> receipt_uploaded -> reviewer_approved -> released
	const step = (next_state, receipt_uploaded = false) => router.fetch(
		new Request('https://escrow.example/api/reviewer/transition', {
			method: 'POST',
			headers: { 'content-type': 'application/json', authorization: 'Bearer rev-tok-123' },
			body: JSON.stringify({ pledge_id: 'PLG-bill_001', next_state, receipt_uploaded })
		}),
		env
	);
	assert.equal((await step('receipt_uploaded')).status, 200);
	assert.equal((await step('reviewer_approved')).status, 200);
	// Blocked while campaign.reviewer_approved is 0
	assert.equal((await step('released', true)).status, 409);
	DB.campaigns.get('CMP-MAX-1').reviewer_approved = 1;
	assert.equal((await step('released', true)).status, 200);
	assert.equal(DB.campaigns.get('CMP-MAX-1').released_sen, 4925);
});

test('Medical 15% ring-fence budget split preserves exact integer sen totals', () => {
	const split = computeMedicalRingFenceBudget(150000, 0.15);
	assert.equal(split.medicalSen, 22500);
	assert.equal(split.generalSen, 127500);
	assert.equal(split.medicalSen + split.generalSen, 150000);
});

test('Quarterly recalibration audit endpoint verifies auth and ECE bounds', async () => {
	const router = createEscrowRouter();
	const DB = createMockDb();
	const env = { DB, REVIEWER_API_TOKEN: 'rev-tok-123' };
	const unauth = await router.fetch(new Request('https://escrow.example/api/admin/recalibration-audit', {
		method: 'POST', headers: { 'content-type': 'application/json' },
		body: JSON.stringify({ selected_metrics: { ece_10: 0.012 }, healthy: true })
	}), env);
	assert.equal(unauth.status, 401);
	const ok = await router.fetch(new Request('https://escrow.example/api/admin/recalibration-audit', {
		method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer rev-tok-123' },
		body: JSON.stringify({ model_version: 'v1', selected_metrics: { ece_10: 0.012 }, healthy: true, alerts: [] })
	}), env);
	assert.equal(ok.status, 201);
	const body = await ok.json();
	assert.equal(body.healthy, true);
	assert.equal(body.ece, 0.012);
});

test('Two-stage triage router classifies high-conf vs Day-7 borderline and Day-21 kitten flag', () => {
	const hi = classifyTwoStageTriage(0.82, { species: 1, ageMonths: 60, quantity: 1 });
	assert.equal(hi.triage_stage, 'stage1_high_conf');
	assert.equal(hi.action, 'immediate_priority_support');
	assert.equal(hi.day21_kitten_flag, false);

	const kitten = classifyTwoStageTriage(0.38, { species: 2, ageMonths: 3, quantity: 1 });
	assert.equal(kitten.triage_stage, 'stage2_day7_recheck');
	assert.equal(kitten.day21_kitten_flag, true);

	const fast = classifyTwoStageTriage(0.18, { species: 2, ageMonths: 2, quantity: 1 });
	assert.equal(fast.triage_stage, 'stage1_high_conf');
	assert.equal(fast.day21_kitten_flag, false);
});

test('Track 2 telemetry endpoints enforce auth, PDPA scrubbing, and strict count validation', async () => {
	const router = createEscrowRouter();
	const DB = createMockDb();
	const env = { DB, REVIEWER_API_TOKEN: 'rev-tok-123' };
	const authHeaders = { 'content-type': 'application/json', authorization: 'Bearer rev-tok-123' };

	// Unauthenticated telemetry rejected (401)
	const u = await router.fetch(new Request('https://escrow.example/api/telemetry/day0', {
		method: 'POST', headers: { 'content-type': 'application/json' },
		body: JSON.stringify({ listing_id: 'L1', ngo_id: 'NGO-SPCA-SEL', species: 2, age_months: 3, quantity: 1, frozen_day0_prob: 0.41 })
	}), env);
	assert.equal(u.status, 401);

	// Day-0 telemetry stores PDPA-scrubbed temperament & sets Day-21 kitten flag
	const d0 = await router.fetch(new Request('https://escrow.example/api/telemetry/day0', {
		method: 'POST', headers: authHeaders,
		body: JSON.stringify({
			listing_id: 'L1', ngo_id: 'NGO-SPCA-SEL', species: 2, age_months: 3, quantity: 1,
			frozen_day0_prob: 0.41, intake_type: 'stray', weight_kg: 1.3, temperament_tag: 'shy call 012-3456789'
		})
	}), env);
	assert.equal(d0.status, 201);
	const d0Body = await d0.json();
	assert.equal(d0Body.triage_stage, 'stage2_day7_recheck');
	assert.equal(d0Body.day21_kitten_flag, true);
	assert.doesNotMatch(DB.telemetry.get('L1').temperament_tag, /3456789/);

	// Day-7 rejects unique_visitors > views (400), accepts valid counts (201)
	const badD7 = await router.fetch(new Request('https://escrow.example/api/telemetry/day7', {
		method: 'POST', headers: authHeaders,
		body: JSON.stringify({ listing_id: 'L1', impressions_7d: 100, views_7d: 10, unique_visitors_7d: 15, inquiries_7d: 1, replies_7d: 1 })
	}), env);
	assert.equal(badD7.status, 400);
	const okD7 = await router.fetch(new Request('https://escrow.example/api/telemetry/day7', {
		method: 'POST', headers: authHeaders,
		body: JSON.stringify({ listing_id: 'L1', impressions_7d: 100, views_7d: 25, unique_visitors_7d: 18, inquiries_7d: 2, replies_7d: 2, median_reply_hours: 3.5 })
	}), env);
	assert.equal(okD7.status, 201);
	assert.equal(DB.day7.length, 1);

	// Photo CTR rejects clicks > impressions or position < 1 (400), accepts valid log (201)
	const badCtr = await router.fetch(new Request('https://escrow.example/api/telemetry/photo-ctr', {
		method: 'POST', headers: authHeaders,
		body: JSON.stringify({ listing_id: 'L1', photo_id: 'P1', feed_position: 1, impressions: 50, clicks: 60 })
	}), env);
	assert.equal(badCtr.status, 400);
	const okCtr = await router.fetch(new Request('https://escrow.example/api/telemetry/photo-ctr', {
		method: 'POST', headers: authHeaders,
		body: JSON.stringify({ listing_id: 'L1', photo_id: 'P1', feed_position: 3, impressions: 400, clicks: 44, lap_sharpness: 185.2 })
	}), env);
	assert.equal(okCtr.status, 201);
	assert.equal(DB.photoCtr.length, 1);
});
