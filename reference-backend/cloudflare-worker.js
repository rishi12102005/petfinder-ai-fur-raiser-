/**
 * Reference Cloudflare Worker for AI Fur-Raiser Production Escrow,
 * Billplz DuitNow QR / FPX Webhook Verification, and Malaysian NGO Registry.
 *
 * Strictly separate from the static zero-server browser demo in app/.
 * Pure ES module with WebCrypto (runs identically in Cloudflare Workers and Node 20+ tests).
 */

const VALID_TRANSITIONS = Object.freeze({
	held: new Set(['receipt_uploaded', 'reviewer_rejected']),
	receipt_uploaded: new Set(['reviewer_approved', 'reviewer_rejected']),
	reviewer_approved: new Set(['released']),
	reviewer_rejected: new Set(['refunded']),
	released: new Set(),
	refunded: new Set()
});

// Published Billplz Basic plan gateway rates (MYR sen, pre-tax)
const GATEWAY_RATES = Object.freeze({
	wallet: { permille: 15, flatSen: 0 },   // DuitNow QR / e-wallet 1.5%
	fpx: { permille: 0, flatSen: 125 },     // FPX RM 1.25 flat
	card: { permille: 18, flatSen: 0 }      // Malaysian card 1.8%
});

/**
 * Compute gateway fee in integer sen (1 MYR = 100 sen).
 */
export function computeGatewayFeeSen(grossSen, method = 'wallet') {
	const rate = GATEWAY_RATES[method];
	if (!rate) throw new Error(`Unsupported payment method: ${method}`);
	if (!Number.isInteger(grossSen) || grossSen <= 0) throw new Error('grossSen must be a positive integer');
	return rate.flatSen + Math.floor((grossSen * rate.permille + 500) / 1000);
}

/**
 * Strip Malaysia PII (phones, MyKad/IC numbers, emails, URLs, social handles) for PDPA 2010/2024 compliance.
 */
export function redactMalaysianPii(text) {
	return String(text ?? '')
		.normalize('NFKC')
		.replace(/\b(?:https?:\/\/|www\.)\S+/gi, '[link removed]')
		.replace(/\b[\w.+-]+@[\w-]+\.[\w.-]+\b/g, '[email removed]')
		.replace(/\b\d{6}-\d{2}-\d{4}\b/g, '[ic removed]')
		.replace(/\+?(?:60|0)\d(?:[\s()-]?\d){7,10}\b/g, '[phone removed]')
		.replace(/(^|[\s(:])@[\w.]{3,}/g, '$1[handle removed]');
}

/**
 * Build Billplz canonical X-Signature source string:
 * Sort payload keys alphabetically (excluding `x_signature`), format `key + value`, join with `|`.
 */
export function buildBillplzSignatureSource(payload) {
	return Object.keys(payload)
		.filter((k) => k !== 'x_signature')
		.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
		.map((k) => `${k}${payload[k] ?? ''}`)
		.join('|');
}

/**
 * Compute hex HMAC-SHA256 using WebCrypto (compatible with Cloudflare Workers & Node 20+).
 */
export async function hmacSha256Hex(secret, message) {
	const enc = new TextEncoder();
	const key = await crypto.subtle.importKey(
		'raw',
		enc.encode(secret),
		{ name: 'HMAC', hash: 'SHA-256' },
		false,
		['sign']
	);
	const sig = await crypto.subtle.sign('HMAC', key, enc.encode(message));
	return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Constant-time hex string equality to prevent signature timing attacks.
 */
export function constantTimeEqual(a, b) {
	const sa = String(a ?? '');
	const sb = String(b ?? '');
	if (sa.length !== sb.length) return false;
	let diff = 0;
	for (let i = 0; i < sa.length; i++) {
		diff |= sa.charCodeAt(i) ^ sb.charCodeAt(i);
	}
	return diff === 0;
}

/**
 * Verify a Billplz webhook callback payload against `BILLPLZ_X_SIGNATURE_KEY`.
 */
export async function verifyBillplzWebhook(payload, secretKey) {
	if (!payload || typeof payload !== 'object' || !secretKey) return false;
	const provided = String(payload.x_signature ?? '').toLowerCase();
	if (!/^[0-9a-f]{64}$/.test(provided)) return false;
	const source = buildBillplzSignatureSource(payload);
	const expected = await hmacSha256Hex(secretKey, source);
	return constantTimeEqual(provided, expected);
}

/**
 * Enforce strict escrow ledger state machine transitions.
 * Prevents double-release, skipping receipt/review on flagged campaigns, or modifying finalized pledges.
 */
export function transitionEscrowState(pledge, nextState, { campaignRequiresReview = false, campaignReviewerApproved = false, receiptUploaded = false } = {}) {
	const current = pledge?.escrow_state;
	const allowed = VALID_TRANSITIONS[current];
	if (!allowed || !allowed.has(nextState)) {
		return { ok: false, error: `Invalid escrow transition: ${current} -> ${nextState}` };
	}
	if (nextState === 'released') {
		if (!receiptUploaded) {
			return { ok: false, error: 'Cannot release funds without a verified clinic or supplier receipt.' };
		}
		if (campaignRequiresReview && !campaignReviewerApproved) {
			return { ok: false, error: 'Flagged campaign requires human reviewer approval before release.' };
		}
	}
	return {
		ok: true,
		pledge: {
			...pledge,
			escrow_state: nextState,
			updated_at: new Date().toISOString()
		}
	};
}

/**
 * Validate Malaysian Registry of Societies (ROS) or SSM NGO registration format.
 * Examples: PPM-001-10-01011961 (ROS), 201801012345 (SSM CLBG).
 */
export function isValidMalaysianNgoReg(regNo) {
	const s = String(regNo ?? '').trim().toUpperCase();
	return /^(?:PPM-\d{3}-\d{2}-\d{8}|ROS\/[A-Z0-9/-]{5,25}|\d{12}|[A-Z]{2,4}-\d{4,10})$/.test(s);
}

/**
 * Split a corporate sponsor pool into a ring-fenced emergency medical slice (default 15%)
 * for verified serious-injury vet quotes and a general protected-allocation slice (85%).
 */
export function computeMedicalRingFenceBudget(totalPoolSen, medicalShare = 0.15) {
	if (!Number.isInteger(totalPoolSen) || totalPoolSen < 0) {
		throw new Error('totalPoolSen must be a non-negative integer');
	}
	const share = Math.max(0, Math.min(0.5, Number(medicalShare)));
	const medicalSen = Math.floor(totalPoolSen * share);
	return { medicalSen, generalSen: totalPoolSen - medicalSen, totalPoolSen };
}

/**
 * Route a Day-0 listing into Stage-1 High-Confidence (<= 0.25 / >= 0.75) vs Stage-2 Day-7 Re-Check,
 * and flag single kittens (< 4 months) crossing the 35% Day-21 priority check-in threshold.
 */
export function classifyTwoStageTriage(prob, { species = 1, ageMonths = 12, quantity = 1 } = {}) {
	const p = Number(prob);
	if (!Number.isFinite(p) || p < 0 || p > 1) throw new Error('prob must be in [0, 1]');
	const highConf = p <= 0.25 || p >= 0.75;
	const day21KittenFlag = Number(species) === 2 && Number(quantity) === 1 && Number(ageMonths) < 4 && p >= 0.35;
	return {
		triage_stage: highConf ? 'stage1_high_conf' : 'stage2_day7_recheck',
		action: p >= 0.75 ? 'immediate_priority_support' : p <= 0.25 ? 'standard_fast_track' : 'schedule_day7_engagement_recheck',
		day21_kitten_flag: day21KittenFlag
	};
}

/**
 * Pure handler core that works with any D1-compatible DB binding (production D1 or in-memory test store).
 */
export function createEscrowRouter() {
	const json = (data, status = 200) =>
		new Response(JSON.stringify(data), {
			status,
			headers: {
				'content-type': 'application/json; charset=utf-8',
				'cache-control': 'no-store',
				'x-content-type-options': 'nosniff'
			}
		});

	return {
		async fetch(request, env) {
			const url = new URL(request.url);
			const path = url.pathname;

			if (request.method === 'GET' && path === '/health') {
				return json({ ok: true, service: 'ai-fur-raiser-escrow', mode: env.ENVIRONMENT || 'production' });
			}

			// 1. Verified NGO lookup (public, read-only, no bank secrets exposed)
			if (request.method === 'GET' && path.startsWith('/api/ngos/')) {
				const ngoId = decodeURIComponent(path.slice('/api/ngos/'.length));
				const row = await env.DB.prepare(
					'SELECT ngo_id, legal_name, ros_reg_no, state_code, verification_status, verified_at FROM verified_ngos WHERE ngo_id = ?'
				).bind(ngoId).first();
				if (!row) return json({ ok: false, error: 'NGO not found' }, 404);
				return json({ ok: true, ngo: row });
			}

			// 2. Billplz DuitNow QR / FPX payment webhook (HMAC-SHA256 verified + idempotent)
			if (request.method === 'POST' && path === '/api/webhooks/billplz') {
				let payload;
				const ct = request.headers.get('content-type') || '';
				if (ct.includes('application/json')) {
					payload = await request.json();
				} else {
					const form = await request.formData();
					payload = Object.fromEntries(form.entries());
				}
				const validSig = await verifyBillplzWebhook(payload, env.BILLPLZ_X_SIGNATURE_KEY);
				if (!validSig) {
					return json({ ok: false, error: 'Invalid X-Signature' }, 401);
				}
				if (String(payload.paid) !== 'true') {
					return json({ ok: true, ignored: true, reason: 'Bill not paid' });
				}
				const billId = String(payload.id || '').trim();
				const campaignId = String(payload.reference_1 || '').trim();
				const milestoneId = String(payload.reference_2 || 'food_shelter').trim();
				const method = Object.hasOwn(GATEWAY_RATES, payload.payment_method) ? payload.payment_method : 'wallet';
				const grossSen = Number.parseInt(String(payload.paid_amount ?? payload.amount ?? '0'), 10);
				if (!billId || !campaignId || !Number.isInteger(grossSen) || grossSen <= 0) {
					return json({ ok: false, error: 'Incomplete Billplz payload' }, 400);
				}

				// Idempotency check
				const existing = await env.DB.prepare(
					'SELECT pledge_id, escrow_state FROM escrow_pledges WHERE billplz_bill_id = ?'
				).bind(billId).first();
				if (existing) {
					return json({ ok: true, idempotent: true, pledge: existing });
				}

				// Verify campaign & verified NGO before accepting into escrow
				const campaign = await env.DB.prepare(
					`SELECT c.campaign_id, c.goal_sen, c.funded_sen, c.status, n.verification_status
					 FROM campaigns c JOIN verified_ngos n ON c.ngo_id = n.ngo_id
					 WHERE c.campaign_id = ?`
				).bind(campaignId).first();
				if (!campaign || campaign.verification_status !== 'verified') {
					return json({ ok: false, error: 'Campaign not eligible or NGO unverified' }, 403);
				}

				const feeSen = computeGatewayFeeSen(grossSen, method);
				const netSen = grossSen - feeSen;
				if (netSen <= 0) {
					return json({ ok: false, error: 'Payment does not cover gateway fee' }, 400);
				}
				const pledgeId = `PLG-${billId}`;
				const donorName = redactMalaysianPii(payload.name || 'Anonymous').slice(0, 60) || 'Anonymous';

				await env.DB.prepare(
					`INSERT INTO escrow_pledges
					 (pledge_id, campaign_id, milestone_id, billplz_bill_id, donor_display_name, payment_method, gross_sen, gateway_fee_sen, net_sen, escrow_state)
					 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'held')`
				).bind(pledgeId, campaignId, milestoneId, billId, donorName, method, grossSen, feeSen, netSen).run();

				await env.DB.prepare(
					'UPDATE campaigns SET funded_sen = funded_sen + ? WHERE campaign_id = ?'
				).bind(netSen, campaignId).run();

				return json({ ok: true, pledge_id: pledgeId, escrow_state: 'held', net_sen: netSen, gateway_fee_sen: feeSen }, 201);
			}

			// 3. Reviewer decision endpoint (approve/reject receipt -> release/refund)
			if (request.method === 'POST' && path === '/api/reviewer/transition') {
				const auth = request.headers.get('authorization') || '';
				if (!env.REVIEWER_API_TOKEN || !constantTimeEqual(auth, `Bearer ${env.REVIEWER_API_TOKEN}`)) {
					return json({ ok: false, error: 'Unauthorized reviewer token' }, 401);
				}
				const body = await request.json();
				const { pledge_id: pledgeId, next_state: nextState, receipt_uploaded: receiptUploaded = false } = body || {};
				const pledge = await env.DB.prepare(
					'SELECT * FROM escrow_pledges WHERE pledge_id = ?'
				).bind(pledgeId).first();
				if (!pledge) return json({ ok: false, error: 'Pledge not found' }, 404);
				const campaign = await env.DB.prepare(
					'SELECT requires_human_review, reviewer_approved FROM campaigns WHERE campaign_id = ?'
				).bind(pledge.campaign_id).first();

				const result = transitionEscrowState(pledge, nextState, {
					campaignRequiresReview: Boolean(campaign?.requires_human_review),
					campaignReviewerApproved: Boolean(campaign?.reviewer_approved),
					receiptUploaded: Boolean(receiptUploaded)
				});
				if (!result.ok) return json(result, 409);

				await env.DB.prepare(
					'UPDATE escrow_pledges SET escrow_state = ?, updated_at = ? WHERE pledge_id = ?'
				).bind(nextState, result.pledge.updated_at, pledgeId).run();

				if (nextState === 'released') {
					await env.DB.prepare(
						'UPDATE campaigns SET released_sen = released_sen + ? WHERE campaign_id = ?'
					).bind(pledge.net_sen, pledge.campaign_id).run();
				}
				return json({ ok: true, pledge: result.pledge });
			}

			// 4. Quarterly calibration & subgroup drift audit ingestion (reviewer/admin only)
			if (request.method === 'POST' && path === '/api/admin/recalibration-audit') {
				const auth = request.headers.get('authorization') || '';
				if (!env.REVIEWER_API_TOKEN || !constantTimeEqual(auth, `Bearer ${env.REVIEWER_API_TOKEN}`)) {
					return json({ ok: false, error: 'Unauthorized admin token' }, 401);
				}
				const report = await request.json();
				const ece = Number(report?.selected_metrics?.ece_10);
				if (!Number.isFinite(ece) || ece < 0 || ece > 1) {
					return json({ ok: false, error: 'Invalid ECE metric in audit payload' }, 400);
				}
				const healthy = Boolean(report?.healthy) && ece <= 0.03;
				await env.DB.prepare(
					`INSERT INTO audit_log (actor, action, target_type, target_id, detail_json)
					 VALUES ('recalibration-monitor', 'quarterly_audit', 'model', ?, ?)`
				).bind(String(report.model_version || 'current'), JSON.stringify({ ece, healthy, alerts: report.alerts || [] })).run();
				return json({ ok: true, healthy, ece }, 201);
			}

			// 5. Track 2 Day-0 structured listing telemetry ingestion (freezes score before outcomes exist)
			if (request.method === 'POST' && path === '/api/telemetry/day0') {
				const auth = request.headers.get('authorization') || '';
				if (!env.REVIEWER_API_TOKEN || !constantTimeEqual(auth, `Bearer ${env.REVIEWER_API_TOKEN}`)) {
					return json({ ok: false, error: 'Unauthorized telemetry token' }, 401);
				}
				const body = await request.json();
				const prob = Number(body?.frozen_day0_prob);
				const listingId = String(body?.listing_id || '').trim();
				const ngoId = String(body?.ngo_id || '').trim();
				const species = Number(body?.species);
				const ageMonths = Number(body?.age_months);
				const quantity = Number(body?.quantity ?? 1);
				if (!listingId || !ngoId || ![1, 2].includes(species) || !Number.isFinite(prob) || prob < 0 || prob > 1) {
					return json({ ok: false, error: 'Invalid Day-0 telemetry payload' }, 400);
				}
				const triage = classifyTwoStageTriage(prob, { species, ageMonths, quantity });
				const publishedAt = String(body.published_at || new Date().toISOString());
				const tempTag = redactMalaysianPii(body.temperament_tag || 'unknown').slice(0, 40) || 'unknown';
				await env.DB.prepare(
					`INSERT INTO listing_telemetry
					 (listing_id, ngo_id, species, age_months, quantity, intake_type, intake_cond, weight_kg, temperament_tag, vet_severity_tier, frozen_day0_prob, triage_stage, day21_kitten_flag, published_at, last_confirmed_active_at)
					 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
				).bind(
					listingId, ngoId, species, Math.max(0, Math.round(ageMonths)), Math.max(1, Math.round(quantity)),
					String(body.intake_type || 'stray').slice(0, 32), String(body.intake_cond || 'normal').slice(0, 32),
					body.weight_kg == null ? null : Number(body.weight_kg), tempTag,
					Math.max(0, Math.min(3, Number(body.vet_severity_tier || 0))), prob,
					triage.triage_stage, triage.day21_kitten_flag ? 1 : 0, publishedAt, publishedAt
				).run();
				return json({ ok: true, listing_id: listingId, ...triage }, 201);
			}

			// 6. Track 2 Day-7 engagement snapshot ingestion (strict count validation)
			if (request.method === 'POST' && path === '/api/telemetry/day7') {
				const auth = request.headers.get('authorization') || '';
				if (!env.REVIEWER_API_TOKEN || !constantTimeEqual(auth, `Bearer ${env.REVIEWER_API_TOKEN}`)) {
					return json({ ok: false, error: 'Unauthorized telemetry token' }, 401);
				}
				const body = await request.json();
				const listingId = String(body?.listing_id || '').trim();
				const imp = Number(body?.impressions_7d ?? 0);
				const views = Number(body?.views_7d ?? 0);
				const uniq = Number(body?.unique_visitors_7d ?? 0);
				const inq = Number(body?.inquiries_7d ?? 0);
				const rep = Number(body?.replies_7d ?? 0);
				const ints = [imp, views, uniq, inq, rep];
				if (!listingId || !ints.every((n) => Number.isInteger(n) && n >= 0) || uniq > views) {
					return json({ ok: false, error: 'Invalid Day-7 engagement counts' }, 400);
				}
				const snapId = `D7-${listingId}-${Date.now()}`;
				await env.DB.prepare(
					`INSERT INTO day7_engagement_snapshots
					 (snapshot_id, listing_id, observed_at, impressions_7d, views_7d, unique_visitors_7d, inquiries_7d, replies_7d, median_reply_hours)
					 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
				).bind(
					snapId, listingId, String(body.observed_at || new Date().toISOString()),
					imp, views, uniq, inq, rep, body.median_reply_hours == null ? null : Number(body.median_reply_hours)
				).run();
				return json({ ok: true, snapshot_id: snapId, listing_id: listingId }, 201);
			}

			// 7. Track 2 Photo Position-Debiased CTR log ingestion
			if (request.method === 'POST' && path === '/api/telemetry/photo-ctr') {
				const auth = request.headers.get('authorization') || '';
				if (!env.REVIEWER_API_TOKEN || !constantTimeEqual(auth, `Bearer ${env.REVIEWER_API_TOKEN}`)) {
					return json({ ok: false, error: 'Unauthorized telemetry token' }, 401);
				}
				const body = await request.json();
				const listingId = String(body?.listing_id || '').trim();
				const photoId = String(body?.photo_id || '').trim();
				const pos = Number(body?.feed_position);
				const imp = Number(body?.impressions);
				const clk = Number(body?.clicks);
				if (!listingId || !photoId || !Number.isInteger(pos) || pos < 1 || !Number.isInteger(imp) || imp < 0 || !Number.isInteger(clk) || clk < 0 || clk > imp) {
					return json({ ok: false, error: 'Invalid photo CTR log payload' }, 400);
				}
				const logId = `CTR-${listingId}-${photoId}-${pos}`;
				await env.DB.prepare(
					`INSERT INTO photo_ctr_logs (log_id, listing_id, photo_id, feed_position, impressions, clicks, lap_sharpness, quality_mos_optional)
					 VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
				).bind(
					logId, listingId, photoId, pos, imp, clk,
					body.lap_sharpness == null ? null : Number(body.lap_sharpness),
					body.quality_mos_optional == null ? null : Number(body.quality_mos_optional)
				).run();
				return json({ ok: true, log_id: logId, listing_id: listingId }, 201);
			}

			return json({ ok: false, error: 'Not found' }, 404);
		}
	};
}

export default createEscrowRouter();
