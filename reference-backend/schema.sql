-- Cloudflare D1 (SQLite) schema for AI Fur-Raiser Production Escrow & NGO Verification
-- Strictly separate from the static browser demo in app/.

CREATE TABLE IF NOT EXISTS verified_ngos (
    ngo_id TEXT PRIMARY KEY,
    legal_name TEXT NOT NULL,
    ros_reg_no TEXT NOT NULL UNIQUE,          -- Registry of Societies Malaysia (ROS) or SSM NGO number
    petfinder_rescuer_id TEXT,                -- Optional linked PetFinder.my rescuer identifier
    state_code INTEGER NOT NULL,
    payout_bank_code TEXT NOT NULL,
    payout_account_hash TEXT NOT NULL,        -- SHA-256 hash for audit; raw IBAN/account stored in KMS/vault only
    verification_status TEXT NOT NULL CHECK (verification_status IN ('pending', 'verified', 'suspended')),
    verified_at TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id TEXT PRIMARY KEY,
    ngo_id TEXT NOT NULL REFERENCES verified_ngos(ngo_id),
    pet_name TEXT NOT NULL,
    species INTEGER NOT NULL CHECK (species IN (1, 2)),
    age_months INTEGER NOT NULL CHECK (age_months >= 0),
    quantity INTEGER NOT NULL CHECK (quantity >= 1),
    long_stay_prob REAL NOT NULL CHECK (long_stay_prob >= 0.0 AND long_stay_prob <= 1.0),
    goal_sen INTEGER NOT NULL CHECK (goal_sen > 0),
    funded_sen INTEGER NOT NULL DEFAULT 0 CHECK (funded_sen >= 0),
    released_sen INTEGER NOT NULL DEFAULT 0 CHECK (released_sen >= 0),
    requires_human_review INTEGER NOT NULL DEFAULT 0 CHECK (requires_human_review IN (0, 1)),
    reviewer_approved INTEGER NOT NULL DEFAULT 0 CHECK (reviewer_approved IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'funded', 'closed', 'paused')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS escrow_pledges (
    pledge_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
    milestone_id TEXT NOT NULL,
    billplz_bill_id TEXT NOT NULL UNIQUE,     -- Idempotency key for Billplz webhook replay protection
    donor_display_name TEXT NOT NULL DEFAULT 'Anonymous',
    payment_method TEXT NOT NULL CHECK (payment_method IN ('wallet', 'fpx', 'card')),
    gross_sen INTEGER NOT NULL CHECK (gross_sen > 0),
    gateway_fee_sen INTEGER NOT NULL CHECK (gateway_fee_sen >= 0),
    net_sen INTEGER NOT NULL CHECK (net_sen > 0),
    escrow_state TEXT NOT NULL CHECK (
        escrow_state IN ('held', 'receipt_uploaded', 'reviewer_approved', 'released', 'reviewer_rejected', 'refunded')
    ),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS care_receipts (
    receipt_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
    milestone_id TEXT NOT NULL,
    clinic_name TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL,             -- Integrity hash of receipt PDF/JPEG stored in R2
    amount_sen INTEGER NOT NULL CHECK (amount_sen > 0),
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (review_status IN ('pending', 'approved', 'rejected')),
    reviewer_id TEXT,
    review_note TEXT,
    uploaded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS webhook_events (
    event_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL DEFAULT 'billplz',
    bill_id TEXT NOT NULL,
    x_signature_valid INTEGER NOT NULL CHECK (x_signature_valid IN (0, 1)),
    payload_sha256 TEXT NOT NULL,
    received_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS listing_telemetry (
    listing_id TEXT PRIMARY KEY,
    ngo_id TEXT NOT NULL REFERENCES verified_ngos(ngo_id),
    species INTEGER NOT NULL CHECK (species IN (1, 2)),
    age_months INTEGER NOT NULL CHECK (age_months >= 0),
    quantity INTEGER NOT NULL CHECK (quantity >= 1),
    intake_type TEXT NOT NULL DEFAULT 'stray',
    intake_cond TEXT NOT NULL DEFAULT 'normal',
    weight_kg REAL,
    temperament_tag TEXT DEFAULT 'unknown',
    vet_severity_tier INTEGER NOT NULL DEFAULT 0 CHECK (vet_severity_tier BETWEEN 0 AND 3),
    frozen_day0_prob REAL NOT NULL CHECK (frozen_day0_prob >= 0.0 AND frozen_day0_prob <= 1.0),
    triage_stage TEXT NOT NULL CHECK (triage_stage IN ('stage1_high_conf', 'stage2_day7_recheck')),
    day21_kitten_flag INTEGER NOT NULL DEFAULT 0 CHECK (day21_kitten_flag IN (0, 1)),
    published_at TEXT NOT NULL,
    last_confirmed_active_at TEXT NOT NULL,
    outcome_status TEXT NOT NULL DEFAULT 'active' CHECK (
        outcome_status IN ('active', 'adopted', 'fostered', 'transferred', 'withdrawn', 'deceased')
    ),
    outcome_at TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS day7_engagement_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    listing_id TEXT NOT NULL REFERENCES listing_telemetry(listing_id),
    observed_at TEXT NOT NULL,
    impressions_7d INTEGER NOT NULL CHECK (impressions_7d >= 0),
    views_7d INTEGER NOT NULL CHECK (views_7d >= 0),
    unique_visitors_7d INTEGER NOT NULL CHECK (unique_visitors_7d >= 0 AND unique_visitors_7d <= views_7d),
    inquiries_7d INTEGER NOT NULL CHECK (inquiries_7d >= 0),
    replies_7d INTEGER NOT NULL CHECK (replies_7d >= 0),
    median_reply_hours REAL,
    stage2_prob REAL CHECK (stage2_prob IS NULL OR (stage2_prob >= 0.0 AND stage2_prob <= 1.0)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS photo_ctr_logs (
    log_id TEXT PRIMARY KEY,
    listing_id TEXT NOT NULL REFERENCES listing_telemetry(listing_id),
    photo_id TEXT NOT NULL,
    feed_position INTEGER NOT NULL CHECK (feed_position >= 1),
    impressions INTEGER NOT NULL CHECK (impressions >= 0),
    clicks INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    lap_sharpness REAL,
    quality_mos_optional REAL CHECK (quality_mos_optional IS NULL OR (quality_mos_optional >= 0.0 AND quality_mos_optional <= 100.0)),
    logged_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_campaigns_ngo ON campaigns(ngo_id);
CREATE INDEX IF NOT EXISTS idx_pledges_campaign ON escrow_pledges(campaign_id, escrow_state);
CREATE INDEX IF NOT EXISTS idx_receipts_campaign ON care_receipts(campaign_id, review_status);
CREATE INDEX IF NOT EXISTS idx_audit_target ON audit_log(target_type, target_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_ngo_pub ON listing_telemetry(ngo_id, published_at);
CREATE INDEX IF NOT EXISTS idx_day7_listing ON day7_engagement_snapshots(listing_id, observed_at);
CREATE INDEX IF NOT EXISTS idx_photo_ctr_listing ON photo_ctr_logs(listing_id, feed_position);
