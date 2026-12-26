-- FinGuard AI Phase 2 PostgreSQL schema
-- Intentionally contains NO isFraud / true_label column so live scoring
-- and Phase 3's investigator agent can never see ground-truth labels.

CREATE TABLE IF NOT EXISTS scored_transactions (
    transaction_id     BIGINT PRIMARY KEY,
    transaction_dt     DOUBLE PRECISION NOT NULL,
    card_proxy         TEXT NOT NULL,
    transaction_amt    DOUBLE PRECISION NOT NULL,
    product_cd         TEXT,
    fraud_prob         DOUBLE PRECISION NOT NULL,
    is_alert           BOOLEAN NOT NULL,
    threshold_used     DOUBLE PRECISION NOT NULL,
    latency_ms         DOUBLE PRECISION NOT NULL,
    top_reasons_json   JSONB,
    raw_features_json  JSONB,
    scored_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_scored_is_alert
    ON scored_transactions (is_alert, scored_at DESC);

CREATE INDEX IF NOT EXISTS idx_scored_card_proxy_dt
    ON scored_transactions (card_proxy, transaction_dt DESC);

CREATE TABLE IF NOT EXISTS analyst_feedback (
    id              BIGSERIAL PRIMARY KEY,
    transaction_id  BIGINT NOT NULL REFERENCES scored_transactions(transaction_id),
    decision        TEXT NOT NULL CHECK (decision IN ('confirmed_fraud', 'false_positive', 'needs_review')),
    analyst_note    TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_tx_created
    ON analyst_feedback (transaction_id, created_at DESC);
