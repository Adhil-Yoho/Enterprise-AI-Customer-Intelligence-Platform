CREATE TABLE IF NOT EXISTS approval_requests (
    approval_id UUID PRIMARY KEY,

    conversation_id UUID NOT NULL,

    tool_name VARCHAR(100) NOT NULL,

    tool_input JSONB NOT NULL,

    risk_level VARCHAR(20) NOT NULL,

    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',

    requested_by VARCHAR(255) NOT NULL DEFAULT 'agent',

    decided_by VARCHAR(255),

    decision_reason TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    decided_at TIMESTAMPTZ,

    expires_at TIMESTAMPTZ,

    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_approval_conversation
        FOREIGN KEY (conversation_id)
        REFERENCES conversations(conversation_id)
        ON DELETE CASCADE,

    CONSTRAINT valid_approval_risk_level
        CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH')),

    CONSTRAINT valid_approval_status
        CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED', 'EXPIRED'))
);

CREATE INDEX IF NOT EXISTS idx_approval_conversation_id
    ON approval_requests(conversation_id);

CREATE INDEX IF NOT EXISTS idx_approval_status
    ON approval_requests(status);

CREATE INDEX IF NOT EXISTS idx_approval_created_at
    ON approval_requests(created_at);



CREATE TABLE IF NOT EXISTS audit_events (
    event_id BIGSERIAL PRIMARY KEY,

    conversation_id UUID,

    approval_id UUID,

    event_type VARCHAR(100) NOT NULL,

    entity_type VARCHAR(100) NOT NULL,

    entity_id VARCHAR(255),

    actor VARCHAR(255) NOT NULL,

    details JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_audit_conversation
        FOREIGN KEY (conversation_id)
        REFERENCES conversations(conversation_id)
        ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_conversation_id
    ON audit_events(conversation_id);

CREATE INDEX IF NOT EXISTS idx_audit_approval_id
    ON audit_events(approval_id);

CREATE INDEX IF NOT EXISTS idx_audit_event_type
    ON audit_events(event_type);

CREATE INDEX IF NOT EXISTS idx_audit_created_at
    ON audit_events(created_at);