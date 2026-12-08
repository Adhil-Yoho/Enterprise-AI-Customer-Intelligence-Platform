ALTER TABLE approval_requests
    ADD COLUMN IF NOT EXISTS execution_started_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS executed_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS execution_error TEXT;

ALTER TABLE approval_requests
    DROP CONSTRAINT IF EXISTS valid_approval_status;

ALTER TABLE approval_requests
    ADD CONSTRAINT valid_approval_status
    CHECK (
        status IN (
            'PENDING',
            'APPROVED',
            'REJECTED',
            'EXPIRED',
            'EXECUTING',
            'EXECUTED',
            'FAILED'
        )
    );

CREATE INDEX IF NOT EXISTS idx_approval_execution_status
    ON approval_requests(status, execution_started_at);
