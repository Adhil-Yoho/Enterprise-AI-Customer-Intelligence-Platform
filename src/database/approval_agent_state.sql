ALTER TABLE approval_requests
ADD COLUMN IF NOT EXISTS agent_state JSONB;