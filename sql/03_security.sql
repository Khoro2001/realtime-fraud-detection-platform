-- Least privilege. Passwords are set at deploy time from Kubernetes secrets.
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pipeline') THEN CREATE ROLE pipeline LOGIN; END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'analyst')  THEN CREATE ROLE analyst LOGIN; END IF;
END $$;

-- The stream processor, labeler, monitor and trainer write raw and ml data
GRANT USAGE ON SCHEMA raw, ml, mart TO pipeline;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA raw, ml TO pipeline;
GRANT SELECT ON ALL TABLES IN SCHEMA mart TO pipeline;

-- The AI analyst can only read the business views, never raw data or the models
GRANT USAGE ON SCHEMA mart TO analyst;
GRANT SELECT ON ALL TABLES IN SCHEMA mart TO analyst;
ALTER ROLE analyst SET statement_timeout = '5s';
ALTER ROLE analyst SET default_transaction_read_only = on;
