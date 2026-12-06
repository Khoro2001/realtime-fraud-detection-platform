#!/bin/sh
# Runs once when the warehouse is first created: gives the service roles their passwords from the secret.
set -e
psql -v ON_ERROR_STOP=1 -U postgres -d fraud \
  -c "ALTER ROLE pipeline PASSWORD '${PIPELINE_PASSWORD}'" \
  -c "ALTER ROLE analyst PASSWORD '${ANALYST_PASSWORD}'"
