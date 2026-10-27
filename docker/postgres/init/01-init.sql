-- Runs once, when the Postgres volume is first created.

-- App database (created by POSTGRES_DB): enable vector search
\connect homeops
CREATE EXTENSION IF NOT EXISTS vector;

-- Separate database for Langfuse (only used with the "observability" profile)
CREATE DATABASE langfuse OWNER homeops;
