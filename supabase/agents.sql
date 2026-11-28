-- Phase 4: agent bookkeeping. Safe to re-run.
-- Applied by `python -m rag.setup_db supabase/agents.sql`.

alter table cases add column if not exists evidence jsonb;          -- location, dates, area, chip URLs
alter table cases add column if not exists outcome text;            -- dropped | insufficient_evidence | drafted
alter table cases add column if not exists reason text;             -- why triage kept/dropped, or why refused
alter table cases add column if not exists legal_summary text;
alter table cases add column if not exists usage jsonb;             -- per-step LLM model, seconds, tokens
alter table cases add column if not exists created_at timestamptz default now();
alter table cases add column if not exists updated_at timestamptz default now();
alter table drafts add column if not exists created_at timestamptz default now();
alter table drafts add column if not exists original_body text;     -- model text, kept if a reviewer edits

-- 'refusal' = the honest "not enough evidence / outside the KB" note the reviewer sees instead of a draft
alter table drafts drop constraint if exists drafts_kind_check;
alter table drafts add constraint drafts_kind_check check (kind in ('whatsapp', 'letter', 'refusal'));

create index if not exists cases_change_idx on cases (change_id);
create index if not exists drafts_case_idx on drafts (case_id);
