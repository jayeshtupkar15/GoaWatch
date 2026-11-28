-- GoaWatch schema. Run once in Supabase -> SQL Editor.
-- Safe to re-run: uses "if not exists" / "or replace".

create extension if not exists postgis;
create extension if not exists vector;

-- Protected zones: HTL buffers, NDZ, CRZ, paddy, eco-sensitive
create table if not exists zones (
  id bigserial primary key,
  name text,
  zone_type text,                    -- e.g. 'NDZ_200m', 'CRZ_III', 'paddy'
  is_approx boolean default true,    -- hand-traced = approximate
  source text,
  geom geometry(MultiPolygon, 4326)
);
create index if not exists zones_geom_idx on zones using gist (geom);

-- One row per detected change polygon
create table if not exists changes (
  id bigserial primary key,
  date_before date,
  date_after date,
  area_m2 real,
  confidence real,
  chip_before text,                  -- Storage paths in the 'chips' bucket
  chip_after text,
  status text default 'new'
    check (status in ('new', 'triaged', 'drafted', 'approved', 'rejected')),
  created_at timestamptz default now(),
  geom geometry(Polygon, 4326)
);
create index if not exists changes_geom_idx on changes using gist (geom);

-- Legal text for RAG
create table if not exists rule_chunks (
  id bigserial primary key,
  doc text,
  clause text,
  content text,
  embedding vector(768)              -- match your embedding model's size
);

create table if not exists cases (
  id bigserial primary key,
  change_id bigint references changes(id) on delete cascade,
  zone_hits jsonb,
  rules jsonb,
  triage_score real,
  status text default 'open',
  created_at timestamptz default now()
);

create table if not exists drafts (
  id bigserial primary key,
  case_id bigint references cases(id) on delete cascade,
  kind text check (kind in ('whatsapp', 'letter', 'refusal')),
  lang text default 'en',
  body text,
  decision text check (decision in ('approved', 'edited', 'rejected')),
  decided_at timestamptz,
  created_at timestamptz default now()
);

create table if not exists eval_runs (
  id bigserial primary key,
  layer text,
  metric text,
  value real,
  git_sha text,
  run_at timestamptz default now()
);

-- Zone check the agents call
create or replace function check_zones(p_change_id bigint)
returns table (change_id bigint, zone_id bigint, zone_type text, is_approx boolean)
language sql stable as $$
  select c.id, z.id, z.zone_type, z.is_approx
  from changes c
  join zones z on ST_Intersects(c.geom, z.geom)
  where c.id = p_change_id;
$$;

-- Vector search over legal rules (Phase 3)
create or replace function match_rules(query_embedding vector(768), k int default 5)
returns table (id bigint, doc text, clause text, content text, distance float)
language sql stable as $$
  select id, doc, clause, content, embedding <=> query_embedding as distance
  from rule_chunks
  order by embedding <=> query_embedding
  limit k;
$$;

-- Lock tables down: only the service_role key (scripts, API) can read/write.
-- Add explicit policies later if the public app needs direct access.
alter table zones enable row level security;
alter table changes enable row level security;
alter table rule_chunks enable row level security;
alter table cases enable row level security;
alter table drafts enable row level security;
alter table eval_runs enable row level security;
