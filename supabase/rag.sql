-- Phase 3: legal RAG additions. Safe to re-run.
-- Applied by `python -m rag.setup_db` (or paste into the Supabase SQL editor).

alter table rule_chunks add column if not exists strategy text default 'clause';  -- 'clause' | 'fixed'
alter table rule_chunks add column if not exists source text;                     -- PDF file name
alter table rule_chunks add column if not exists page int;                        -- PDF page number
alter table rule_chunks add column if not exists covers text[];                   -- clause keys inside this chunk
alter table rule_chunks add column if not exists fts tsvector
  generated always as (to_tsvector('english', coalesce(clause, '') || ' ' || coalesce(content, ''))) stored;

create index if not exists rule_chunks_strategy_idx on rule_chunks (strategy);
create index if not exists rule_chunks_fts_idx on rule_chunks using gin (fts);
create index if not exists rule_chunks_emb_idx on rule_chunks using hnsw (embedding vector_cosine_ops);

-- Office memoranda / tribunal orders are guidance and quote the notification at length;
-- by default searches return primary law (notification + annexures) only.
-- p_include_om = true searches everything.

-- Vector-only search (replaces the starter version from schema.sql)
drop function if exists match_rules(vector, int);
drop function if exists match_rules(vector, int, text);
create or replace function match_rules(query_embedding vector(768), match_count int default 5,
                                       p_strategy text default 'clause',
                                       p_include_om boolean default false)
returns table (id bigint, doc text, clause text, content text, page int, covers text[], score float)
language sql stable as $$
  select c.id, c.doc, c.clause, c.content, c.page, c.covers, 1 - (c.embedding <=> query_embedding)
  from rule_chunks c
  where c.strategy = p_strategy and (p_include_om or c.doc not like 'MoEFCC%')
  order by c.embedding <=> query_embedding
  limit match_count;
$$;

-- Hybrid search: vector ranking + keyword ranking, fused with weighted Reciprocal Rank
-- Fusion. Keywords are OR-ed so a long question still matches, and weighted down
-- (kw_weight) because OR-matching common words is noisy.
drop function if exists match_rules_hybrid(vector, text, int, text, int, int);
create or replace function match_rules_hybrid(query_embedding vector(768), query_text text,
                                              match_count int default 5,
                                              p_strategy text default 'clause',
                                              p_include_om boolean default false,
                                              kw_weight float default 0.5,
                                              rrf_k int default 60, pool int default 30)
returns table (id bigint, doc text, clause text, content text, page int, covers text[], score float)
language sql stable as $$
  with q as (
    select to_tsquery('english',
             nullif(replace(plainto_tsquery('english', query_text)::text, '&', '|'), '')) as tsq
  ),
  vec as (
    select c.id, row_number() over (order by c.embedding <=> query_embedding) as r
    from rule_chunks c
    where c.strategy = p_strategy and (p_include_om or c.doc not like 'MoEFCC%')
    order by c.embedding <=> query_embedding
    limit pool
  ),
  kw as (
    select c.id, row_number() over (order by ts_rank_cd(c.fts, q.tsq) desc) as r
    from rule_chunks c, q
    where c.strategy = p_strategy and (p_include_om or c.doc not like 'MoEFCC%')
      and q.tsq is not null and c.fts @@ q.tsq
    order by ts_rank_cd(c.fts, q.tsq) desc
    limit pool
  ),
  fused as (
    select coalesce(v.id, w.id) as id,
           coalesce(1.0 / (rrf_k + v.r), 0) + kw_weight * coalesce(1.0 / (rrf_k + w.r), 0) as s
    from vec v full outer join kw w on v.id = w.id
  )
  select c.id, c.doc, c.clause, c.content, c.page, c.covers, f.s::float
  from fused f join rule_chunks c on c.id = f.id
  order by f.s desc
  limit match_count;
$$;
