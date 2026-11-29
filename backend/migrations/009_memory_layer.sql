-- Memory layer: other agents use Nocturne for memory only (POST /recall, /remember,
-- /feedback), answering with their own model.
--
-- memory_notes.session_id / ext_key: /remember takes whole transcripts, which clients often
-- send again (a hook posting the full session, an agent re-sending its history). Each
-- episode written for a session gets a key derived from the session and its content, and
-- a repeat is skipped instead of becoming a duplicate memory.
--
-- api_keys: long-lived keys for server-to-server use (Supabase sign-in tokens expire after
-- an hour). A key acts for the account that made it, optionally only in one role. Only a
-- hash is stored; the key itself is shown once, when it's created.

alter table memory_notes add column session_id text;
alter table memory_notes add column ext_key text;
create unique index memory_notes_ext_key on memory_notes (owner_id, role_id, ext_key)
    where ext_key is not null;
create index memory_notes_session on memory_notes (owner_id, role_id, session_id, valid_from)
    where session_id is not null;

create table api_keys (
    id uuid primary key default gen_random_uuid(),
    owner_id text not null
        default coalesce(nullif(current_setting('nocturne.owner', true), ''), 'local'),
    role_id text,  -- null: any of the account's roles (chosen per request)
    name text not null check (length(name) between 1 and 60),
    prefix text not null,  -- the first characters, to tell keys apart in a list
    key_hash text not null unique,  -- sha256 of the key
    created_at timestamptz not null default now(),
    last_used_at timestamptz,
    revoked_at timestamptz
);
create index api_keys_owner on api_keys (owner_id, created_at);

grant select, insert, update on api_keys to nocturne_app;
alter table api_keys enable row level security;
create policy own_rows on api_keys to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true))
    with check (owner_id = current_setting('nocturne.owner', true));

-- Turns written through /remember count against a daily per-account limit: each one costs
-- sleep-model work later.
alter table usage_daily add column turns integer not null default 0;
