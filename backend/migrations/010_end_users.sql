-- End users: separate memory per end user inside one role, for apps with many users (one
-- account API key for the app, the end user named in X-Nocturne-User on each request).
--
-- A memory "space" is now (owner, role, end user). The app sets nocturne.end_user next to
-- nocturne.owner and nocturne.role on every scoped connection; '' (no header) is the role's
-- shared memory, so existing rows, current clients and the eval harness keep working
-- unchanged.
--
-- Shared + private: while it retrieves for an end user, the app also sets
-- nocturne.shared = 'on', and the read-only policy `shared_read` then lets that connection
-- see the role's shared notes and links (pinned docs, a knowledge base ingested with no
-- end user) next to the user's own. Nothing else sets it: the sleep agent, the explorer and
-- every write see only the user's own rows, so an end user's sleep cycle can never merge,
-- supersede or archive shared memory.
--
-- Erasure: nocturne_forget_end_user(id) hard-deletes one end user's memory in the current
-- account and role. It is the one exception to "no hard deletes" (an app's user deleting
-- their account); the app role still has no delete grant on the memory tables.

alter table memory_notes    add column end_user_id text not null default '';
alter table memory_links    add column end_user_id text not null default '';
alter table memory_versions add column end_user_id text not null default '';
alter table sleep_cycles    add column end_user_id text not null default '';

alter table memory_notes alter column end_user_id
    set default coalesce(current_setting('nocturne.end_user', true), '');
alter table memory_links alter column end_user_id
    set default coalesce(current_setting('nocturne.end_user', true), '');
alter table memory_versions alter column end_user_id
    set default coalesce(current_setting('nocturne.end_user', true), '');
alter table sleep_cycles alter column end_user_id
    set default coalesce(current_setting('nocturne.end_user', true), '');

drop index memory_notes_space;
create index memory_notes_space on memory_notes (owner_id, role_id, end_user_id, tier, status);
drop index memory_notes_ext_key;
create unique index memory_notes_ext_key on memory_notes (owner_id, role_id, end_user_id, ext_key)
    where ext_key is not null;
drop index memory_notes_session;
create index memory_notes_session
    on memory_notes (owner_id, role_id, end_user_id, session_id, valid_from)
    where session_id is not null;
drop index sleep_cycles_one_running;
create unique index sleep_cycles_one_running on sleep_cycles (owner_id, role_id, end_user_id)
    where status = 'running';

-- The end users an account has seen, for the per-account cap and the explorer's list.
create table end_users (
    owner_id text not null
        default coalesce(nullif(current_setting('nocturne.owner', true), ''), 'local'),
    role_id text not null
        default coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'),
    id text not null check (id ~ '^[A-Za-z0-9._:@-]{1,128}$'),
    created_at timestamptz not null default now(),
    primary key (owner_id, role_id, id)
);
grant select, insert on end_users to nocturne_app;
alter table end_users enable row level security;
-- Owner only (not role): the cap counts an account's end users across all its roles.
create policy own_rows on end_users to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true))
    with check (owner_id = current_setting('nocturne.owner', true));

-- Own rows: owner AND role AND end user.
drop policy own_rows on memory_notes;
drop policy own_rows on memory_links;
drop policy own_rows on memory_versions;
drop policy own_rows on sleep_cycles;

create policy own_rows on memory_notes to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''));
create policy own_rows on memory_links to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''));
create policy own_rows on memory_versions to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''));
create policy own_rows on sleep_cycles to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = coalesce(current_setting('nocturne.end_user', true), ''));

-- The role's shared memory, readable (select only) from an end user's space during
-- retrieval. Policies are permissive, so this widens reads and nothing else: updates still
-- have to pass own_rows.
create policy shared_read on memory_notes for select to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = ''
           and coalesce(current_setting('nocturne.end_user', true), '') <> ''
           and current_setting('nocturne.shared', true) = 'on');
create policy shared_read on memory_links for select to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
           and end_user_id = ''
           and coalesce(current_setting('nocturne.end_user', true), '') <> ''
           and current_setting('nocturne.shared', true) = 'on');

-- Per end user, for the explorer's list: the policies above hide other users' rows.
create function nocturne_end_user_stats()
returns table (end_user_id text, notes bigint, facts bigint, pending bigint, last_at timestamptz)
language sql stable security definer set search_path = public as $$
    select n.end_user_id,
           count(*) filter (where n.status = 'active'),
           count(*) filter (where n.status = 'active' and n.tier = 'fact'),
           count(*) filter (where n.tier = 'episode' and n.consolidated_in is null
                            and n.status = 'active'),
           max(n.recorded_at)
    from memory_notes n
    where n.owner_id = current_setting('nocturne.owner', true)
      and n.role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')
      and n.end_user_id <> ''
    group by n.end_user_id
$$;
revoke all on function nocturne_end_user_stats() from public;
grant execute on function nocturne_end_user_stats() to nocturne_app;

-- Hard-delete one end user's memory in the connection's account and role: notes, links,
-- versions, sleep cycles, leftover sleep checkpoints and the end_users row. Returns the
-- number of notes deleted.
create function nocturne_forget_end_user(uid text) returns integer
language plpgsql security definer set search_path = public as $$
declare
    o text := current_setting('nocturne.owner', true);
    r text := coalesce(nullif(current_setting('nocturne.role', true), ''), 'default');
    cycles text[];
    n integer;
begin
    if coalesce(o, '') = '' or coalesce(uid, '') = '' then
        raise exception 'nocturne_forget_end_user needs an owner and an end user';
    end if;
    select coalesce(array_agg(cycle_id::text), '{}') into cycles from sleep_cycles
    where owner_id = o and role_id = r and end_user_id = uid;

    delete from memory_links where owner_id = o and role_id = r and end_user_id = uid;
    delete from memory_versions where owner_id = o and role_id = r and end_user_id = uid;
    -- memory_notes_no_delete (migration 001) blocks hard deletes unless this is on.
    perform set_config('nocturne.allow_delete', 'on', true);
    delete from memory_notes where owner_id = o and role_id = r and end_user_id = uid;
    get diagnostics n = row_count;
    perform set_config('nocturne.allow_delete', 'off', true);
    delete from sleep_cycles where owner_id = o and role_id = r and end_user_id = uid;
    delete from end_users where owner_id = o and role_id = r and id = uid;

    -- A failed cycle keeps its LangGraph checkpoint (state with episode text) for resume.
    if cardinality(cycles) > 0 then
        if to_regclass('checkpoint_writes') is not null then
            execute 'delete from checkpoint_writes where thread_id = any($1)' using cycles;
        end if;
        if to_regclass('checkpoint_blobs') is not null then
            execute 'delete from checkpoint_blobs where thread_id = any($1)' using cycles;
        end if;
        if to_regclass('checkpoints') is not null then
            execute 'delete from checkpoints where thread_id = any($1)' using cycles;
        end if;
    end if;
    return n;
end
$$;
revoke all on function nocturne_forget_end_user(text) from public;
grant execute on function nocturne_forget_end_user(text) to nocturne_app;
