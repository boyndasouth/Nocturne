-- Roles: named configurations a person creates (like a Claude Project), each with its own
-- memory. A memory "space" is now (owner, role) instead of owner.
--
-- The app sets nocturne.role next to nocturne.owner on every scoped connection. With no role
-- set the role is 'default', so existing rows, current clients and the eval harness (which
-- connects unscoped) keep working unchanged. usage_daily stays keyed on the owner alone:
-- quotas are per person, not per role.

create table roles (
    owner_id text not null
        default coalesce(nullif(current_setting('nocturne.owner', true), ''), 'local'),
    id text not null,                         -- slug; 'default' always exists (row optional)
    name text not null check (length(name) between 1 and 60),
    instructions text not null default '' check (length(instructions) <= 2000),
    extraction_focus text not null default '' check (length(extraction_focus) <= 2000),
    decay_multiplier real not null default 1.0
        check (decay_multiplier between 0.25 and 4.0),
    archived_at timestamptz,                  -- roles are archived, never hard-deleted
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    primary key (owner_id, id),
    check (id ~ '^[a-z0-9][a-z0-9-]{0,39}$'),
    check (id <> 'default' or archived_at is null)
);
grant select, insert, update on roles to nocturne_app;
alter table roles enable row level security;
create policy own_rows on roles to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true))
    with check (owner_id = current_setting('nocturne.owner', true));

-- Every memory row also belongs to a role; existing rows go to 'default'.
alter table memory_notes    add column role_id text not null default 'default';
alter table memory_links    add column role_id text not null default 'default';
alter table memory_versions add column role_id text not null default 'default';
alter table sleep_cycles    add column role_id text not null default 'default';

-- New rows belong to whichever role the connection is acting for.
alter table memory_notes alter column role_id
    set default coalesce(nullif(current_setting('nocturne.role', true), ''), 'default');
alter table memory_links alter column role_id
    set default coalesce(nullif(current_setting('nocturne.role', true), ''), 'default');
alter table memory_versions alter column role_id
    set default coalesce(nullif(current_setting('nocturne.role', true), ''), 'default');
alter table sleep_cycles alter column role_id
    set default coalesce(nullif(current_setting('nocturne.role', true), ''), 'default');

-- Pinned notes (seed documents and the facts drawn from them) are never archived.
alter table memory_notes add column pinned boolean not null default false;

-- The role's decay multiplier scales every new note's τ. A function, because a column
-- default can't hold a subquery. No roles row (or an unscoped connection): 1×.
create function nocturne_role_tau(base real) returns real
language sql stable as $$
    select base * coalesce(
        (select r.decay_multiplier from roles r
         where r.owner_id = current_setting('nocturne.owner', true)
           and r.id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default')),
        1.0)
$$;
grant execute on function nocturne_role_tau(real) to nocturne_app;
alter table memory_notes alter column decay_tau_days set default nocturne_role_tau(30::real);

drop index memory_notes_owner;
create index memory_notes_space on memory_notes (owner_id, role_id, tier, status);
drop index sleep_cycles_one_running;
create unique index sleep_cycles_one_running on sleep_cycles (owner_id, role_id)
    where status = 'running';

-- Replace the four own_rows policies with owner AND role.
drop policy own_rows on memory_notes;
drop policy own_rows on memory_links;
drop policy own_rows on memory_versions;
drop policy own_rows on sleep_cycles;

create policy own_rows on memory_notes to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'));
create policy own_rows on memory_links to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'));
create policy own_rows on memory_versions to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'));
create policy own_rows on sleep_cycles to nocturne_app
    using (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'))
    with check (owner_id = current_setting('nocturne.owner', true)
           and role_id = coalesce(nullif(current_setting('nocturne.role', true), ''), 'default'));
