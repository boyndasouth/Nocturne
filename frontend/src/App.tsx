import { useCallback, useEffect, useMemo, useState } from "react";
import { authEnabled, demoActive, setDemo, supabase, type Session } from "./auth";
import { SignIn } from "./components/SignIn";
import { ApiError, client, DEFAULT_ROLE, loadConnection, saveConnection, type Connection } from "./api";
import { Ctx, plural, store, stored, useHashRoute, useLoad } from "./lib";
import { Keys } from "./components/Keys";
import { Settings } from "./components/Settings";
import { RoleEditor, RoleSwitcher } from "./components/Roles";
import { EndUserPicker } from "./components/EndUsers";
import { Chat } from "./views/Chat";
import { MemoryView } from "./views/Memory";
import { Nights } from "./views/Nights";

const NAV = [
  { route: "chat", label: "Chat", hint: "Ask about anything you've told it" },
  { route: "memory", label: "Memory", hint: "What it knows about you, and how it connects" },
  { route: "nights", label: "Nights", hint: "What each sleep cycle changed" },
] as const;

/** undefined while the stored session is being read, null when signed out. */
function useSession(): Session | null | undefined {
  const [session, setSession] = useState<Session | null | undefined>(authEnabled ? undefined : null);
  useEffect(() => {
    if (!supabase) return;
    void supabase.auth.getSession().then(({ data }) => setSession(data.session));
    const { data } = supabase.auth.onAuthStateChange((_event, s) => setSession(s));
    return () => data.subscription.unsubscribe();
  }, []);
  return session;
}

function useDemo(): boolean {
  const [demo, setDemoState] = useState(demoActive);
  useEffect(() => {
    const on = () => setDemoState(demoActive());
    window.addEventListener("nocturne-demo", on);
    return () => window.removeEventListener("nocturne-demo", on);
  }, []);
  return demo;
}

export default function App() {
  const session = useSession();
  const demo = useDemo();
  if (authEnabled && session === undefined) return null;
  if (authEnabled && !session) return demo ? <Workspace key="demo" email={null} demo /> : <SignIn />;
  // A fresh workspace per account, so nothing on screen carries over between people.
  return <Workspace key={session?.user.id ?? "local"} email={session?.user.email ?? null} />;
}

const ROLE_KEY = "nocturne.role";

async function signOut() {
  try {
    for (const k of Object.keys(sessionStorage))
      if (k === "nocturne.chat" || k.startsWith("nocturne.chat.")) sessionStorage.removeItem(k);
  } catch {
    // nothing stored
  }
  await supabase?.auth.signOut();
}

function Workspace({ email, demo = false }: { email: string | null; demo?: boolean }) {
  const [conn, setConn] = useState<Connection>(loadConnection);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [dev, setDev] = useState(() => stored("nocturne.dev") === "1");
  const [role, setRoleState] = useState(() => (demo ? DEFAULT_ROLE : stored(ROLE_KEY) || DEFAULT_ROLE));
  const [rolesOpen, setRolesOpen] = useState(false);
  // Whose memory inside the role: "" is the role's shared memory. Not stored: an end
  // user's memory is someone else's, so each visit starts on the shared memory.
  const [endUser, setEndUser] = useState("");
  const [parts, go] = useHashRoute();
  const account = useMemo(() => client(conn, () => void signOut()), [conn]);
  const roleApi = useMemo(() => client(conn, () => void signOut(), role), [conn, role]);
  const api = useMemo(
    () => client(conn, () => void signOut(), role, endUser),
    [conn, role, endUser],
  );
  const section = parts[0] ?? "chat";
  const setRole = useCallback(
    (id: string) => {
      setRoleState(id);
      setEndUser(""); // end users belong to one role
      if (!demo) store(ROLE_KEY, id);
    },
    [demo],
  );

  const openNote = useCallback((id: string) => go(`memory/${id}`), [go]);
  const bump = useCallback(() => setRefreshKey((k) => k + 1), []);
  const me = useLoad(() => account.me(), [account, refreshKey]);
  const readOnly = demo || (me.data?.demo ?? false);
  const [rolesKey, setRolesKey] = useState(0);
  const roles = useLoad(() => account.roles(), [account, rolesKey]);
  const [usersKey, setUsersKey] = useState(0);
  const users = useLoad(
    () => (readOnly ? Promise.resolve(null) : roleApi.users()),
    [roleApi, readOnly, usersKey, refreshKey],
  );
  const ctx = useMemo(
    () => ({
      api, conn, go, openNote, refreshKey, bump, dev, me: me.data, readOnly, role, endUser, roleApi,
    }),
    [api, conn, go, openNote, refreshKey, bump, dev, me.data, readOnly, role, endUser, roleApi],
  );

  const stats = useLoad(() => api.stats(), [api, refreshKey]);
  const s = stats.data;

  // A stored role that was archived (or belongs to another backend): back to Default.
  // The backend's answer decides, not the role list: a role just created isn't in it yet.
  useEffect(() => {
    const gone = stats.error instanceof ApiError && [404, 410].includes(stats.error.status);
    if (role !== DEFAULT_ROLE && gone) setRole(DEFAULT_ROLE);
  }, [stats.error, role, setRole]);

  return (
    <Ctx.Provider value={ctx}>
      <div className="shell">
        <aside className="rail">
          <a className="wordmark" href="#/chat" aria-label="Nocturne home">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M15.2 3.2a8.6 8.6 0 1 0 5.6 13.6A7 7 0 0 1 15.2 3.2z" />
            </svg>
            Nocturne
          </a>
          {roles.data && (
            <RoleSwitcher
              roles={roles.data}
              current={role}
              onChange={setRole}
              onManage={() => setRolesOpen(true)}
              readOnly={readOnly}
            />
          )}
          {users.data && (
            <EndUserPicker
              users={users.data.users}
              current={endUser}
              onChange={setEndUser}
              onForgotten={() => {
                setUsersKey((k) => k + 1);
                bump();
              }}
              api={roleApi}
              conn={conn}
              readOnly={readOnly}
            />
          )}
          <nav aria-label="Sections">
            {NAV.map((n) => (
              <a
                key={n.route}
                href={`#/${n.route}`}
                className="nav-item"
                aria-current={section === n.route ? "page" : undefined}
                title={n.hint}
              >
                {n.label}
              </a>
            ))}
          </nav>
          <div className="rail-foot">
            {s ? (
              <dl className="tally">
                <div>
                  <dt>Current facts</dt>
                  <dd>{s.notes.fact.active.toLocaleString()}</dd>
                </div>
                <div>
                  <dt>Outdated</dt>
                  <dd>{s.notes.fact.superseded.toLocaleString()}</dd>
                </div>
                <div>
                  <dt>Themes</dt>
                  <dd>{s.notes.theme.active.toLocaleString()}</dd>
                </div>
                <div>
                  <dt>Nights slept</dt>
                  <dd>{s.cycles.toLocaleString()}</dd>
                </div>
                {s.pending_episodes > 0 && (
                  <p className="pending">
                    {plural(s.pending_episodes, "turn")} waiting for the next sleep
                  </p>
                )}
              </dl>
            ) : stats.error ? (
              <p className="rail-error">Not connected</p>
            ) : null}
            {email && (
              <p className="account" title={email}>
                {email}
              </p>
            )}
            <div className="rail-links">
              <button className="link-button" onClick={() => setSettingsOpen(true)}>
                Settings
              </button>
              {authEnabled && !demo && (
                <button className="link-button" onClick={() => void signOut()}>
                  Sign out
                </button>
              )}
              {demo && (
                <button className="link-button" onClick={() => setDemo(false)}>
                  Sign in
                </button>
              )}
            </div>
          </div>
        </aside>

        <main className={`stage ${demo ? "has-banner" : ""}`}>
          {demo && (
            <div className="demo-banner" role="note">
              <p>
                You're exploring a demo memory: three months of a student's conversations, tidied up
                over three nights. It's read-only.
              </p>
              <button className="primary" onClick={() => setDemo(false)}>
                Sign in to build your own
              </button>
            </div>
          )}
          {/* Remount per memory space: nothing on screen carries over from another's. */}
          <div className="stage-view" key={`${role}/${endUser}`}>
            {section === "memory" ? (
              <MemoryView selected={parts[1] ?? null} />
            ) : section === "nights" ? (
              <Nights selected={parts[1] ?? null} />
            ) : (
              <Chat />
            )}
          </div>
        </main>
      </div>
      {rolesOpen && roles.data && (
        <RoleEditor
          roles={roles.data}
          current={role}
          onClose={() => setRolesOpen(false)}
          onChanged={(select) => {
            setRolesKey((k) => k + 1);
            if (select) setRole(select);
          }}
        />
      )}
      {settingsOpen && (
        <Settings
          value={conn}
          dev={dev}
          onClose={() => setSettingsOpen(false)}
          onSave={(c, d) => {
            saveConnection(c);
            setConn(c);
            setDev(d);
            store("nocturne.dev", d ? "1" : "0");
            setSettingsOpen(false);
          }}
        >
          {authEnabled && !readOnly && roles.data && (
            <Keys api={account} conn={conn} roles={roles.data} />
          )}
        </Settings>
      )}
    </Ctx.Provider>
  );
}
