import { useState } from "react";
import { explain, type ApiKeyCreated, type Client, type Connection, type Role } from "../api";
import { day, useLoad } from "../lib";

/** Account API keys: let another agent use this memory from a server (see sdk/python). */
export function Keys({ api, conn, roles }: { api: Client; conn: Connection; roles: Role[] }) {
  const keys = useLoad(() => api.keys(), [api]);
  const [name, setName] = useState("");
  const [roleId, setRoleId] = useState("");
  const [created, setCreated] = useState<ApiKeyCreated | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);

  async function create() {
    setBusy(true);
    setError(null);
    try {
      setCreated(await api.createKey(name.trim(), roleId || null));
      setName("");
      setCopied(false);
      keys.reload();
    } catch (e) {
      setError(explain(e, conn));
    } finally {
      setBusy(false);
    }
  }

  async function revoke(id: string) {
    try {
      await api.revokeKey(id);
      if (created?.id === id) setCreated(null);
      keys.reload();
    } catch (e) {
      setError(explain(e, conn));
    }
  }

  const active = (keys.data ?? []).filter((k) => !k.revoked);
  const roleName = (id: string | null) =>
    id === null ? "any role" : (roles.find((r) => r.id === id)?.name ?? id);

  return (
    <section className="keys" aria-labelledby="keys-title">
      <h3 id="keys-title">API keys</h3>
      <p className="fine">
        For your own agents: they keep their model and use this memory through <code>/recall</code>{" "}
        and <code>/remember</code>.
      </p>
      {created && (
        <div className="key-created" role="status">
          <p className="fine">Copy this key now. It won't be shown again.</p>
          <code>{created.key}</code>
          <button
            type="button"
            className="ghost"
            onClick={() => {
              void navigator.clipboard?.writeText(created.key).then(() => setCopied(true));
            }}
          >
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      )}
      {active.length > 0 && (
        <ul className="key-list">
          {active.map((k) => (
            <li key={k.id}>
              <span>
                {k.name} <span className="fine">({roleName(k.role_id)})</span>
                <span className="fine key-meta">
                  {k.prefix}… · {k.last_used_at ? `used ${day(k.last_used_at)}` : "never used"}
                </span>
              </span>
              <button type="button" className="link-button" onClick={() => void revoke(k.id)}>
                Revoke
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="key-new">
        <input
          type="text"
          value={name}
          maxLength={60}
          onChange={(e) => setName(e.target.value)}
          placeholder="Key name, e.g. support bot"
          aria-label="New key name"
        />
        <select value={roleId} onChange={(e) => setRoleId(e.target.value)} aria-label="Role">
          <option value="">Any role</option>
          {roles.map((r) => (
            <option key={r.id} value={r.id}>
              Only {r.name}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="ghost"
          disabled={busy || !name.trim()}
          onClick={() => void create()}
        >
          Create key
        </button>
      </div>
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
