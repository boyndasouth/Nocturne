import { useState } from "react";
import { explain, type Client, type Connection, type EndUser } from "../api";
import { plural } from "../lib";

/** Pick whose memory to look at inside the role: the role's shared memory, or one end user
 * of an app built on it (X-Nocturne-User). Only shown once the role has end users. */
export function EndUserPicker(props: {
  users: EndUser[];
  current: string;
  onChange: (id: string) => void;
  onForgotten: () => void;
  api: Client;
  conn: Connection;
  readOnly: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const known = props.users.some((u) => u.id === props.current);
  if (props.users.length === 0 && !props.current) return null;

  async function forget() {
    const id = props.current;
    if (
      !window.confirm(
        `Permanently delete everything ${id} told this role? Their notes, history and sleep ` +
          "records are erased and can't be restored. The role's shared memory isn't touched.",
      )
    )
      return;
    setBusy(true);
    setError(null);
    try {
      await props.api.forgetUser(id);
      props.onChange("");
      props.onForgotten();
    } catch (err) {
      setError(explain(err, props.conn));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="role-switch">
      <label>
        <span className="fine">End user</span>
        <select
          value={props.current}
          onChange={(e) => props.onChange(e.target.value)}
          aria-label="End user: each has their own memory inside this role"
        >
          <option value="">Shared memory</option>
          {!known && props.current && <option value={props.current}>{props.current}</option>}
          {props.users.map((u) => (
            <option key={u.id} value={u.id}>
              {u.id} ({plural(u.facts, "fact")})
            </option>
          ))}
        </select>
      </label>
      {props.current && !props.readOnly && (
        <button className="link-button" onClick={() => void forget()} disabled={busy}>
          {busy ? "Erasing" : "Erase this user"}
        </button>
      )}
      {error && (
        <p className="error fine" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
