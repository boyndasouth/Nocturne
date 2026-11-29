import { useEffect, useRef, useState } from "react";
import { DEFAULT_ROLE, explain, type Role, type RoleFields } from "../api";
import { useApp } from "../lib";

const MAX_TEXT = 2000;
const DECAY_STEPS = [0.25, 0.5, 1, 2, 4];
const decayLabel = (m: number) =>
  m === 1 ? "Normal" : m < 1 ? `Faster (${m}×)` : `Slower (${m}×)`;

const blank: RoleFields = { name: "", instructions: "", extraction_focus: "", decay_multiplier: 1 };

/** Pick the role whose memory you're using. Each role has a memory of its own. */
export function RoleSwitcher(props: {
  roles: Role[];
  current: string;
  onChange: (id: string) => void;
  onManage: () => void;
  readOnly: boolean;
}) {
  if (props.readOnly && props.roles.length <= 1) return null;
  return (
    <div className="role-switch">
      <label>
        <span className="fine">Role</span>
        <select
          value={props.current}
          onChange={(e) => props.onChange(e.target.value)}
          aria-label="Role: each has its own memory"
        >
          {props.roles.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name}
            </option>
          ))}
        </select>
      </label>
      {!props.readOnly && (
        <button className="link-button" onClick={props.onManage}>
          Manage roles
        </button>
      )}
    </div>
  );
}

/** Create, edit and archive roles, and add documents to the current role's memory. */
export function RoleEditor(props: {
  roles: Role[];
  current: string;
  onChanged: (select?: string) => void;
  onClose: () => void;
}) {
  const { api, conn } = useApp();
  const ref = useRef<HTMLDialogElement>(null);
  const [editing, setEditing] = useState<string | null>(props.current); // null: new role
  const [fields, setFields] = useState<RoleFields>(blank);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) d.showModal();
  }, []);

  useEffect(() => {
    const r = props.roles.find((x) => x.id === editing);
    setFields(
      r
        ? {
            name: r.name,
            instructions: r.instructions,
            extraction_focus: r.extraction_focus,
            decay_multiplier: r.decay_multiplier,
          }
        : blank,
    );
    setError(null);
  }, [editing, props.roles]);

  const set = <K extends keyof RoleFields>(k: K, v: RoleFields[K]) =>
    setFields((f) => ({ ...f, [k]: v }));

  async function run(fn: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e) {
      setError(explain(e, conn));
    } finally {
      setBusy(false);
    }
  }

  const save = () =>
    run(async () => {
      const body = { ...fields, name: fields.name.trim() };
      if (editing === null) {
        const r = await api.createRole(body);
        setEditing(r.id);
        props.onChanged(r.id);
        setNotice(`Created ${r.name}. It starts with an empty memory.`);
      } else {
        await api.updateRole(editing, body);
        props.onChanged();
        setNotice("Saved.");
      }
    });

  const archive = () =>
    run(async () => {
      if (editing === null || editing === DEFAULT_ROLE) return;
      const name = fields.name || editing;
      if (!window.confirm(`Archive ${name}? Its memory is kept, but you can't use it any more.`))
        return;
      await api.archiveRole(editing);
      setEditing(DEFAULT_ROLE);
      props.onChanged(props.current === editing ? DEFAULT_ROLE : undefined);
      setNotice(`Archived ${name}.`);
    });

  const isDefault = editing === DEFAULT_ROLE;

  return (
    <dialog ref={ref} className="dialog dialog-wide" onClose={props.onClose}>
      <h2>Roles</h2>
      <p className="fine role-intro">
        Each role has its own instructions and its own memory: what you tell one role, the others
        never see.
      </p>
      <div className="role-tabs" role="tablist" aria-label="Roles">
        {props.roles.map((r) => (
          <button
            key={r.id}
            role="tab"
            aria-selected={editing === r.id}
            className="role-tab"
            onClick={() => setEditing(r.id)}
          >
            {r.name}
          </button>
        ))}
        <button
          role="tab"
          aria-selected={editing === null}
          className="role-tab"
          onClick={() => setEditing(null)}
        >
          + New role
        </button>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        <label>
          Name
          <input
            type="text"
            required
            maxLength={60}
            value={fields.name}
            onChange={(e) => set("name", e.target.value)}
            placeholder="Support agent"
          />
        </label>
        <label>
          Instructions
          <textarea
            rows={4}
            maxLength={MAX_TEXT}
            value={fields.instructions}
            onChange={(e) => set("instructions", e.target.value)}
            placeholder={
              isDefault
                ? "Empty: a study and research companion"
                : "Persona, tone and scope, e.g. You help customers set up Acme routers. Be brief and friendly."
            }
          />
          <span className="fine">
            Sets persona, tone and scope. It can't change how memory is cited, merged or kept.
          </span>
        </label>
        <label>
          What to remember
          <textarea
            rows={3}
            maxLength={MAX_TEXT}
            value={fields.extraction_focus}
            onChange={(e) => set("extraction_focus", e.target.value)}
            placeholder="e.g. Each customer's setup, the issues they hit and what fixed them"
          />
          <span className="fine">What the overnight sleep should pull out as facts.</span>
        </label>
        <label>
          How long memories last: {decayLabel(fields.decay_multiplier)}
          <input
            type="range"
            min={0}
            max={DECAY_STEPS.length - 1}
            step={1}
            value={Math.max(0, DECAY_STEPS.indexOf(fields.decay_multiplier))}
            onChange={(e) => set("decay_multiplier", DECAY_STEPS[Number(e.target.value)])}
          />
          <span className="fine">Applies to memories made from now on.</span>
        </label>
        {error && <p className="error">{error}</p>}
        {notice && <p className="fine">{notice}</p>}
        <div className="dialog-actions">
          {editing !== null && !isDefault && (
            <button type="button" className="ghost role-archive" disabled={busy} onClick={archive}>
              Archive
            </button>
          )}
          <span className="spacer" />
          <button type="button" className="ghost" onClick={props.onClose}>
            Close
          </button>
          <button type="submit" className="primary" disabled={busy || !fields.name.trim()}>
            {editing === null ? "Create role" : "Save role"}
          </button>
        </div>
      </form>

      {editing !== null && editing === props.current && <AddDocument />}
    </dialog>
  );
}

/** Ingest a document into the current role's shared memory (every end user's recall reads
 * it), optionally pinned (never forgotten). */
function AddDocument() {
  const { roleApi: api, conn, bump } = useApp();
  const [text, setText] = useState("");
  const [source, setSource] = useState("");
  const [pinned, setPinned] = useState(true);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  async function readFile(f: File | undefined) {
    if (!f) return;
    setText(await f.text());
    if (!source) setSource(f.name);
  }

  async function add() {
    setBusy(true);
    setMsg(null);
    try {
      const r = await api.ingest(text, { source: source.trim(), pinned });
      setMsg({
        ok: true,
        text: `Added in ${r.episode_ids.length} part${r.episode_ids.length === 1 ? "" : "s"}. It becomes facts at the next sleep.`,
      });
      setText("");
      setSource("");
      bump();
    } catch (e) {
      setMsg({ ok: false, text: explain(e, conn) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <form
      className="add-doc"
      onSubmit={(e) => {
        e.preventDefault();
        void add();
      }}
    >
      <h3>Add a document to this role</h3>
      <label>
        Text
        <textarea
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste notes, a FAQ or a manual, or choose a text file below"
        />
      </label>
      <div className="add-doc-row">
        <input
          type="file"
          accept=".txt,.md,.markdown,.csv,text/plain"
          onChange={(e) => void readFile(e.target.files?.[0])}
          aria-label="Read a text file"
        />
        <input
          type="text"
          value={source}
          maxLength={200}
          onChange={(e) => setSource(e.target.value)}
          placeholder="Source name (optional)"
        />
      </div>
      <label className="check">
        <input type="checkbox" checked={pinned} onChange={(e) => setPinned(e.target.checked)} />
        <span>
          Pin it
          <span className="fine">
            Never forget this document or the facts drawn from it, however long it goes unused.
          </span>
        </span>
      </label>
      {msg && <p className={msg.ok ? "fine" : "error"}>{msg.text}</p>}
      <div className="dialog-actions">
        <button type="submit" className="ghost" disabled={busy || !text.trim()}>
          Add document
        </button>
      </div>
    </form>
  );
}
