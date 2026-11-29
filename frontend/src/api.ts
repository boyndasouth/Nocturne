// Typed client for the Nocturne backend. Shapes mirror backend/app/api/*.py.
import { accessToken, authEnabled, demoActive } from "./auth";

export type Tier = "episode" | "fact" | "theme";
export type Status = "active" | "superseded" | "archived" | "forgotten";
export type LinkType =
  | "related"
  | "elaborates"
  | "example_of"
  | "caused_by"
  | "supersedes"
  | "summarizes";

export interface Note {
  id: string;
  tier: Tier;
  status: Status;
  content: string;
  keywords: string[];
  strength: number;
  access_count: number;
  last_accessed: string | null;
  valid_from: string;
  valid_to: string | null;
  recorded_at: string;
  version: number;
  source_count: number;
  /** Never forgotten: a pinned document, or a fact drawn from one. */
  pinned?: boolean;
}

export interface NotePage {
  items: Note[];
  total: number;
  limit: number;
  offset: number;
}

export interface HistoryEntry {
  version: number;
  content: string;
  status: Status;
  valid_from: string | null;
  valid_to: string | null;
  strength: number | null;
  source_count: number | null;
  ended: { cycle_id: string | null; cycle_clock: string | null; at: string; reason: string | null } | null;
}

export interface NoteLink {
  link_type: LinkType;
  direction: "out" | "in";
  weight: number;
  created_by_cycle: string | null;
  other: Note;
}

export interface NoteDetail {
  note: Note;
  created_by_cycle: string | null;
  history: HistoryEntry[];
  links: NoteLink[];
  sources: Note[];
}

export interface Edge {
  src_id: string;
  dst_id: string;
  link_type: LinkType;
  weight: number;
  created_by_cycle: string | null;
}

export interface Graph {
  nodes: Note[];
  edges: Edge[];
  total: number;
}

export interface Stats {
  notes: Record<Tier, Record<Status, number>>;
  links: number;
  cycles: number;
  pending_episodes: number;
}

export interface Cycle {
  cycle_id: string;
  status: "running" | "succeeded" | "failed";
  started_at: string;
  finished_at: string | null;
  clock: string;
  episodes_processed: number;
  facts_created: number;
  merges: number;
  supersessions: number;
  links_created: number;
  themes_created: number;
  themes_updated: number;
  audit_score: number | null;
  audit_items: number;
  archived: number;
  tokens_used: number;
  llm_calls: number;
  attempts: number;
  error: string | null;
}

export type EditKind = "superseded" | "archived" | "theme_updated" | "merged" | "edited";

export interface CycleEdit {
  note_id: string;
  tier: Tier;
  kind: EditKind;
  version: number;
  reason: string | null;
  before: string;
  after: string;
  status_now: Status;
}

export interface AuditVerdict {
  item: number;
  kind: string;
  verdict: "good" | "questionable" | "wrong";
  note: string;
}

export interface CycleChanges {
  cycle_id: string;
  clock: string;
  created: Note[];
  episodes: Note[];
  edits: CycleEdit[];
  episodes_forgotten: number;
  links: {
    src_id: string;
    dst_id: string;
    link_type: LinkType;
    weight: number;
    src_content: string;
    dst_content: string;
  }[];
  audit: { by_kind?: Record<string, number>; verdicts?: AuditVerdict[]; error?: string } | null;
}

export interface ChatResponse {
  answer: string;
  citations: { ref: string; note_id: string }[];
  retrieved: { id: string; tier: Tier; score: number; preview: string }[];
  episode_id: string;
  trace?: AnswerTrace;
  chats_left?: number | null;
}

export interface ForgetResult {
  note_id: string;
  turns_forgotten: number;
  themes: { id: string; content: string }[];
}

export interface SleepResponse {
  status: "nothing_to_do" | "started" | "succeeded" | "failed";
  resumed: boolean;
  cycle: Cycle | null;
}

export interface MemoryTrace {
  id: string;
  tier: Tier;
  status: Status;
  content: string;
  valid_from: string;
  valid_to: string | null;
  score: number;
  semantic: number;
  keyword: number;
  recency: number;
  via: "search" | "theme" | "link" | "fallback" | string;
  ref: string | null;
  cited: boolean;
}

export interface AnswerTrace {
  model: string;
  fallback?: boolean;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  memories: MemoryTrace[];
  recent_turns: number;
  history_notes: number;
  messages: { role: string; content: string }[];
}

export interface Me {
  auth_mode: "none" | "supabase";
  owner: string;
  email: string | null;
  demo: boolean;
  chats_left: number | null;
  chats_per_day: number | null;
  sleeps_left: number | null;
  sleeps_per_day: number | null;
}

export interface Role {
  id: string;
  name: string;
  instructions: string;
  extraction_focus: string;
  decay_multiplier: number;
  archived: boolean;
  created_at: string | null;
}

export type RoleFields = Pick<Role, "name" | "instructions" | "extraction_focus" | "decay_multiplier">;

export const DEFAULT_ROLE = "default";

/** An end user of an app built on a role, with their own memory (X-Nocturne-User). */
export interface EndUser {
  id: string;
  created_at: string | null;
  notes: number;
  facts: number;
  pending: number;
  last_at: string | null;
}

/** An account API key, for the user's own agents (POST /recall, /remember). */
export interface ApiKey {
  id: string;
  name: string;
  role_id: string | null;
  prefix: string;
  created_at: string;
  last_used_at: string | null;
  revoked: boolean;
}

export interface ApiKeyCreated extends ApiKey {
  /** The key itself: shown once. */
  key: string;
}

// --- connection settings ------------------------------------------------------------------

const KEY = "nocturne.connection";

export interface Connection {
  url: string;
  apiKey: string;
}

const defaultUrl = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000";

export function loadConnection(): Connection {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const c = JSON.parse(raw) as Partial<Connection>;
      return { url: c.url || defaultUrl, apiKey: c.apiKey ?? "" };
    }
  } catch {
    // storage blocked: fall through to defaults
  }
  return { url: defaultUrl, apiKey: "" };
}

export function saveConnection(c: Connection): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(c));
  } catch {
    // not persisted; still used for this visit
  }
}

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const sentence = (s: string) => `${s.charAt(0).toUpperCase()}${s.slice(1)}${/[.!?]$/.test(s) ? "" : "."}`;

export function explain(err: unknown, conn: Connection): string {
  if (err instanceof ApiError) {
    if (err.status === 401)
      return authEnabled
        ? "Your session has ended. Sign in again."
        : "The API key was refused. Enter the backend's API_KEY in Settings.";
    if (err.status === 403 || err.status === 429) return sentence(err.message);
    if (err.status === 404) return "Not found. It may belong to a different role or database.";
    if (err.status === 410) return sentence(err.message);
    if (err.status === 409) return sentence(err.message);
    if (err.status === 503) return sentence(err.message);
    if (err.status === 502) return `The backend couldn't reach its language model: ${err.message}`;
    return `The backend answered ${err.status}: ${err.message}`;
  }
  return `Can't reach the backend at ${conn.url}. Check the URL in Settings, that the server is running, and that CORS_ORIGINS includes ${window.location.origin}.`;
}

/** `role`: whose memory every call reads and writes (the X-Nocturne-Role header).
 * `endUser`: one end user's memory inside the role (X-Nocturne-User); "" is the role's
 * shared memory. */
export function client(
  conn: Connection,
  onUnauthorized?: () => void,
  role: string = DEFAULT_ROLE,
  endUser = "",
) {
  const base = conn.url.replace(/\/+$/, "");

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (authEnabled) {
      const token = await accessToken();
      if (token) headers.Authorization = `Bearer ${token}`;
      else if (demoActive()) headers["X-Nocturne-Demo"] = "1";
    } else if (conn.apiKey) headers["X-API-Key"] = conn.apiKey;
    if (role !== DEFAULT_ROLE) headers["X-Nocturne-Role"] = role;
    if (endUser) headers["X-Nocturne-User"] = endUser;
    if (init?.body) headers["Content-Type"] = "application/json";
    const res = await fetch(base + path, { ...init, headers });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = (await res.json()) as { detail?: unknown };
        if (typeof body.detail === "string") detail = body.detail;
      } catch {
        // not JSON
      }
      if (res.status === 401 && authEnabled && !demoActive()) onUnauthorized?.();
      throw new ApiError(res.status, detail);
    }
    return (await res.json()) as T;
  }

  const qs = (p: Record<string, string | number | undefined>) => {
    const s = new URLSearchParams();
    for (const [k, v] of Object.entries(p)) if (v !== undefined && v !== "") s.set(k, String(v));
    const out = s.toString();
    return out ? `?${out}` : "";
  };

  return {
    me: () => request<Me>("/me"),
    stats: () => request<Stats>("/memory/stats"),
    notes: (p: { tier?: string; status?: string; q?: string; limit?: number; offset?: number }) =>
      request<NotePage>(`/memory/notes${qs(p)}`),
    note: (id: string) => request<NoteDetail>(`/memory/notes/${id}`),
    graph: (p: { tier?: string; status?: string; limit?: number }) =>
      request<Graph>(`/memory/graph${qs(p)}`),
    cycles: (limit = 100) => request<Cycle[]>(`/sleep/cycles${qs({ limit })}`),
    cycle: (id: string) => request<Cycle>(`/sleep/cycles/${id}`),
    changes: (id: string) => request<CycleChanges>(`/sleep/cycles/${id}/changes`),
    chat: (message: string) =>
      request<ChatResponse>("/chat", { method: "POST", body: JSON.stringify({ message }) }),
    sleep: () => request<SleepResponse>("/sleep", { method: "POST" }),
    correct: (id: string, content: string) =>
      request<Note>(`/memory/notes/${id}/correct`, {
        method: "POST",
        body: JSON.stringify({ content }),
      }),
    forget: (id: string) => request<ForgetResult>(`/memory/notes/${id}/forget`, { method: "POST" }),
    ingest: (text: string, opts: { source?: string; pinned?: boolean } = {}) =>
      request<{ episode_ids: string[] }>("/ingest", {
        method: "POST",
        body: JSON.stringify({ text, source: opts.source || null, pinned: opts.pinned ?? false }),
      }),
    roles: (includeArchived = false) =>
      request<Role[]>(`/roles${qs({ include_archived: includeArchived ? "true" : undefined })}`),
    createRole: (fields: RoleFields) =>
      request<Role>("/roles", { method: "POST", body: JSON.stringify(fields) }),
    updateRole: (id: string, fields: Partial<RoleFields>) =>
      request<Role>(`/roles/${id}`, { method: "PATCH", body: JSON.stringify(fields) }),
    archiveRole: (id: string) => request<Role>(`/roles/${id}/archive`, { method: "POST" }),
    keys: () => request<ApiKey[]>("/keys"),
    createKey: (name: string, roleId: string | null) =>
      request<ApiKeyCreated>("/keys", {
        method: "POST",
        body: JSON.stringify({ name, role_id: roleId }),
      }),
    revokeKey: (id: string) => request<ApiKey>(`/keys/${id}/revoke`, { method: "POST" }),
    users: () => request<{ users: EndUser[]; limit: number | null }>("/users"),
    forgetUser: (id: string) =>
      request<{ id: string; deleted_notes: number }>(`/users/${encodeURIComponent(id)}`, {
        method: "DELETE",
      }),
  };
}

export type Client = ReturnType<typeof client>;
