import { useSignal } from "@preact/signals"
import { queryClient, useQuery } from "@shopg41/ui"
import { serviceFetch } from "./pyApi"

interface PromotionRow {
  id: string
  at: string
  candidate_id: string
  kind: "homeo" | "mappo"
  branch: string
  env?: string
  label: string
  target_artifact: string
  backup: string
  diff?: {
    totalWeights?: number
    changedWeights?: number
    maxAbsDelta?: number
    l2Delta?: number
  }
  eval?: Record<string, unknown> | null
  rolled_back?: boolean
  rolled_back_at?: string
}

function evalSummary(evalResult: Record<string, unknown> | null | undefined): string {
  if (!evalResult) return "no eval recorded"
  if (typeof evalResult.metric === "string") {
    return `${evalResult.metric} ${Number(evalResult.value ?? 0).toFixed(3)}${
      evalResult.reference !== null && evalResult.reference !== undefined
        ? ` · ref ${Number(evalResult.reference).toFixed(3)}`
        : ""
    }`
  }
  if (typeof evalResult.pass_rate === "number") {
    return `${(evalResult.pass_rate * 100).toFixed(1)}% pass · ${evalResult.passes ?? 0}/${evalResult.attempts ?? 0}`
  }
  return "evaluated"
}

interface ReviewCandidate {
  id: string
  kind: "homeo" | "mappo"
  branch: string
  label: string
  created_at: string
  promoted_at?: string
  review?: { decision: "approved" | "rejected"; note: string; at: string }
  eval?: Record<string, unknown> | null
}

export function PromotionsView() {
  const query = useQuery<PromotionRow[]>(() => ({
    queryKey: ["playground-promotions"],
    queryFn: async () => {
      const response = await serviceFetch("/api/playground/promotions")
      if (!response.ok) throw new Error(`Failed to load promotions (${response.status})`)
      return (await response.json()) as PromotionRow[]
    },
  }))
  const candidatesQuery = useQuery<ReviewCandidate[]>(() => ({
    queryKey: ["playground-review-queue"],
    queryFn: async () => {
      const response = await serviceFetch("/api/playground/candidates")
      if (!response.ok) throw new Error(`Failed to load candidates (${response.status})`)
      return (await response.json()) as ReviewCandidate[]
    },
  }))
  const confirmId = useSignal<string | null>(null)
  const busy = useSignal(false)
  const error = useSignal<string | null>(null)
  const notes = useSignal<Record<string, string>>({})
  const reviewBusy = useSignal<string | null>(null)
  const rows = query.data.value ?? []
  const queue = (candidatesQuery.data.value ?? []).filter((item) => item.eval && !item.promoted_at)

  const review = async (id: string, decision: "approved" | "rejected") => {
    reviewBusy.value = id
    error.value = null
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}/review`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ decision, note: notes.value[id] ?? "" }),
      })
      const body = (await response.json()) as { error?: string }
      if (!response.ok) throw new Error(body.error ?? `review failed (${response.status})`)
      await queryClient.invalidateQueries({ queryKey: ["playground-review-queue"] })
    } catch (err) {
      error.value = (err as Error).message
    } finally {
      reviewBusy.value = null
    }
  }

  const rollback = async (id: string) => {
    busy.value = true
    error.value = null
    try {
      const response = await serviceFetch(`/api/playground/promotions/${id}/rollback`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ confirm: true }),
      })
      const body = (await response.json()) as { error?: string }
      if (!response.ok) throw new Error(body.error ?? `rollback failed (${response.status})`)
      confirmId.value = null
      await queryClient.invalidateQueries({ queryKey: ["playground-promotions"] })
      void queryClient.invalidateQueries({ queryKey: ["las-dashboard"] })
    } catch (err) {
      error.value = (err as Error).message
    } finally {
      busy.value = false
    }
  }

  return (
    <div class="view-stack">
      <div class="hero-line">
        <div>
          <span class="eyebrow">playground · audit trail</span>
          <h2>Promotions</h2>
          <p class="muted">
            Every candidate promotion with its weight diff and backup. Rollback restores the saved backup and snapshots
            the current file first.
          </p>
        </div>
        <button
          type="button"
          class="btn ghost"
          onClick={() => void queryClient.invalidateQueries({ queryKey: ["playground-promotions"] })}
        >
          Refresh
        </button>
      </div>

      {query.error.value ? (
        <section class="panel">
          <p class="empty">Could not load promotions. {query.error.value.message}</p>
        </section>
      ) : null}
      {error.value ? <p class="muted small down-text">{error.value}</p> : null}

      <section class="panel">
        <div class="panel-head">
          <div>
            <span class="eyebrow">human-in-the-loop gate</span>
            <h3>Review queue</h3>
            <p class="muted small">
              Evaluated candidates need explicit approval before <code>Promote…</code> is enabled in the lab.
            </p>
          </div>
          <span class="status-pill neutral">{queue.length} awaiting</span>
        </div>
        {queue.length === 0 ? (
          <p class="empty">No evaluated candidates awaiting review.</p>
        ) : (
          <div class="eval-list">
            {queue.map((item) => (
              <div class="eval-row" key={item.id}>
                <div class="eval-row-head">
                  <strong>
                    {item.label} <span class="muted small">· {item.kind} · {item.branch}</span>
                  </strong>
                  <span
                    class={`status-pill ${
                      item.review?.decision === "approved"
                        ? "active"
                        : item.review?.decision === "rejected"
                          ? "rejected"
                          : "evaluated"
                    }`}
                  >
                    {item.review?.decision ?? "pending"}
                  </span>
                </div>
                <div class="eval-values">
                  <span>eval: {evalSummary(item.eval)}</span>
                  <span>candidate {item.id}</span>
                  <span>{item.created_at.slice(0, 16).replace("T", " ")}</span>
                </div>
                <div class="review-row">
                  <input
                    class="search-input"
                    placeholder="Review note (optional)…"
                    value={notes.value[item.id] ?? item.review?.note ?? ""}
                    onInput={(event) => {
                      notes.value = { ...notes.value, [item.id]: (event.target as HTMLInputElement).value }
                    }}
                  />
                  <button
                    type="button"
                    class="btn"
                    disabled={reviewBusy.value === item.id}
                    onClick={() => void review(item.id, "approved")}
                  >
                    Approve
                  </button>
                  <button
                    type="button"
                    class="btn ghost"
                    disabled={reviewBusy.value === item.id}
                    onClick={() => void review(item.id, "rejected")}
                  >
                    Reject
                  </button>
                  {item.review?.decision === "approved" ? (
                    <a class="btn ghost" href="#/playground">
                      Open lab to promote
                    </a>
                  ) : null}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <section>
        <div class="panel-head">
          <div>
            <span class="eyebrow">promotion ledger</span>
            <h3>Promotion history</h3>
          </div>
        </div>
        {rows.length === 0 && !query.isLoading.value ? (
        <section class="panel">
          <p class="empty">No promotions recorded yet. Promote an evaluated candidate from the Weights lab.</p>
        </section>
      ) : (
        <div class="eval-list">
          {rows.map((row) => (
            <article class="panel promotion-card" key={row.id}>
              <div class="panel-head">
                <div>
                  <span class="eyebrow">
                    {row.kind} · {row.branch} · {row.at.slice(0, 16).replace("T", " ")}
                  </span>
                  <h3>{row.label}</h3>
                  <div class="branch-artifact">{row.target_artifact}</div>
                </div>
                <span class={`status-pill ${row.rolled_back ? "rejected" : "promoted"}`}>
                  {row.rolled_back ? "rolled back" : "live"}
                </span>
              </div>
              <div class="eval-values">
                <span>eval: {evalSummary(row.eval)}</span>
                <span>changed weights: {row.diff?.changedWeights ?? "—"} / {row.diff?.totalWeights ?? "—"}</span>
                <span>max |Δ|: {row.diff?.maxAbsDelta ?? "—"}</span>
                <span>L2 Δ: {row.diff?.l2Delta ?? "—"}</span>
                <span>backup: {row.backup}</span>
                {row.rolled_back_at ? (
                  <span>rolled back {row.rolled_back_at.slice(0, 16).replace("T", " ")}</span>
                ) : null}
              </div>
              {row.rolled_back ? null : confirmId.value === row.id ? (
                <div class="promotion-confirm">
                  <span class="muted small">
                    Restore backup over <code>{row.target_artifact}</code>? Current weights are backed up first.
                  </span>
                  <div class="filter-row">
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={busy.value}
                      onClick={() => {
                        confirmId.value = null
                      }}
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      class="btn"
                      disabled={busy.value}
                      onClick={() => void rollback(row.id)}
                    >
                      {busy.value ? "Rolling back…" : "Confirm rollback"}
                    </button>
                  </div>
                </div>
              ) : (
                <div class="filter-row">
                  <button
                    type="button"
                    class="btn ghost"
                    disabled={busy.value}
                    onClick={() => {
                      confirmId.value = row.id
                    }}
                  >
                    Rollback…
                  </button>
                </div>
              )}
            </article>
          ))}
        </div>
      )}
      </section>
    </div>
  )
}
