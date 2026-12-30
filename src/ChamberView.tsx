import { useComputed, useSignal, useSignalEffect } from "@preact/signals"
import { useRef } from "preact/hooks"
import { serviceFetch } from "./pyApi"
import { ArtCard, playMusic, speakArt, stopMusic, type ArtEntry } from "./ChamberArt"

interface AgentView {
  id: string
  name: string
  branch: string
  role: string
  job: string
  state: number
  traits: Record<string, number>
  affect: Record<string, number>
  idol: string | null
  diary: string[]
  taste?: {
    musicStyle: string
    writingStyle: string
    visualStyle: string
    scale: string
    key: number
    tempo: number
    performs: boolean
  }
  hobbies?: Record<string, number>
}

interface BranchStat {
  branch: string
  weight: number
  attempts: number
  passes: number
  rewardSum: number
}

interface WorkEntry {
  agent: string
  gen: number
  branch?: string
  mode?: string
  task: string
  passed: boolean
  reward: number
  pending?: boolean
  detail?: string
}

interface OracleEntry {
  gen: number
  agent: string
  question: string
  answer: string
  cached: boolean
}

interface GovernmentEntry {
  gen: number
  minister: string
  branch: string
  question: string
  answer: string
  score: number | null
  ms: number
  fast: boolean
}

interface ChamberData {
  id: string
  seed: string
  policy: string
  size: number
  gen: number
  llm: boolean
  workEnabled: boolean
  heldWeights: Record<string, number> | null
  weights: Record<string, number>
  branchStats: BranchStat[]
  agents: AgentView[]
  grid: number[][]
  activities: { id: string; act: string; target: string | null; line: string }[]
  diaries: { id: string; line: string }[]
  work: WorkEntry[]
  oracleLog: OracleEntry[]
  governmentLog: GovernmentEntry[]
  govThinking: { gen: number; minister: string; branch: string; question: string } | null
  art: ArtEntry[]
  totals: { transitions: number; rewardSum: number; passes: number; attempts: number }
}

const BRANCH_KEYS = [
  "gambling",
  "finance",
  "code",
  "math",
  "art",
  "social",
  "hobby",
  "ai_research",
  "allocator",
  "pacing",
  "world_simulation",
]
const AFFECT_KEYS = ["joy", "pain", "fear", "anger", "trust", "curiosity", "usefulness", "love", "pride", "envy"]
const ALL_AFFECTS = [
  "joy",
  "pain",
  "fear",
  "anger",
  "trust",
  "curiosity",
  "usefulness",
  "love",
  "pride",
  "envy",
  "boredom",
  "grief",
  "sensitivity",
  "egoism",
]
const EMOTION_BARS = ["joy", "love", "pride", "trust", "curiosity", "pain", "fear", "anger"]
const AFFECT_COLORS: Record<string, string> = {
  joy: "#d9a520",
  love: "#b23a7a",
  pride: "#7a4fb0",
  trust: "#1f4fb8",
  curiosity: "#1f8a9a",
  pain: "#b23a2e",
  fear: "#3b5b8c",
  anger: "#c23a1e",
  envy: "#6b8f1a",
  usefulness: "#1a7a4c",
  boredom: "#8a8f7a",
  grief: "#4b4f58",
  sensitivity: "#c26a8a",
  egoism: "#9a6a15",
}
const KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
const TRAIT_KEYS = ["honesty", "curiosity", "risk", "sociability"]
const BRANCH_COLORS: Record<string, string> = {}

function branchColor(branch: string): string {
  if (BRANCH_COLORS[branch]) return BRANCH_COLORS[branch]!
  const palette = ["#1f4fb8", "#0e6f6a", "#9a6a15", "#b23a2e", "#5b3fa8", "#3d6b2f", "#a44b7c", "#0f6f9a"]
  const index = Math.max(0, BRANCH_KEYS.indexOf(branch)) % palette.length
  BRANCH_COLORS[branch] = palette[index]!
  return BRANCH_COLORS[branch]!
}

function hexAlpha(hex: string, alpha: number): string {
  const value = hex.replace("#", "")
  const r = parseInt(value.slice(0, 2), 16)
  const g = parseInt(value.slice(2, 4), 16)
  const b = parseInt(value.slice(4, 6), 16)
  return `rgb(${r} ${g} ${b} / ${alpha})`
}

function dominantAffect(affect: Record<string, number>): { key: string; value: number } {
  let key = "joy"
  let value = -1
  for (const name of ALL_AFFECTS) {
    const next = affect[name] ?? 0
    if (next > value) {
      key = name
      value = next
    }
  }
  return { key, value: Math.max(0, value) }
}

function artKey(art: ArtEntry): string {
  return `${art.agent}-${art.gen}-${art.medium}-${art.path}`
}

type LlmRow = {
  id: string
  kind: "oracle" | "minister"
  gen: number
  who: string
  role: string
  question: string
  answer: string
  pending: boolean
  meta: string
}

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await serviceFetch(url, {
    headers: { "content-type": "application/json" },
    ...init,
  })
  const body = (await response.json().catch(() => ({}))) as { error?: string }
  if (!response.ok) throw new Error(body.error ?? `Request failed (${response.status})`)
  return body as T
}

function ChamberSliders({
  agent,
  onEdit,
}: {
  agent: AgentView
  onEdit: (group: "traits" | "affect", key: string, value: number) => void
}) {
  return (
    <div class="chamber-sliders">
      <div>
        <span class="eyebrow">traits</span>
        {TRAIT_KEYS.map((key) => (
          <label class="slider-row" key={key}>
            <span>{key}</span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.02"
              value={agent.traits[key] ?? 0}
              onInput={(event) => onEdit("traits", key, Number((event.target as HTMLInputElement).value))}
            />
            <strong>{(agent.traits[key] ?? 0).toFixed(2)}</strong>
          </label>
        ))}
      </div>
      <div>
        <span class="eyebrow">affect</span>
        {AFFECT_KEYS.filter((key) => key in agent.affect).map((key) => (
          <label class="slider-row" key={key}>
            <span>{key}</span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.02"
              value={agent.affect[key] ?? 0}
              onInput={(event) => onEdit("affect", key, Number((event.target as HTMLInputElement).value))}
            />
            <strong>{(agent.affect[key] ?? 0).toFixed(2)}</strong>
          </label>
        ))}
      </div>
    </div>
  )
}

export function ChamberView() {
  const chamber = useSignal<ChamberData | null>(null)
  const error = useSignal<string | null>(null)
  const busy = useSignal(false)
  const playing = useSignal(false)
  const selectedAgent = useSignal<string>("")
  const seed = useSignal("chamber-1")
  const size = useSignal(3)
  const policy = useSignal("affect")
  const speed = useSignal(1200)
  const llmOn = useSignal(true)
  const holdWeights = useSignal(true)
  const localWeights = useSignal<Record<string, number>>({})
  const playingArt = useSignal("")
  const pendingEdits = useRef<Map<string, { traits?: Record<string, number>; affect?: Record<string, number> }>>(
    new Map(),
  )
  const editTimer = useRef<number | undefined>(undefined)
  const artTimer = useRef<number | undefined>(undefined)

  const activeAgent = useComputed(() => {
    const data = chamber.value
    if (!data) return null
    return data.agents.find((agent) => agent.id === selectedAgent.value) ?? data.agents[0] ?? null
  })

  const llmRows = useComputed<LlmRow[]>(() => {
    const data = chamber.value
    if (!data) return []
    const rows: LlmRow[] = []
    if (data.govThinking) {
      rows.push({
        id: `gov-thinking-${data.govThinking.gen}-${data.govThinking.branch}`,
        kind: "minister",
        gen: data.govThinking.gen,
        who: data.govThinking.minister,
        role: data.govThinking.branch,
        question: data.govThinking.question,
        answer: "",
        pending: true,
        meta: "waiting…",
      })
    }
    for (const [index, entry] of data.oracleLog.entries()) {
      const pending = !entry.answer && !entry.cached
      rows.push({
        id: `oracle-${index}-${entry.gen}`,
        kind: "oracle",
        gen: entry.gen,
        who: entry.agent,
        role: "shared oracle",
        question: entry.question,
        answer: entry.answer,
        pending,
        meta: pending ? "waiting…" : entry.cached && !entry.answer ? "no answer" : entry.cached ? "cached" : "fresh",
      })
    }
    for (const [index, entry] of data.governmentLog.entries()) {
      rows.push({
        id: `gov-${index}-${entry.gen}`,
        kind: "minister",
        gen: entry.gen,
        who: entry.minister,
        role: `minister · ${entry.branch}`,
        question: entry.question,
        answer: entry.answer,
        pending: false,
        meta: `${entry.ms}ms${entry.fast ? "" : " · slow"}${entry.score !== null ? ` · score ${entry.score}` : ""}`,
      })
    }
    return rows
      .sort((a, b) => Number(b.pending) - Number(a.pending) || b.gen - a.gen)
      .slice(0, 18)
  })

  const artEntries = useComputed(() => (chamber.value?.art ?? []).slice(-6).reverse())

  const applySnapshot = (data: ChamberData) => {
    chamber.value = data
    if (!selectedAgent.value || !data.agents.some((agent) => agent.id === selectedAgent.value)) {
      selectedAgent.value = data.agents[0]?.id ?? ""
    }
    localWeights.value = { ...data.weights }
  }

  const create = async (opts?: { seed?: string; size?: number; policy?: string }) => {
    busy.value = true
    error.value = null
    stopArt()
    try {
      const data = await api<ChamberData>("/api/playground/society", {
        method: "POST",
        body: JSON.stringify({
          seed: opts?.seed ?? seed.value,
          size: opts?.size ?? size.value,
          policy: opts?.policy ?? policy.value,
          weights: localWeights.value,
          llm: llmOn.value,
          work: true,
        }),
      })
      applySnapshot(data)
      playing.value = false
      playingArt.value = ""
    } catch (err) {
      error.value = (err as Error).message
    } finally {
      busy.value = false
    }
  }

  useSignalEffect(() => {
    void Promise.resolve().then(() => create())
  })

  const step = async (steps: number) => {
    const current = chamber.value
    if (!current || busy.value) return
    busy.value = true
    error.value = null
    try {
      const data = await api<ChamberData>(`/api/playground/society/${current.id}/step`, {
        method: "POST",
        body: JSON.stringify({ steps, weights: localWeights.value }),
      })
      applySnapshot(data)
    } catch (err) {
      error.value = (err as Error).message
      playing.value = false
    } finally {
      busy.value = false
    }
  }

  const pushWeights = async () => {
    const current = chamber.value
    if (!current) return
    try {
      const data = await api<ChamberData>(`/api/playground/society/${current.id}/config`, {
        method: "POST",
        body: JSON.stringify({ weights: localWeights.value, holdWeights: holdWeights.value }),
      })
      chamber.value = data
    } catch (err) {
      error.value = (err as Error).message
    }
  }

  const flushEdits = async () => {
    const pending = pendingEdits.current
    if (pending.size === 0) return
    const agents = Array.from(pending.entries()).map(([id, groups]) => ({ id, ...groups }))
    pendingEdits.current = new Map()
    const current = chamber.value
    if (!current) return
    try {
      await api<ChamberData>(`/api/playground/society/${current.id}/config`, {
        method: "POST",
        body: JSON.stringify({ agents }),
      })
    } catch (err) {
      error.value = (err as Error).message
    }
  }

  const editAgent = (group: "traits" | "affect", key: string, value: number) => {
    const current = chamber.value
    const agent = activeAgent.value
    if (!current || !agent) return
    const updatedAgents = current.agents.map((item) =>
      item.id === agent.id ? { ...item, [group]: { ...item[group], [key]: value } } : item,
    )
    chamber.value = { ...current, agents: updatedAgents }
    const entry = pendingEdits.current.get(agent.id) ?? {}
    entry[group] = { ...entry[group], [key]: value }
    pendingEdits.current.set(agent.id, entry)
    if (editTimer.current) window.clearTimeout(editTimer.current)
    editTimer.current = window.setTimeout(() => {
      void flushEdits()
    }, 150)
  }

  const stopArt = () => {
    stopMusic()
    playingArt.value = ""
    if (artTimer.current) window.clearTimeout(artTimer.current)
    artTimer.current = undefined
  }

  const playArt = (art: ArtEntry) => {
    const key = artKey(art)
    if (playingArt.value === key) {
      stopArt()
      return
    }
    stopMusic()
    const duration = art.medium === "music" ? playMusic(art.content) : speakArt(art.content)
    if (duration === null) return
    playingArt.value = key
    if (artTimer.current) window.clearTimeout(artTimer.current)
    artTimer.current = window.setTimeout(() => {
      if (playingArt.value === key) playingArt.value = ""
      artTimer.current = undefined
    }, duration)
  }

  useSignalEffect(() => {
    return () => {
      if (editTimer.current) window.clearTimeout(editTimer.current)
      stopArt()
    }
  })

  // Refresh while an Oracle call is still in flight so answers stream in while paused too.
  useSignalEffect(() => {
    const data = chamber.value
    if (!data) return
    const oraclePending = data.oracleLog.some((entry) => !entry.answer && !entry.cached)
    if (!oraclePending && !data.govThinking) return
    const id = data.id
    const timer = window.setTimeout(() => {
      void api<ChamberData>(`/api/playground/society/${id}`)
        .then((fresh) => {
          if (chamber.value?.id === fresh.id) chamber.value = fresh
        })
        .catch(() => {})
    }, 600)
    return () => window.clearTimeout(timer)
  })

  useSignalEffect(() => {
    if (!playing.value) return
    const timer = window.setInterval(() => {
      void step(1)
    }, speed.value)
    return () => window.clearInterval(timer)
  })

  if (!chamber.value && error.value) {
    return (
      <section class="panel">
        <div class="panel-head">
          <div>
            <span class="eyebrow">agent chamber</span>
            <h3>Live chamber needs the local server</h3>
          </div>
        </div>
        <p class="muted">
          Start <code>bun server.ts</code> in <code>LAS_STACK/horo</code> (the Vite proxy forwards <code>/api</code> to
          it), then reload. Error: {error.value}
        </p>
        <button type="button" class="btn" onClick={() => void create()}>
          Retry
        </button>
      </section>
    )
  }

  const data = chamber.value
  if (!data) {
    return (
      <section class="panel">
        <p class="muted">Spinning up an offline chamber…</p>
      </section>
    )
  }
  const gridRows = data.grid
  const agentAt = (row: number, col: number) => data.agents[row * data.size + col]
  const passRate = data.totals.attempts ? data.totals.passes / data.totals.attempts : 0
  const agentName = (id: string) => data.agents.find((agent) => agent.id === id)?.name ?? id
  const activityById = new Map(data.activities.map((activity) => [activity.id, activity]))
  const workByAgent = new Map<string, WorkEntry>()
  for (const work of data.work) workByAgent.set(work.agent, work)
  const agentTaste = activeAgent.value?.taste

  return (
    <div class="chamber-grid">
      <div class="view-stack">
        <section class="panel chamber-controls">
          <div class="panel-head">
            <div>
              <span class="eyebrow">agent chamber · live simulation</span>
              <h3>Society step-through</h3>
              <p class="muted small">
                Gen {data.gen} · {data.agents.length} agents · {data.size}×{data.size} grid · {data.policy} policy
                {data.workEnabled ? " · work on" : " · work off"}
              </p>
            </div>
            <div class="filter-row">
              <span class={`live-badge ${playing.value ? "on" : ""}`}>
                <i />
                {playing.value ? "live" : "paused"}
              </span>
              <button type="button" class="btn" disabled={busy.value} onClick={() => void step(1)}>
                Step +1
              </button>
              <button type="button" class="btn" disabled={busy.value} onClick={() => void step(5)}>
                Step +5
              </button>
              <button
                type="button"
                class="btn"
                disabled={busy.value}
                onClick={() => {
                  playing.value = !playing.value
                }}
              >
                {playing.value ? "Pause" : "Play"}
              </button>
            </div>
          </div>
          <div class="control-row">
            <label class="control-field">
              <span class="eyebrow">seed</span>
              <input
                class="search-input"
                value={seed.value}
                onInput={(event) => {
                  seed.value = (event.target as HTMLInputElement).value
                }}
              />
            </label>
            <label class="control-field">
              <span class="eyebrow">grid</span>
              <select
                class="preset-select"
                value={String(size.value)}
                onChange={(event) => {
                  size.value = Number((event.target as HTMLSelectElement).value)
                }}
              >
                {[2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>
                    {n}×{n} ({n * n} agents)
                  </option>
                ))}
              </select>
            </label>
            <label class="control-field">
              <span class="eyebrow">policy</span>
              <select
                class="preset-select"
                value={policy.value}
                onChange={(event) => {
                  policy.value = (event.target as HTMLSelectElement).value
                }}
              >
                <option value="affect">affect</option>
                <option value="learned">learned</option>
              </select>
            </label>
            <label class="control-field">
              <span class="eyebrow">speed</span>
              <select
                class="preset-select"
                value={String(speed.value)}
                onChange={(event) => {
                  speed.value = Number((event.target as HTMLSelectElement).value)
                }}
              >
                <option value="2000">slow · 2s</option>
                <option value="1200">watch · 1.2s</option>
                <option value="600">fast · 0.6s</option>
                <option value="250">turbo · 0.25s</option>
              </select>
            </label>
            <label class="hold-toggle chamber-llm-toggle" title="Ministers consult every generation; shared oracle every 5th">
              <input
                type="checkbox"
                checked={llmOn.value}
                onChange={(event) => {
                  llmOn.value = (event.target as HTMLInputElement).checked
                }}
              />
              <span class="muted small">LLM</span>
            </label>
            <button
              type="button"
              class="btn"
              disabled={busy.value}
              onClick={() => void create({ seed: seed.value, size: size.value, policy: policy.value })}
            >
              New chamber
            </button>
          </div>
          {error.value ? <p class="muted small down-text">{error.value}</p> : null}
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">grid · live mood, work and activity</span>
              <h3>Chamber</h3>
            </div>
            <div class="metric-chips">
              <span class="metric-chip">
                <em>transitions</em> {data.totals.transitions}
              </span>
              <span class="metric-chip">
                <em>mean reward</em>{" "}
                {data.totals.transitions ? (data.totals.rewardSum / data.totals.transitions).toFixed(3) : "0.000"}
              </span>
            </div>
          </div>
          <div class="chamber-grid-view" style={{ gridTemplateColumns: `repeat(${data.size}, minmax(0, 1fr))` }}>
            {gridRows.map((row, ri) =>
              row.map((state, ci) => {
                const agent = agentAt(ri, ci)
                if (!agent) return <div class="chamber-cell empty" key={`${ri}-${ci}`} />
                const selected = agent.id === activeAgent.value?.id
                const activity = activityById.get(agent.id)
                const work = workByAgent.get(agent.name)
                const dominant = dominantAffect(agent.affect)
                const tint = AFFECT_COLORS[dominant.key] ?? "#1f4fb8"
                return (
                  <button
                    type="button"
                    key={agent.id}
                    class={`chamber-cell ${selected ? "selected" : ""} ${activity ? "active" : ""} ${
                      state === 1 ? "state-on" : "state-off"
                    }`}
                    style={{
                      borderColor: selected ? branchColor(agent.branch) : undefined,
                      background: `linear-gradient(145deg, ${hexAlpha(tint, 0.22)}, ${hexAlpha(branchColor(agent.branch), 0.08)} 55%, transparent 85%)`,
                    }}
                    onClick={() => {
                      selectedAgent.value = agent.id
                    }}
                    title={`${agent.name} · ${agent.branch} · ${agent.role}`}
                  >
                    <span class="chamber-cell-head">
                      <span class="chamber-avatar" style={{ background: branchColor(agent.branch) }}>
                        {agent.name.slice(0, 1)}
                      </span>
                      <span class="chamber-cell-title">
                        <strong>{agent.name.split(" ")[0]}</strong>
                        <span class="chamber-cell-branch">{agent.branch}</span>
                      </span>
                      <span
                        class="chamber-cell-state"
                        style={{ background: state === 1 ? tint : "var(--dim)" }}
                        title={`state ${state}`}
                      />
                    </span>
                    <span class="chamber-emotion-bars" aria-label="emotion spectrum">
                      {EMOTION_BARS.map((key) => (
                        <i
                          key={key}
                          style={{
                            height: `${Math.round(Math.max(0.08, agent.affect[key] ?? 0) * 100)}%`,
                            background: AFFECT_COLORS[key],
                          }}
                          title={`${key} ${(agent.affect[key] ?? 0).toFixed(2)}`}
                        />
                      ))}
                    </span>
                    <span class="chamber-cell-meta">
                      {state === 1 ? "active" : "resting"} · {dominant.key} {dominant.value.toFixed(2)}
                    </span>
                    {work ? (
                      <span class={`chamber-work-pill ${work.pending ? "pending" : work.passed ? "pass" : "fail"}`}>
                        {work.branch ?? work.mode ?? "work"} {work.pending ? "…" : work.passed ? "✓" : "✗"}
                      </span>
                    ) : null}
                    {activity ? <span class="chamber-cell-act">{activity.line}</span> : null}
                  </button>
                )
              }),
            )}
          </div>
        </section>

        {activeAgent.value ? (
          <section class="panel">
            <div class="panel-head">
              <div>
                <span class="eyebrow">
                  {activeAgent.value.branch} · {activeAgent.value.role} · {activeAgent.value.job}
                </span>
                <h3>{activeAgent.value.name}</h3>
              </div>
              <span class={`status-pill ${activeAgent.value.state === 1 ? "active" : "unscored"}`}>
                state {activeAgent.value.state}
              </span>
            </div>
            {agentTaste ? (
              <p class="chamber-taste">
                taste: {agentTaste.musicStyle} · {agentTaste.writingStyle} · {agentTaste.visualStyle} ·{" "}
                {agentTaste.tempo} bpm · {agentTaste.scale} {KEY_NAMES[agentTaste.key] ?? agentTaste.key} ·{" "}
                {agentTaste.performs ? "performs" : "keeps private"}
              </p>
            ) : null}
            <ChamberSliders agent={activeAgent.value} onEdit={editAgent} />
            {activeAgent.value.diary.length ? (
              <p class="muted small chamber-diary">
                diary: {activeAgent.value.diary.join(" · ")}
              </p>
            ) : null}
          </section>
        ) : null}
      </div>

      <aside class="view-stack">
        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">shared oracle + government ministers</span>
              <h3>LLM activity</h3>
            </div>
            <span class={`status-pill ${data.llm ? "active" : "unscored"}`}>
              {data.llm ? "DeepSeek V4.1 Flash" : "LLM off"}
            </span>
          </div>
          {!data.llm ? (
            <p class="muted small">Check LLM and press New chamber to watch agents call the model.</p>
          ) : null}
          {llmRows.value.length === 0 ? (
            <p class="muted small">
              No calls yet. Ministers consult every generation; the shared oracle fires every 5th generation.
            </p>
          ) : (
            <ul class="llm-feed">
              {llmRows.value.map((row) => (
                <li key={row.id} class={`llm-entry ${row.kind} ${row.pending ? "pending" : ""}`}>
                  <div class="llm-meta">
                    <strong>{row.who}</strong>
                    <span class="llm-kind">{row.role}</span>
                    <span>g{row.gen}</span>
                  </div>
                  <p class="llm-question">{row.question}</p>
                  <p class="llm-answer">
                    {row.pending ? (
                      <span class="llm-thinking">
                        thinking<i>.</i>
                        <i>.</i>
                        <i>.</i>
                      </span>
                    ) : (
                      row.answer || "(no answer)"
                    )}
                  </p>
                  <span class="llm-foot">
                    {row.kind === "oracle" ? "oracle" : "minister"} · {row.meta}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">art branch · generated artifacts</span>
              <h3>Art · see &amp; hear</h3>
            </div>
            <span class="metric-chip">
              <em>pieces</em> {data.art.length}
            </span>
          </div>
          {artEntries.value.length === 0 ? (
            <p class="muted small">
              Step a few generations with work on — the art agent writes music patterns, prose, poetry and visual
              pieces here.
            </p>
          ) : (
            <div class="art-grid">
              {artEntries.value.map((art) => (
                <ArtCard
                  key={artKey(art)}
                  art={art}
                  playing={playingArt.value === artKey(art)}
                  onPlay={() => playArt(art)}
                  onStop={stopArt}
                />
              ))}
            </div>
          )}
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">government · branch allocation</span>
              <h3>Branch weights</h3>
            </div>
            <label class="hold-toggle">
              <input
                type="checkbox"
                checked={holdWeights.value}
                onChange={(event) => {
                  holdWeights.value = (event.target as HTMLInputElement).checked
                  void pushWeights()
                }}
              />
              <span class="muted small">hold weights</span>
            </label>
          </div>
          <div class="weight-sliders">
            {data.branchStats.map((stat) => (
              <label class="slider-row" key={stat.branch}>
                <span>{stat.branch}</span>
                <input
                  type="range"
                  min="0.05"
                  max="3"
                  step="0.05"
                  value={localWeights.value[stat.branch] ?? stat.weight}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    localWeights.value = { ...localWeights.value, [stat.branch]: value }
                  }}
                  onChange={() => void pushWeights()}
                />
                <strong>{(localWeights.value[stat.branch] ?? stat.weight).toFixed(2)}</strong>
                <em class="weight-attempts">
                  {stat.passes}/{stat.attempts}
                </em>
              </label>
            ))}
          </div>
          <p class="muted small">
            Unheld weights rebalance from verified work each generation. Held weights stay where you set them.
          </p>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">latest generation</span>
              <h3>Activity</h3>
            </div>
            <span class="metric-chip">
              <em>pass</em> {(passRate * 100).toFixed(0)}%
            </span>
          </div>
          {data.activities.length === 0 ? (
            <p class="muted small">Press Step to run the first generation.</p>
          ) : (
            <ul class="activity-feed">
              {data.activities.slice(0, 12).map((act, index) => (
                <li key={`${act.id}-${index}`}>
                  <strong>{agentName(act.id)}</strong> {act.line}
                </li>
              ))}
            </ul>
          )}
        </section>

        {data.work.length ? (
          <section class="panel">
            <div class="panel-head">
              <div>
                <span class="eyebrow">verified branch work</span>
                <h3>Work</h3>
              </div>
            </div>
            <ul class="work-feed">
              {data.work
                .slice(-10)
                .reverse()
                .map((work, index) => (
                  <li key={`${work.agent}-${work.gen}-${index}`} title={work.detail}>
                    <strong>{work.agent}</strong>
                    <span>{work.branch ?? work.mode ?? "work"}</span>
                    <span>{work.task}</span>
                    <em class={work.pending ? "pending" : work.passed ? "pass" : "fail"}>
                      {work.pending ? "pending" : work.passed ? "pass" : "fail"}
                    </em>
                  </li>
                ))}
            </ul>
          </section>
        ) : null}
      </aside>
    </div>
  )
}
