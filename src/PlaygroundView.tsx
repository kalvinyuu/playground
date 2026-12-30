import { useComputed, useSignal, useSignalEffect, type Signal } from "@preact/signals"
import { useQuery } from "@shopg41/ui"
import { useRef } from "preact/hooks"
import { serviceFetch } from "./pyApi"
import { ChamberView } from "./ChamberView"
import { PromotionsView } from "./PromotionsView"

interface Matrix {
  w: number[][]
  b: number[]
}

export interface PolicyJson {
  branch: string
  obs_dim: number
  n_branches: number
  hidden: number
  head_sizes: number[]
  fc1: Matrix
  fc2: Matrix
  heads: Matrix[]
}

interface PlaygroundPolicy {
  id: string
  branch: string
  title: string
  family: string
  artifact: string
  metrics: Record<string, string>
  policy: PolicyJson
}

interface Sample {
  gen: number | null
  agent: string
  obs: number[]
  action: Record<string, number>
  mask: number[][]
  reward: number | null
  passed: boolean
}

interface MappoRollout {
  agent: string
  episode: number
  step: number
  obs: number[]
  mask: Record<string, number[]>
  action: Record<string, number>
  reward: number
  executed: boolean
}

interface ActorJson {
  env: string
  contract_version: number
  obs_dim: number
  agents: string[]
  heads: Record<string, number>
  hidden: number
  state: Record<string, number[][] | number[]>
}

interface MappoPolicyItem {
  id: string
  env: string
  title: string
  family: string
  artifact: string
  metrics: Record<string, string>
  contract: { env: string; obs_dim: number; heads: Record<string, number> } & Record<string, unknown>
  actor: ActorJson
}

interface ExtraPolicyItem {
  id: string
  kind: "rps" | "allocator"
  env: string
  family: string
  title: string
  artifact: string
  metrics: Record<string, string>
  raw: Record<string, unknown>
}

interface PlaygroundData {
  generated: string
  branchOrder: string[]
  policies: PlaygroundPolicy[]
  samples: Record<string, Sample[]>
  mappoPolicies?: MappoPolicyItem[]
  mappoRollouts?: Record<string, MappoRollout[]>
  extraPolicies?: ExtraPolicyItem[]
}

const HEAD_NAMES = ["state", "social", "target", "tool", "diary", "topic"]

type LayerId = "fc1" | "fc2" | `head-${number}`

function clonePolicy(policy: PolicyJson): PolicyJson {
  return JSON.parse(JSON.stringify(policy)) as PolicyJson
}

function layerMatrix(policy: PolicyJson, id: LayerId): Matrix {
  if (id === "fc1") return policy.fc1
  if (id === "fc2") return policy.fc2
  return policy.heads[Number(id.slice(5))]!
}

function layerLabel(id: LayerId): string {
  if (id === "fc1") return "fc1 · observation → hidden"
  if (id === "fc2") return "fc2 · hidden → hidden"
  return `head · ${HEAD_NAMES[Number(id.slice(5))] ?? id}`
}

function linear(x: number[], layer: Matrix, gain: number): number[] {
  const out = new Array<number>(layer.w.length)
  for (let i = 0; i < layer.w.length; i++) {
    const row = layer.w[i]!
    let sum = layer.b[i] ?? 0
    for (let j = 0; j < row.length; j++) sum += row[j]! * (x[j] ?? 0) * gain
    out[i] = sum
  }
  return out
}

function softmax(logits: number[], mask: number[]): { best: number; confidence: number } {
  let best = 0
  let bestValue = -Infinity
  for (let i = 0; i < logits.length; i++) {
    if (mask[i] === 0) continue
    if (logits[i]! > bestValue) {
      bestValue = logits[i]!
      best = i
    }
  }
  let total = 0
  let bestExp = 0
  for (let i = 0; i < logits.length; i++) {
    if (mask[i] === 0) continue
    const exp = Math.exp(logits[i]! - bestValue)
    total += exp
    if (i === best) bestExp = exp
  }
  return { best, confidence: total > 0 ? bestExp / total : 0 }
}

interface PolicyScore {
  samples: number
  overallMatch: number
  meanConfidence: number
  perHead: { head: string; match: number; confidence: number }[]
  predictions: { agent: string; gen: number | null; heads: number[] }[]
}

export function scorePolicy(
  policy: PolicyJson,
  gains: Record<string, number>,
  samples: Sample[],
  branchOrder: string[],
): PolicyScore {
  const branchIndex = Math.max(0, branchOrder.indexOf(policy.branch))
  const perHeadMatch = new Array<number>(6).fill(0)
  const perHeadConfidence = new Array<number>(6).fill(0)
  const predictions: PolicyScore["predictions"] = []
  let matchedAll = 0
  let confidenceSum = 0
  for (const sample of samples) {
    const x = sample.obs.slice()
    for (let i = 0; i < policy.n_branches; i++) x.push(i === branchIndex ? 1 : 0)
    const h1 = linear(x, policy.fc1, gains.fc1 ?? 1).map(Math.tanh)
    const h2 = linear(h1, policy.fc2, gains.fc2 ?? 1).map(Math.tanh)
    const heads: number[] = []
    let allMatched = true
    for (let hi = 0; hi < 6; hi++) {
      const layer = policy.heads[hi]!
      const logits = linear(h2, layer, gains[`head-${hi}`] ?? 1)
      const mask = sample.mask[hi] ?? layer.w.map(() => 1)
      const { best, confidence } = softmax(logits, mask)
      heads.push(best)
      perHeadConfidence[hi] = (perHeadConfidence[hi] ?? 0) + confidence
      confidenceSum += confidence / 6
      const actual = sample.action[HEAD_NAMES[hi]!]
      if (actual === best) perHeadMatch[hi] = (perHeadMatch[hi] ?? 0) + 1
      else allMatched = false
    }
    if (allMatched) matchedAll++
    predictions.push({ agent: sample.agent, gen: sample.gen, heads })
  }
  const n = Math.max(1, samples.length)
  return {
    samples: samples.length,
    overallMatch: matchedAll / n,
    meanConfidence: confidenceSum / n,
    perHead: HEAD_NAMES.map((head, index) => ({
      head,
      match: (perHeadMatch[index] ?? 0) / n,
      confidence: (perHeadConfidence[index] ?? 0) / n,
    })),
    predictions,
  }
}

function fmtPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`
}

function deltaPct(value: number, base: number): string {
  const delta = (value - base) * 100
  return `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}pp`
}

function layerStats(matrix: Matrix, gain: number) {
  let min = Infinity
  let max = -Infinity
  let sum = 0
  let sumSq = 0
  let zeros = 0
  let count = 0
  for (const row of matrix.w) {
    for (const value of row) {
      const v = value * gain
      if (v < min) min = v
      if (v > max) max = v
      sum += v
      sumSq += v * v
      if (Math.abs(v) < 1e-6) zeros++
      count++
    }
  }
  const mean = sum / Math.max(1, count)
  return {
    rows: matrix.w.length,
    cols: matrix.w[0]?.length ?? 0,
    min,
    max,
    mean,
    std: Math.sqrt(Math.max(0, sumSq / Math.max(1, count) - mean * mean)),
    zeros,
    count,
  }
}

function deterministicNoise(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 4294967296
  }
}

function drawMatrixCanvas(
  canvas: HTMLCanvasElement,
  matrix: Matrix,
  gain: number,
  selected: { row: number; col: number } | null,
) {
  const ctx = canvas.getContext("2d")
  if (!ctx) return
  const W = canvas.width
  const H = canvas.height
  ctx.fillStyle = "#121813"
  ctx.fillRect(0, 0, W, H)
  const rowCount = matrix.w.length
  const colCount = matrix.w[0]?.length ?? 1
  let localMax = 1e-6
  for (const row of matrix.w) for (const value of row) localMax = Math.max(localMax, Math.abs(value * gain))
  const cellW = W / colCount
  const cellH = H / rowCount
  for (let r = 0; r < rowCount; r++) {
    for (let c = 0; c < colCount; c++) {
      const raw = (matrix.w[r]?.[c] ?? 0) * gain
      const t = Math.min(1, Math.abs(raw) / localMax)
      ctx.fillStyle =
        raw >= 0 ? `rgba(92, 143, 255, ${0.08 + 0.86 * t})` : `rgba(214, 160, 72, ${0.08 + 0.86 * t})`
      ctx.fillRect(Math.floor(c * cellW), Math.floor(r * cellH), Math.ceil(cellW), Math.ceil(cellH))
    }
  }
  if (rowCount <= 64 && colCount <= 64) {
    ctx.strokeStyle = "rgba(246, 247, 242, 0.1)"
    ctx.lineWidth = 0.5
    ctx.beginPath()
    for (let r = 1; r < rowCount; r++) {
      ctx.moveTo(0, r * cellH)
      ctx.lineTo(W, r * cellH)
    }
    for (let c = 1; c < colCount; c++) {
      ctx.moveTo(c * cellW, 0)
      ctx.lineTo(c * cellW, H)
    }
    ctx.stroke()
  }
  if (selected) {
    ctx.strokeStyle = "#ffffff"
    ctx.lineWidth = 1.5
    ctx.strokeRect(selected.col * cellW, selected.row * cellH, cellW, cellH)
  }
}

function WeightHeatmap({
  policySignal,
  layerSignal,
  gainsSignal,
  versionSignal,
  selectedSignal,
  onSelect,
}: {
  policySignal: Signal<PolicyJson>
  layerSignal: Signal<LayerId>
  gainsSignal: Signal<Record<string, number>>
  versionSignal: Signal<number>
  selectedSignal: Signal<{ layerId: LayerId; row: number; col: number } | null>
  onSelect: (cell: { layerId: LayerId; row: number; col: number }) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const hover = useSignal<{ row: number; col: number; value: number; x: number; y: number } | null>(null)
  const layerId = layerSignal.value
  const gain = gainsSignal.value[layerId] ?? 1
  versionSignal.value
  const matrix = layerMatrix(policySignal.value, layerId)
  const rows = matrix.w.length
  const cols = matrix.w[0]?.length ?? 1

  useSignalEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const _layer = layerSignal.value
    const _gain = gainsSignal.value[_layer] ?? 1
    const _version = versionSignal.value
    const _policy = policySignal.value
    const _selected = selectedSignal.value
    void _version
    drawMatrixCanvas(
      canvas,
      layerMatrix(_policy, _layer),
      _gain,
      _selected && _selected.layerId === _layer ? _selected : null,
    )
  })

  return (
    <div class="heatmap-wrap">
      <canvas
        ref={canvasRef}
        class="heatmap"
        width={760}
        height={380}
        onMouseMove={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect()
          const x = ((event.clientX - bounds.left) / bounds.width) * bounds.width
          const col = Math.min(cols - 1, Math.max(0, Math.floor((x / bounds.width) * cols)))
          const y = ((event.clientY - bounds.top) / bounds.height) * bounds.height
          const row = Math.min(rows - 1, Math.max(0, Math.floor((y / bounds.height) * rows)))
          const value = (matrix.w[row]?.[col] ?? 0) * gain
          hover.value = { row, col, value, x: event.clientX - bounds.left, y: event.clientY - bounds.top }
        }}
        onMouseLeave={() => {
          hover.value = null
        }}
        onClick={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect()
          const col = Math.min(
            cols - 1,
            Math.max(0, Math.floor(((event.clientX - bounds.left) / bounds.width) * cols)),
          )
          const row = Math.min(
            rows - 1,
            Math.max(0, Math.floor(((event.clientY - bounds.top) / bounds.height) * rows)),
          )
          onSelect({ layerId, row, col })
        }}
      />
      {hover.value ? (
        <div
          class="heatmap-tip"
          style={{ left: `${Math.min(85, (hover.value.x / 760) * 100)}%`, top: `${hover.value.y + 10}px` }}
        >
          [{hover.value.row}, {hover.value.col}] {hover.value.value.toFixed(4)}
        </div>
      ) : null}
      <div class="heatmap-legend">
        <span class="muted small">
          rows = output neurons ({rows}) · cols = inputs ({cols}) · click a cell to edit
        </span>
        <span class="heatmap-scale">
          <i class="neg" /> negative <i class="pos" /> positive
        </span>
      </div>
    </div>
  )
}

interface CandidateMeta {
  kind?: "homeo" | "mappo"
  id: string
  branch: string
  env?: string
  label: string
  created_at: string
  artifact: string
  target_artifact?: string
  promoted_at?: string
  rolled_back_at?: string
  backup?: string
  review?: { decision: "approved" | "rejected"; note: string; at: string }
  eval: {
    at: string
    seeds?: number
    rounds?: number
    size?: number
    pass_rate?: number
    attempts?: number
    passes?: number
    overall_pass_rate?: number
    mean_reward?: number
    metric?: string
    value?: number
    reference?: number | null
    samples?: number
    variants?: Record<string, number>
  } | null
}

function bakeMappoActor(actor: ActorJson, gains: Record<string, number>): ActorJson {
  const baked = JSON.parse(JSON.stringify(actor)) as ActorJson
  const keys = ["actor_fc1", "actor_fc2", ...Object.keys(actor.heads).map((head) => `heads.${head}`)]
  for (const key of keys) {
    const gain = gains[key] ?? 1
    if (gain === 1) continue
    const weight = baked.state[`${key}.weight`] as number[][]
    baked.state[`${key}.weight`] = weight.map((row) => row.map((value) => value * gain))
  }
  return baked
}

function bakePolicy(policy: PolicyJson, gains: Record<string, number>): PolicyJson {
  const baked = clonePolicy(policy)
  const scale = (matrix: Matrix, gain: number) => {
    matrix.w = matrix.w.map((row) => row.map((value) => value * gain))
  }
  scale(baked.fc1, gains.fc1 ?? 1)
  scale(baked.fc2, gains.fc2 ?? 1)
  baked.heads.forEach((head, index) => {
    scale(head, gains[`head-${index}`] ?? 1)
  })
  return baked
}

interface CandidateDiff {
  target_artifact: string
  current_artifact: string
  diff: { totalWeights: number; changedWeights: number; maxAbsDelta: number; l2Delta: number }
}

function PromoteDialog({
  candidateId,
  onClose,
  onDone,
}: {
  candidateId: string
  onClose: () => void
  onDone: (meta: CandidateMeta) => void
}) {
  const diff = useSignal<CandidateDiff | null>(null)
  const error = useSignal<string | null>(null)
  const busy = useSignal(false)
  const promotion = useSignal<{ target_artifact: string; backup: string } | null>(null)

  useSignalEffect(() => {
    let cancelled = false
    void Promise.resolve().then(async () => {
      try {
        const response = await serviceFetch(`/api/playground/candidates/${candidateId}/diff`)
        const body = (await response.json()) as CandidateDiff & { error?: string }
        if (!response.ok) throw new Error(body.error ?? `diff failed (${response.status})`)
        if (!cancelled) diff.value = body
      } catch (err) {
        if (!cancelled) error.value = (err as Error).message
      }
    })
    return () => {
      cancelled = true
    }
  })

  const confirm = async () => {
    busy.value = true
    error.value = null
    try {
      const response = await serviceFetch(`/api/playground/candidates/${candidateId}/promote`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ confirm: true }),
      })
      const body = (await response.json()) as {
        promotion?: { target_artifact: string; backup: string }
        candidate?: CandidateMeta
        error?: string
      }
      if (!response.ok) throw new Error(body.error ?? `promote failed (${response.status})`)
      if (body.promotion) promotion.value = body.promotion
      if (body.candidate) onDone(body.candidate)
    } catch (err) {
      error.value = (err as Error).message
    } finally {
      busy.value = false
    }
  }

  return (
    <div class="palette-backdrop" onClick={onClose}>
      <div class="palette promote-dialog" role="dialog" aria-modal="true" aria-label="Promote candidate" onClick={(e) => e.stopPropagation()}>
        <div class="promote-head">
          <div>
            <span class="eyebrow">promote candidate</span>
            <h3>Overwrite production weights?</h3>
          </div>
          <button type="button" class="btn ghost" onClick={onClose}>
            Close
          </button>
        </div>
        {promotion.value ? (
          <div class="promote-body">
            <p class="good-text">
              Promoted to <code>{promotion.value.target_artifact}</code>.
            </p>
            <p class="muted small">
              Backup saved at <code>{promotion.value.backup}</code>. Dashboard data resynced.
            </p>
          </div>
        ) : diff.value ? (
          <div class="promote-body">
            <p class="muted small">
              Target: <code>{diff.value.target_artifact}</code>
            </p>
            <div class="stat-grid promote-stats">
              <div class="stat-card">
                <span class="eyebrow">changed weights</span>
                <strong class="stat-value">{diff.value.diff.changedWeights}</strong>
                <span class="muted small">of {diff.value.diff.totalWeights}</span>
              </div>
              <div class="stat-card">
                <span class="eyebrow">max |Δ|</span>
                <strong class="stat-value">{diff.value.diff.maxAbsDelta}</strong>
              </div>
              <div class="stat-card">
                <span class="eyebrow">L2 Δ</span>
                <strong class="stat-value">{diff.value.diff.l2Delta}</strong>
              </div>
            </div>
            <p class="muted small">
              This replaces the live weight file after backing up the current one. A promotion record is appended to{" "}
              <code>las/data/playground/promotions.jsonl</code>.
            </p>
            <div class="filter-row">
              <button type="button" class="btn ghost" onClick={onClose}>
                Cancel
              </button>
              <button type="button" class="btn" disabled={busy.value} onClick={() => void confirm()}>
                {busy.value ? "Promoting…" : "Confirm promote"}
              </button>
            </div>
          </div>
        ) : error.value ? (
          <p class="muted small down-text">{error.value}</p>
        ) : (
          <p class="muted small">Computing weight diff…</p>
        )}
        {error.value && diff.value ? <p class="muted small down-text">{error.value}</p> : null}
      </div>
    </div>
  )
}

function PolicyEditor({ item, data }: { item: PlaygroundPolicy; data: PlaygroundData }) {
  const base = item.policy
  const candidate = useSignal<PolicyJson>(clonePolicy(base))
  const version = useSignal(0)
  const layerId = useSignal<LayerId>("fc1")
  const gains = useSignal<Record<string, number>>({})
  const selectedCell = useSignal<{ layerId: LayerId; row: number; col: number } | null>(null)
  const candidates = useSignal<CandidateMeta[]>([])
  const candidateLabel = useSignal("")
  const saving = useSignal<"save" | "eval" | null>(null)
  const candidateError = useSignal<string | null>(null)
  const evalLog = useSignal<string | null>(null)
  const promoteId = useSignal<string | null>(null)

  useSignalEffect(() => {
    let cancelled = false
    void Promise.resolve().then(async () => {
      try {
        const response = await serviceFetch(`/api/playground/candidates?branch=${encodeURIComponent(item.branch)}`)
        if (!response.ok) return
        const list = (await response.json()) as CandidateMeta[]
        if (!cancelled && Array.isArray(list)) candidates.value = list
      } catch {
        // candidate history needs the local server; the lab still works offline
      }
    })
    return () => {
      cancelled = true
    }
  })

  const saveCandidate = async (runEval: boolean) => {
    saving.value = runEval ? "eval" : "save"
    candidateError.value = null
    evalLog.value = null
    try {
      const response = await serviceFetch("/api/playground/candidates", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          branch: item.branch,
          label: candidateLabel.value.trim() || `${item.branch} edit`,
          policy: bakePolicy(candidate.value, gains.value),
        }),
      })
      const body = (await response.json()) as CandidateMeta & { error?: string }
      if (!response.ok) throw new Error(body.error ?? `save failed (${response.status})`)
      let meta = body
      if (runEval) {
        const evalResponse = await serviceFetch(`/api/playground/candidates/${meta.id}/eval`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({}),
        })
        const evalBody = (await evalResponse.json()) as {
          candidate?: CandidateMeta
          log?: string
          error?: string
        }
        if (!evalResponse.ok) throw new Error(evalBody.error ?? `eval failed (${evalResponse.status})`)
        if (evalBody.candidate) meta = evalBody.candidate
        if (evalBody.log) evalLog.value = evalBody.log
      }
      candidates.value = [meta, ...candidates.value.filter((entry) => entry.id !== meta.id)]
      candidateLabel.value = ""
    } catch (err) {
      candidateError.value = (err as Error).message
    } finally {
      saving.value = null
    }
  }

  const loadCandidate = async (id: string) => {
    candidateError.value = null
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}`)
      const body = (await response.json()) as CandidateMeta & { policy?: PolicyJson; error?: string }
      if (!response.ok || !body.policy) throw new Error(body.error ?? "could not load candidate")
      candidate.value = clonePolicy(body.policy)
      gains.value = {}
      selectedCell.value = null
      version.value++
    } catch (err) {
      candidateError.value = (err as Error).message
    }
  }

  const deleteCandidate = async (id: string) => {
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}`, { method: "DELETE" })
      if (!response.ok) return
      candidates.value = candidates.value.filter((entry) => entry.id !== id)
    } catch {
      // ignore
    }
  }

  const rerunEval = async (id: string) => {
    saving.value = "eval"
    candidateError.value = null
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}/eval`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({}),
      })
      const body = (await response.json()) as { candidate?: CandidateMeta; log?: string; error?: string }
      if (!response.ok) throw new Error(body.error ?? `eval failed (${response.status})`)
      if (body.candidate) {
        candidates.value = candidates.value.map((entry) => (entry.id === id ? body.candidate! : entry))
      }
      if (body.log) evalLog.value = body.log
    } catch (err) {
      candidateError.value = (err as Error).message
    } finally {
      saving.value = null
    }
  }
  const samples = data.samples[item.branch] ?? []
  const baseScore = useComputed(() => scorePolicy(base, {}, samples, data.branchOrder))
  const candidateScore = useComputed(() => {
    version.value
    return scorePolicy(candidate.value, gains.value, samples, data.branchOrder)
  })
  const matrix = layerMatrix(candidate.value, layerId.value)
  const gain = gains.value[layerId.value] ?? 1
  version.value
  const stats = layerStats(matrix, gain)
  const selected = selectedCell.value
  const selectedValue = selected
    ? (layerMatrix(candidate.value, selected.layerId).w[selected.row]?.[selected.col] ?? 0)
    : 0
  const score = candidateScore.value
  const baseline = baseScore.value
  const changedExamples = score.predictions
    .map((pred, index) => ({ pred, sample: samples[index]! }))
    .flatMap(({ pred, sample }) => {
      const basePred = baseline.predictions[samples.indexOf(sample)]?.heads ?? []
      for (let hi = 0; hi < 6; hi++) {
        if (basePred[hi] !== pred.heads[hi]) {
          const actual = sample.action[HEAD_NAMES[hi]!]
          return [
            {
              text: `${sample.agent} g${sample.gen ?? "?"} · ${HEAD_NAMES[hi]} ${basePred[hi]} → ${pred.heads[hi]} (actual ${actual})`,
            },
          ]
        }
      }
      return []
    })
    .slice(0, 6)

  const mutateLayer = (fn: (matrix: Matrix) => void) => {
    fn(layerMatrix(candidate.value, layerId.value))
    version.value++
  }
  const resetLayer = () => {
    const target = layerMatrix(candidate.value, layerId.value)
    const source = layerMatrix(base, layerId.value)
    target.w = source.w.map((row) => row.slice())
    target.b = source.b.slice()
    gains.value = { ...gains.value, [layerId.value]: 1 }
    version.value++
  }
  const resetAll = () => {
    candidate.value = clonePolicy(base)
    gains.value = {}
    selectedCell.value = null
    version.value++
  }
  const addNoise = () => {
    const rng = deterministicNoise((version.value + 17) * 2654435761)
    mutateLayer((target) => {
      for (const row of target.w) {
        for (let i = 0; i < row.length; i++) row[i] = (row[i] ?? 0) + (rng() - 0.5) * 0.2
      }
    })
  }
  const modified = version.value > 0 || Object.values(gains.value).some((value) => value !== 1)

  return (
    <div class="playground-grid">
      <div class="view-stack">
        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">layer explorer · {layerLabel(layerId.value)}</span>
              <h3>Weights</h3>
            </div>
            <div class="filter-row">
              <label class="gain-control">
                <span class="muted small">layer gain {gain.toFixed(2)}×</span>
                <input
                  type="range"
                  min="0"
                  max="2"
                  step="0.05"
                  value={gain}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    gains.value = { ...gains.value, [layerId.value]: value }
                  }}
                />
              </label>
            </div>
          </div>
          <div class="filter-row layer-tabs">
            {(["fc1", "fc2", ...Array.from({ length: 6 }, (_, i) => `head-${i}`)] as LayerId[]).map((id) => (
              <button
                key={id}
                type="button"
                class={`filter ${layerId.value === id ? "active" : ""}`}
                onClick={() => {
                  layerId.value = id
                }}
              >
                {id === "fc1" || id === "fc2" ? id : `${HEAD_NAMES[Number(id.slice(5))]}`}
              </button>
            ))}
          </div>
          <WeightHeatmap
            policySignal={candidate}
            layerSignal={layerId}
            gainsSignal={gains}
            versionSignal={version}
            selectedSignal={selectedCell}
            onSelect={(cell) => {
              selectedCell.value = cell
            }}
          />
          <div class="heatmap-stats">
            <span>
              <em>shape</em> {stats.rows}×{stats.cols}
            </span>
            <span>
              <em>min</em> {stats.min.toFixed(3)}
            </span>
            <span>
              <em>max</em> {stats.max.toFixed(3)}
            </span>
            <span>
              <em>mean</em> {stats.mean.toFixed(3)}
            </span>
            <span>
              <em>std</em> {stats.std.toFixed(3)}
            </span>
            <span>
              <em>zeros</em> {stats.zeros}/{stats.count}
            </span>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">perturb · sandbox copy only</span>
              <h3>Edit weights</h3>
            </div>
            <span class={`status-pill ${modified ? "evaluated" : "unscored"}`}>{modified ? "modified" : "baseline"}</span>
          </div>
          <div class="filter-row">
            <button type="button" class="btn" onClick={addNoise}>
              Add noise
            </button>
            <button type="button" class="btn" onClick={resetLayer}>
              Reset layer
            </button>
            <button type="button" class="btn ghost" onClick={resetAll}>
              Reset policy
            </button>
          </div>
          {selected ? (
            <div class="weight-editor">
              <span class="eyebrow">
                weight [{selected.row}, {selected.col}] · {layerLabel(selected.layerId)}
              </span>
              <div class="weight-editor-row">
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.005}
                  value={selectedValue}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    const valid = layerMatrix(candidate.value, selected.layerId)
                    ;(valid.w[selected.row] as number[])[selected.col] = value
                    version.value++
                  }}
                />
                <span class="weight-value">{selectedValue.toFixed(4)}</span>
                <button
                  type="button"
                  class="btn ghost"
                  onClick={() => {
                    const valid = layerMatrix(candidate.value, selected.layerId)
                    ;(valid.w[selected.row] as number[])[selected.col] = 0
                    version.value++
                  }}
                >
                  Zero
                </button>
              </div>
            </div>
          ) : (
            <p class="muted small">Click any heatmap cell to edit that weight.</p>
          )}
        </section>
      </div>

      <aside class="playground-score">
        <section class="panel score-panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">instant replay · {samples.length} rollouts</span>
              <h3>Scoreboard</h3>
            </div>
            {modified ? (
              <span class={`status-pill ${score.overallMatch >= baseline.overallMatch ? "active" : "rejected"}`}>
                {deltaPct(score.overallMatch, baseline.overallMatch)}
              </span>
            ) : null}
          </div>
          {samples.length === 0 ? (
            <p class="empty">No rollout samples recorded for this branch.</p>
          ) : (
            <>
              <div class="score-hero">
                <div>
                  <span class="eyebrow">6-head action match</span>
                  <strong class="stat-value accent">{fmtPct(score.overallMatch)}</strong>
                </div>
                <div>
                  <span class="eyebrow">baseline</span>
                  <span class="muted score-baseline">{fmtPct(baseline.overallMatch)}</span>
                </div>
                <div>
                  <span class="eyebrow">confidence</span>
                  <strong>{fmtPct(score.meanConfidence)}</strong>
                </div>
              </div>
              <div class="head-scores">
                {score.perHead.map((headScore, index) => {
                  const baseHead = baseline.perHead[index]?.match ?? 0
                  const delta = headScore.match - baseHead
                  return (
                    <div class="head-score" key={headScore.head}>
                      <span class="head-score-label">{headScore.head}</span>
                      <div class="head-score-bars">
                        <i class="base" style={{ width: `${baseHead * 100}%` }} />
                        <i
                          class={delta < 0 ? "cand down" : "cand"}
                          style={{ width: `${headScore.match * 100}%` }}
                        />
                      </div>
                      <span class="head-score-value">
                        {fmtPct(headScore.match)}
                        <em>{delta === 0 ? "±0" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}`}</em>
                      </span>
                    </div>
                  )
                })}
              </div>
              {changedExamples.length > 0 ? (
                <div class="score-changes">
                  <span class="eyebrow">changed predictions</span>
                  <ul>
                    {changedExamples.map((example, index) => (
                      <li key={index}>{example.text}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
              <p class="muted small">
                Replays real observations from <code>rollout.jsonl</code> through the paused policy. Instant replay
                stays in the browser; candidates you explicitly save go to <code>las/data/playground/</code>.
              </p>
            </>
          )}
        </section>

        <section class="panel candidates-panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">sandbox candidates · real chamber eval</span>
              <h3>Candidates</h3>
            </div>
            {saving.value ? <span class="status-pill evaluated">{saving.value === "eval" ? "evaluating…" : "saving…"}</span> : null}
          </div>
          <div class="candidate-save">
            <input
              class="search-input"
              placeholder={`Label this ${item.branch} candidate…`}
              value={candidateLabel.value}
              onInput={(event) => {
                candidateLabel.value = (event.target as HTMLInputElement).value
              }}
            />
            <button
              type="button"
              class="btn"
              disabled={Boolean(saving.value)}
              onClick={() => void saveCandidate(false)}
            >
              Save
            </button>
            <button
              type="button"
              class="btn"
              disabled={Boolean(saving.value)}
              onClick={() => void saveCandidate(true)}
            >
              Save + eval
            </button>
          </div>
          {candidateError.value ? <p class="muted small down-text">{candidateError.value}</p> : null}
          {candidates.value.length === 0 ? (
            <p class="muted small">
              No saved candidates yet. <strong>Save + eval</strong> runs the real offline chamber evaluator against
              a sandbox copy.
            </p>
          ) : (
            <div class="eval-list">
              {candidates.value.map((meta) => (
                <div class="eval-row" key={meta.id}>
                  <div class="eval-row-head">
                    <strong>{meta.label}</strong>
                    {meta.eval ? (
                      <span
                        class={`status-pill ${(meta.eval.pass_rate ?? 0) > 0 ? "promoted" : "evaluated"}`}
                      >
                        {meta.eval.attempts
                          ? `${((meta.eval.pass_rate ?? 0) * 100).toFixed(1)}% pass`
                          : "no attempts"}
                      </span>
                    ) : (
                      <span class="status-pill unscored">not evaluated</span>
                    )}
                  </div>
                  <div class="eval-values">
                    {meta.eval ? (
                      <>
                        <span>
                          {meta.eval.passes}/{meta.eval.attempts} verified
                        </span>
                        <span>overall {((meta.eval.overall_pass_rate ?? 0) * 100).toFixed(1)}%</span>
                        <span>reward {(meta.eval.mean_reward ?? 0).toFixed(3)}</span>
                        <span>
                          {meta.eval.seeds}×{meta.eval.rounds}×{meta.eval.size}
                        </span>
                      </>
                    ) : (
                      <span>{meta.created_at.slice(0, 16).replace("T", " ")}</span>
                    )}
                  </div>
                  <div class="artifact-actions">
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={Boolean(saving.value)}
                      onClick={() => void loadCandidate(meta.id)}
                    >
                      Load
                    </button>
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={Boolean(saving.value)}
                      onClick={() => void rerunEval(meta.id)}
                    >
                      Run eval
                    </button>
                    {meta.promoted_at ? null : (
                      <a class="btn ghost" href="#/playground/promotions">
                        Review
                      </a>
                    )}
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={
                        Boolean(saving.value) ||
                        !meta.eval ||
                        meta.review?.decision !== "approved" ||
                        Boolean(meta.promoted_at)
                      }
                      title={
                        !meta.eval
                          ? "Run an eval first"
                          : meta.review?.decision !== "approved"
                            ? "Approve in Promotions → Review queue first"
                            : undefined
                      }
                      onClick={() => {
                        promoteId.value = meta.id
                      }}
                    >
                      {meta.promoted_at ? "Promoted" : meta.rolled_back_at ? "Rolled back" : "Promote…"}
                    </button>
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={Boolean(saving.value)}
                      onClick={() => void deleteCandidate(meta.id)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
          {evalLog.value ? <pre class="run-log candidate-log">{evalLog.value}</pre> : null}
          {promoteId.value ? (
            <PromoteDialog
              candidateId={promoteId.value}
              onClose={() => {
                promoteId.value = null
              }}
              onDone={(meta) => {
                candidates.value = candidates.value.map((entry) => (entry.id === meta.id ? meta : entry))
              }}
            />
          ) : null}
        </section>
      </aside>
    </div>
  )
}

function mappoLayers(actor: ActorJson): string[] {
  return ["actor_fc1", "actor_fc2", ...Object.keys(actor.heads).map((head) => `heads.${head}`)]
}

function mappoLayerMatrix(actor: ActorJson, key: string): Matrix {
  return {
    w: actor.state[`${key}.weight`] as number[][],
    b: actor.state[`${key}.bias`] as number[],
  }
}

function mappoLayerLabel(key: string): string {
  if (key === "actor_fc1") return "actor_fc1 · obs → hidden"
  if (key === "actor_fc2") return "actor_fc2 · hidden → hidden"
  return `head · ${key.replace(/^heads\./, "")}`
}

interface MappoScore {
  samples: number
  overallMatch: number
  meanConfidence: number
  perHead: { head: string; match: number; confidence: number }[]
  predictions: Record<string, number>[]
}

export function scoreMappo(
  actor: ActorJson,
  rollouts: MappoRollout[],
  gains: Record<string, number>,
): MappoScore {
  const headNames = Object.keys(actor.heads)
  const perHeadMatch: Record<string, number> = {}
  const perHeadConfidence: Record<string, number> = {}
  for (const head of headNames) {
    perHeadMatch[head] = 0
    perHeadConfidence[head] = 0
  }
  let matchedAll = 0
  let confidenceSum = 0
  const predictions: Record<string, number>[] = []
  for (const sample of rollouts) {
    const h1 = linear(sample.obs, mappoLayerMatrix(actor, "actor_fc1"), gains.actor_fc1 ?? 1).map(Math.tanh)
    const h2 = linear(h1, mappoLayerMatrix(actor, "actor_fc2"), gains.actor_fc2 ?? 1).map(Math.tanh)
    const chosen: Record<string, number> = {}
    let allMatched = true
    for (const head of headNames) {
      const matrix = mappoLayerMatrix(actor, `heads.${head}`)
      const logits = linear(h2, matrix, gains[`heads.${head}`] ?? 1)
      const mask = sample.mask[head] ?? matrix.w.map(() => 1)
      const { best, confidence } = softmax(logits, mask)
      chosen[head] = best
      perHeadConfidence[head] = (perHeadConfidence[head] ?? 0) + confidence
      confidenceSum += confidence / headNames.length
      if (sample.action[head] === best) perHeadMatch[head] = (perHeadMatch[head] ?? 0) + 1
      else allMatched = false
    }
    if (allMatched) matchedAll++
    predictions.push(chosen)
  }
  const n = Math.max(1, rollouts.length)
  return {
    samples: rollouts.length,
    overallMatch: matchedAll / n,
    meanConfidence: confidenceSum / n,
    perHead: headNames.map((head) => ({
      head,
      match: (perHeadMatch[head] ?? 0) / n,
      confidence: (perHeadConfidence[head] ?? 0) / n,
    })),
    predictions,
  }
}

function MappoHeatmap({
  actorSignal,
  layerSignal,
  gainsSignal,
  versionSignal,
  selectedSignal,
  onSelect,
}: {
  actorSignal: Signal<ActorJson>
  layerSignal: Signal<string>
  gainsSignal: Signal<Record<string, number>>
  versionSignal: Signal<number>
  selectedSignal: Signal<{ row: number; col: number } | null>
  onSelect: (cell: { row: number; col: number } | null) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const hover = useSignal<{ row: number; col: number; value: number; x: number; y: number } | null>(null)
  const layer = layerSignal.value
  const gain = gainsSignal.value[layer] ?? 1
  versionSignal.value
  const matrix = mappoLayerMatrix(actorSignal.value, layer)
  const rows = matrix.w.length
  const cols = matrix.w[0]?.length ?? 1

  useSignalEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const currentLayer = layerSignal.value
    const currentGain = gainsSignal.value[currentLayer] ?? 1
    versionSignal.value
    drawMatrixCanvas(canvas, mappoLayerMatrix(actorSignal.value, currentLayer), currentGain, selectedSignal.value)
  })

  return (
    <div class="heatmap-wrap">
      <canvas
        ref={canvasRef}
        class="heatmap"
        width={760}
        height={380}
        onMouseMove={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect()
          const col = Math.min(
            cols - 1,
            Math.max(0, Math.floor(((event.clientX - bounds.left) / bounds.width) * cols)),
          )
          const row = Math.min(
            rows - 1,
            Math.max(0, Math.floor(((event.clientY - bounds.top) / bounds.height) * rows)),
          )
          const value = (matrix.w[row]?.[col] ?? 0) * gain
          hover.value = { row, col, value, x: event.clientX - bounds.left, y: event.clientY - bounds.top }
        }}
        onMouseLeave={() => {
          hover.value = null
        }}
        onClick={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect()
          const col = Math.min(
            cols - 1,
            Math.max(0, Math.floor(((event.clientX - bounds.left) / bounds.width) * cols)),
          )
          const row = Math.min(
            rows - 1,
            Math.max(0, Math.floor(((event.clientY - bounds.top) / bounds.height) * rows)),
          )
          onSelect({ row, col })
        }}
      />
      {hover.value ? (
        <div
          class="heatmap-tip"
          style={{ left: `${Math.min(85, (hover.value.x / 760) * 100)}%`, top: `${hover.value.y + 10}px` }}
        >
          [{hover.value.row}, {hover.value.col}] {hover.value.value.toFixed(4)}
        </div>
      ) : null}
      <div class="heatmap-legend">
        <span class="muted small">
          rows = output neurons ({rows}) · cols = inputs ({cols}) · click a cell to edit
        </span>
        <span class="heatmap-scale">
          <i class="neg" /> negative <i class="pos" /> positive
        </span>
      </div>
    </div>
  )
}

function MappoEditor({ item, data }: { item: MappoPolicyItem; data: PlaygroundData }) {
  const base = item.actor
  const candidate = useSignal<ActorJson>(JSON.parse(JSON.stringify(base)) as ActorJson)
  const version = useSignal(0)
  const layers = mappoLayers(base)
  const layerKey = useSignal<string>(layers[0] ?? "actor_fc1")
  const gains = useSignal<Record<string, number>>({})
  const selectedCell = useSignal<{ row: number; col: number } | null>(null)
  const candidates = useSignal<CandidateMeta[]>([])
  const candidateLabel = useSignal("")
  const saving = useSignal<"save" | "eval" | null>(null)
  const candidateError = useSignal<string | null>(null)
  const evalLog = useSignal<string | null>(null)
  const promoteId = useSignal<string | null>(null)
  const rollouts = data.mappoRollouts?.[item.env] ?? []

  useSignalEffect(() => {
    let cancelled = false
    void Promise.resolve().then(async () => {
      try {
        const response = await serviceFetch(
          `/api/playground/candidates?kind=mappo&branch=${encodeURIComponent(item.env)}`,
        )
        if (!response.ok) return
        const list = (await response.json()) as CandidateMeta[]
        if (!cancelled && Array.isArray(list)) candidates.value = list
      } catch {
        // candidate history needs the local server; replay works offline
      }
    })
    return () => {
      cancelled = true
    }
  })

  const saveCandidate = async (runEval: boolean) => {
    saving.value = runEval ? "eval" : "save"
    candidateError.value = null
    evalLog.value = null
    try {
      const response = await serviceFetch("/api/playground/candidates", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          kind: "mappo",
          env: item.env,
          label: candidateLabel.value.trim() || `${item.env} edit`,
          actor: bakeMappoActor(candidate.value, gains.value),
        }),
      })
      const body = (await response.json()) as CandidateMeta & { error?: string }
      if (!response.ok) throw new Error(body.error ?? `save failed (${response.status})`)
      let meta = body
      if (runEval) {
        const evalResponse = await serviceFetch(`/api/playground/candidates/${meta.id}/eval`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({}),
        })
        const evalBody = (await evalResponse.json()) as {
          candidate?: CandidateMeta
          log?: string
          error?: string
        }
        if (!evalResponse.ok) throw new Error(evalBody.error ?? `eval failed (${evalResponse.status})`)
        if (evalBody.candidate) meta = evalBody.candidate
        if (evalBody.log) evalLog.value = evalBody.log
      }
      candidates.value = [meta, ...candidates.value.filter((entry) => entry.id !== meta.id)]
      candidateLabel.value = ""
    } catch (err) {
      candidateError.value = (err as Error).message
    } finally {
      saving.value = null
    }
  }

  const loadCandidate = async (id: string) => {
    candidateError.value = null
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}`)
      const body = (await response.json()) as CandidateMeta & { actor?: ActorJson; error?: string }
      if (!response.ok || !body.actor) throw new Error(body.error ?? "could not load candidate")
      candidate.value = JSON.parse(JSON.stringify(body.actor)) as ActorJson
      gains.value = {}
      selectedCell.value = null
      version.value++
    } catch (err) {
      candidateError.value = (err as Error).message
    }
  }

  const rerunEval = async (id: string) => {
    saving.value = "eval"
    candidateError.value = null
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}/eval`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({}),
      })
      const body = (await response.json()) as { candidate?: CandidateMeta; log?: string; error?: string }
      if (!response.ok) throw new Error(body.error ?? `eval failed (${response.status})`)
      if (body.candidate) {
        candidates.value = candidates.value.map((entry) => (entry.id === id ? body.candidate! : entry))
      }
      if (body.log) evalLog.value = body.log
    } catch (err) {
      candidateError.value = (err as Error).message
    } finally {
      saving.value = null
    }
  }

  const deleteCandidate = async (id: string) => {
    try {
      const response = await serviceFetch(`/api/playground/candidates/${id}`, { method: "DELETE" })
      if (response.ok) candidates.value = candidates.value.filter((entry) => entry.id !== id)
    } catch {
      // ignore
    }
  }
  const baseScore = useComputed(() => scoreMappo(base, rollouts, {}))
  const candidateScore = useComputed(() => {
    version.value
    return scoreMappo(candidate.value, rollouts, gains.value)
  })
  const layer = layerKey.value
  const matrix = mappoLayerMatrix(candidate.value, layer)
  version.value
  const gain = gains.value[layer] ?? 1
  const stats = layerStats(matrix, gain)
  const score = candidateScore.value
  const baseline = baseScore.value
  const selected = selectedCell.value
  const selectedValue = selected ? (matrix.w[selected.row]?.[selected.col] ?? 0) : 0
  const modified = version.value > 0 || Object.values(gains.value).some((value) => value !== 1)
  const changedExamples = score.predictions
    .map((pred, index) => ({ pred, sample: rollouts[index]! }))
    .flatMap(({ pred, sample }, index) => {
      const basePred = baseline.predictions[index] ?? {}
      for (const head of Object.keys(base.heads)) {
        if (basePred[head] !== pred[head]) {
          return [`${sample.agent} e${sample.episode}s${sample.step} · ${head} ${basePred[head]} → ${pred[head]} (actual ${sample.action[head]})`]
        }
      }
      return []
    })
    .slice(0, 6)

  const mutateLayer = (fn: (matrix: Matrix) => void) => {
    fn(mappoLayerMatrix(candidate.value, layer))
    version.value++
  }
  const resetLayer = () => {
    const source = mappoLayerMatrix(base, layer)
    const target = mappoLayerMatrix(candidate.value, layer)
    ;(candidate.value.state[`${layer}.weight`] as number[][]) = source.w.map((row) => row.slice())
    ;(candidate.value.state[`${layer}.bias`] as number[]) = source.b.slice()
    void target
    gains.value = { ...gains.value, [layer]: 1 }
    version.value++
  }
  const resetAll = () => {
    candidate.value = JSON.parse(JSON.stringify(base)) as ActorJson
    gains.value = {}
    selectedCell.value = null
    version.value++
  }
  const addNoise = () => {
    const rng = deterministicNoise((version.value + 29) * 2654435761)
    mutateLayer((target) => {
      for (const row of target.w) {
        for (let i = 0; i < row.length; i++) row[i] = (row[i] ?? 0) + (rng() - 0.5) * 0.2
      }
    })
  }

  return (
    <div class="playground-grid">
      <div class="view-stack">
        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">MAPPO actor · {mappoLayerLabel(layer)}</span>
              <h3>Weights</h3>
            </div>
            <div class="filter-row">
              <label class="gain-control">
                <span class="muted small">layer gain {gain.toFixed(2)}×</span>
                <input
                  type="range"
                  min="0"
                  max="2"
                  step="0.05"
                  value={gain}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    gains.value = { ...gains.value, [layer]: value }
                  }}
                />
              </label>
            </div>
          </div>
          <div class="filter-row layer-tabs">
            {layers.map((key) => (
              <button
                key={key}
                type="button"
                class={`filter ${layer === key ? "active" : ""}`}
                onClick={() => {
                  layerKey.value = key
                  selectedCell.value = null
                }}
              >
                {key === "actor_fc1" || key === "actor_fc2" ? key : key.replace(/^heads\./, "")}
              </button>
            ))}
          </div>
          <MappoHeatmap
            actorSignal={candidate}
            layerSignal={layerKey}
            gainsSignal={gains}
            versionSignal={version}
            selectedSignal={selectedCell}
            onSelect={(cell) => {
              selectedCell.value = cell
            }}
          />
          <div class="heatmap-stats">
            <span>
              <em>shape</em> {stats.rows}×{stats.cols}
            </span>
            <span>
              <em>min</em> {stats.min.toFixed(3)}
            </span>
            <span>
              <em>max</em> {stats.max.toFixed(3)}
            </span>
            <span>
              <em>mean</em> {stats.mean.toFixed(3)}
            </span>
            <span>
              <em>std</em> {stats.std.toFixed(3)}
            </span>
            <span>
              <em>zeros</em> {stats.zeros}/{stats.count}
            </span>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">perturb · sandbox copy only</span>
              <h3>Edit weights</h3>
            </div>
            <span class={`status-pill ${modified ? "evaluated" : "unscored"}`}>{modified ? "modified" : "baseline"}</span>
          </div>
          <div class="filter-row">
            <button type="button" class="btn" onClick={addNoise}>
              Add noise
            </button>
            <button type="button" class="btn" onClick={resetLayer}>
              Reset layer
            </button>
            <button type="button" class="btn ghost" onClick={resetAll}>
              Reset policy
            </button>
          </div>
          {selected ? (
            <div class="weight-editor">
              <span class="eyebrow">
                weight [{selected.row}, {selected.col}] · {mappoLayerLabel(layer)}
              </span>
              <div class="weight-editor-row">
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.005}
                  value={selectedValue}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    ;(matrix.w[selected.row] as number[])[selected.col] = value
                    version.value++
                  }}
                />
                <span class="weight-value">{selectedValue.toFixed(4)}</span>
                <button
                  type="button"
                  class="btn ghost"
                  onClick={() => {
                    ;(matrix.w[selected.row] as number[])[selected.col] = 0
                    version.value++
                  }}
                >
                  Zero
                </button>
              </div>
            </div>
          ) : (
            <p class="muted small">Click any heatmap cell to edit that weight.</p>
          )}
          <p class="muted small">
            Editing a sandbox actor only — <code>{item.artifact}</code> is untouched. Save a candidate to run the
            real Python gate eval (breaker/router).
          </p>
        </section>
      </div>

      <aside class="playground-score">
        <section class="panel score-panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">instant replay · {rollouts.length} rollouts</span>
              <h3>Scoreboard</h3>
            </div>
            {modified ? (
              <span class={`status-pill ${score.overallMatch >= baseline.overallMatch ? "active" : "rejected"}`}>
                {deltaPct(score.overallMatch, baseline.overallMatch)}
              </span>
            ) : null}
          </div>
          {rollouts.length === 0 ? (
            <p class="empty">No rollout samples recorded for this env.</p>
          ) : (
            <>
              <div class="score-hero">
                <div>
                  <span class="eyebrow">all-head action match</span>
                  <strong class="stat-value accent">{fmtPct(score.overallMatch)}</strong>
                </div>
                <div>
                  <span class="eyebrow">baseline</span>
                  <span class="muted score-baseline">{fmtPct(baseline.overallMatch)}</span>
                </div>
                <div>
                  <span class="eyebrow">confidence</span>
                  <strong>{fmtPct(score.meanConfidence)}</strong>
                </div>
              </div>
              <div class="head-scores">
                {score.perHead.map((headScore, index) => {
                  const baseHead = baseline.perHead[index]?.match ?? 0
                  const delta = headScore.match - baseHead
                  return (
                    <div class="head-score" key={headScore.head}>
                      <span class="head-score-label">{headScore.head}</span>
                      <div class="head-score-bars">
                        <i class="base" style={{ width: `${baseHead * 100}%` }} />
                        <i
                          class={delta < 0 ? "cand down" : "cand"}
                          style={{ width: `${headScore.match * 100}%` }}
                        />
                      </div>
                      <span class="head-score-value">
                        {fmtPct(headScore.match)}
                        <em>{delta === 0 ? "±0" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}`}</em>
                      </span>
                    </div>
                  )
                })}
              </div>
              {changedExamples.length > 0 ? (
                <div class="score-changes">
                  <span class="eyebrow">changed predictions</span>
                  <ul>
                    {changedExamples.map((example, index) => (
                      <li key={index}>{example}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
              <p class="muted small">
                Replays real <code>mappo.sqlite</code> rollouts through the sandbox actor. Instant replay stays in
                the browser; saved candidates go to <code>las/data/playground/</code>.
              </p>
            </>
          )}
        </section>

        <section class="panel candidates-panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">sandbox candidates · real gate eval</span>
              <h3>Candidates</h3>
            </div>
            {saving.value ? (
              <span class="status-pill evaluated">{saving.value === "eval" ? "evaluating…" : "saving…"}</span>
            ) : null}
          </div>
          <div class="candidate-save">
            <input
              class="search-input"
              placeholder={`Label this ${item.env} candidate…`}
              value={candidateLabel.value}
              onInput={(event) => {
                candidateLabel.value = (event.target as HTMLInputElement).value
              }}
            />
            <button
              type="button"
              class="btn"
              disabled={Boolean(saving.value)}
              onClick={() => void saveCandidate(false)}
            >
              Save
            </button>
            <button
              type="button"
              class="btn"
              disabled={Boolean(saving.value)}
              onClick={() => void saveCandidate(true)}
            >
              Save + eval
            </button>
          </div>
          {candidateError.value ? <p class="muted small down-text">{candidateError.value}</p> : null}
          {candidates.value.length === 0 ? (
            <p class="muted small">
              No saved MAPPO candidates yet.
              {item.env === "breaker" || item.env === "router"
                ? " Save + eval runs the real Python gate evaluator."
                : " This env has no sandbox evaluator yet — save is replay-only."}
            </p>
          ) : (
            <div class="eval-list">
              {candidates.value.map((meta) => (
                <div class="eval-row" key={meta.id}>
                  <div class="eval-row-head">
                    <strong>{meta.label}</strong>
                    {meta.eval ? (
                      <span class={`status-pill ${(meta.eval.value ?? 0) > 0 ? "promoted" : "evaluated"}`}>
                        {meta.eval.metric ?? "value"} {(meta.eval.value ?? 0).toFixed(3)}
                      </span>
                    ) : (
                      <span class="status-pill unscored">not evaluated</span>
                    )}
                  </div>
                  <div class="eval-values">
                    {meta.eval ? (
                      <>
                        <span>reference {(meta.eval.reference ?? 0).toFixed(3)}</span>
                        <span>{meta.eval.samples ?? meta.eval.seeds ?? 0} samples</span>
                        {meta.eval.variants
                          ? Object.entries(meta.eval.variants).map(([key, value]) => (
                              <span key={key}>
                                {key} {value.toFixed(3)}
                              </span>
                            ))
                          : null}
                      </>
                    ) : (
                      <span>{meta.created_at.slice(0, 16).replace("T", " ")}</span>
                    )}
                  </div>
                  <div class="artifact-actions">
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={Boolean(saving.value)}
                      onClick={() => void loadCandidate(meta.id)}
                    >
                      Load
                    </button>
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={Boolean(saving.value)}
                      onClick={() => void rerunEval(meta.id)}
                    >
                      Run eval
                    </button>
                    {meta.promoted_at ? null : (
                      <a class="btn ghost" href="#/playground/promotions">
                        Review
                      </a>
                    )}
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={
                        Boolean(saving.value) ||
                        !meta.eval ||
                        meta.review?.decision !== "approved" ||
                        Boolean(meta.promoted_at)
                      }
                      title={
                        !meta.eval
                          ? "Run an eval first"
                          : meta.review?.decision !== "approved"
                            ? "Approve in Promotions → Review queue first"
                            : undefined
                      }
                      onClick={() => {
                        promoteId.value = meta.id
                      }}
                    >
                      {meta.promoted_at ? "Promoted" : meta.rolled_back_at ? "Rolled back" : "Promote…"}
                    </button>
                    <button
                      type="button"
                      class="btn ghost"
                      disabled={Boolean(saving.value)}
                      onClick={() => void deleteCandidate(meta.id)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
          {evalLog.value ? <pre class="run-log candidate-log">{evalLog.value}</pre> : null}
          {promoteId.value ? (
            <PromoteDialog
              candidateId={promoteId.value}
              onClose={() => {
                promoteId.value = null
              }}
              onDone={(meta) => {
                candidates.value = candidates.value.map((entry) => (entry.id === meta.id ? meta : entry))
              }}
            />
          ) : null}
        </section>
      </aside>
    </div>
  )
}

interface ExtraLayer {
  id: string
  label: string
  wKey: string
  bKey: string
}

const RPS_LAYERS: ExtraLayer[] = [
  { id: "w1", label: "w1 · input → hidden", wKey: "w1", bKey: "b1" },
  { id: "w2", label: "w2 · hidden → hidden", wKey: "w2", bKey: "b2" },
  { id: "wop", label: "head · op (6)", wKey: "wop", bKey: "bop" },
  { id: "wc", label: "head · contract (62)", wKey: "wc", bKey: "bc" },
  { id: "ws", label: "head · stake (8)", wKey: "ws", bKey: "bs" },
]

function extraLayers(item: ExtraPolicyItem): ExtraLayer[] {
  if (item.kind === "rps") return RPS_LAYERS
  const state = (item.raw.actor_state ?? {}) as Record<string, unknown>
  return Object.keys(state)
    .filter((key) => key.endsWith(".weight"))
    .sort()
    .map((key) => ({
      id: key,
      label: key,
      wKey: key,
      bKey: key.replace(/\.weight$/, ".bias"),
    }))
}

function extraLayerMatrix(raw: Record<string, unknown>, item: ExtraPolicyItem, layer: ExtraLayer): Matrix {
  if (item.kind === "rps") {
    return {
      w: raw[layer.wKey] as number[][],
      b: (raw[layer.bKey] as number[]) ?? [],
    }
  }
  const state = raw.actor_state as Record<string, number[][] | number[]>
  return {
    w: state[layer.wKey] as number[][],
    b: (state[layer.bKey] as number[]) ?? [],
  }
}

function ExtraHeatmap({
  rawSignal,
  item,
  layers,
  layerSignal,
  gainsSignal,
  versionSignal,
  selectedSignal,
  onSelect,
}: {
  rawSignal: Signal<Record<string, unknown>>
  item: ExtraPolicyItem
  layers: ExtraLayer[]
  layerSignal: Signal<string>
  gainsSignal: Signal<Record<string, number>>
  versionSignal: Signal<number>
  selectedSignal: Signal<{ row: number; col: number } | null>
  onSelect: (cell: { row: number; col: number }) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const hover = useSignal<{ row: number; col: number; value: number; x: number; y: number } | null>(null)
  const currentLayer = layers.find((entry) => entry.id === layerSignal.value) ?? layers[0]!
  const gain = gainsSignal.value[currentLayer.id] ?? 1
  versionSignal.value
  const matrix = extraLayerMatrix(rawSignal.value, item, currentLayer)
  const rows = matrix.w.length
  const cols = matrix.w[0]?.length ?? 1

  useSignalEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const layerId = layerSignal.value
    const layer = layers.find((entry) => entry.id === layerId) ?? layers[0]!
    const currentGain = gainsSignal.value[layer.id] ?? 1
    versionSignal.value
    drawMatrixCanvas(
      canvas,
      extraLayerMatrix(rawSignal.value, item, layer),
      currentGain,
      selectedSignal.value,
    )
  })

  return (
    <div class="heatmap-wrap">
      <canvas
        ref={canvasRef}
        class="heatmap"
        width={760}
        height={380}
        onMouseMove={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect()
          const col = Math.min(
            cols - 1,
            Math.max(0, Math.floor(((event.clientX - bounds.left) / bounds.width) * cols)),
          )
          const row = Math.min(
            rows - 1,
            Math.max(0, Math.floor(((event.clientY - bounds.top) / bounds.height) * rows)),
          )
          const value = (matrix.w[row]?.[col] ?? 0) * gain
          hover.value = { row, col, value, x: event.clientX - bounds.left, y: event.clientY - bounds.top }
        }}
        onMouseLeave={() => {
          hover.value = null
        }}
        onClick={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect()
          const col = Math.min(
            cols - 1,
            Math.max(0, Math.floor(((event.clientX - bounds.left) / bounds.width) * cols)),
          )
          const row = Math.min(
            rows - 1,
            Math.max(0, Math.floor(((event.clientY - bounds.top) / bounds.height) * rows)),
          )
          onSelect({ row, col })
        }}
      />
      {hover.value ? (
        <div
          class="heatmap-tip"
          style={{ left: `${Math.min(85, (hover.value.x / 760) * 100)}%`, top: `${hover.value.y + 10}px` }}
        >
          [{hover.value.row}, {hover.value.col}] {hover.value.value.toFixed(4)}
        </div>
      ) : null}
      <div class="heatmap-legend">
        <span class="muted small">
          rows = output neurons ({rows}) · cols = inputs ({cols}) · click a cell to edit
        </span>
        <span class="heatmap-scale">
          <i class="neg" /> negative <i class="pos" /> positive
        </span>
      </div>
    </div>
  )
}

function GenericWeightEditor({ item }: { item: ExtraPolicyItem }) {
  const base = item.raw
  const layers = extraLayers(item)
  const candidate = useSignal<Record<string, unknown>>(JSON.parse(JSON.stringify(base)) as Record<string, unknown>)
  const version = useSignal(0)
  const layerKey = useSignal<string>(layers[0]?.id ?? "")
  const gains = useSignal<Record<string, number>>({})
  const selectedCell = useSignal<{ row: number; col: number } | null>(null)
  const layer = layers.find((entry) => entry.id === layerKey.value) ?? layers[0]!
  version.value
  const matrix = extraLayerMatrix(candidate.value, item, layer)
  const gain = gains.value[layer.id] ?? 1
  const stats = layerStats(matrix, gain)
  const selected = selectedCell.value
  const selectedValue = selected ? (matrix.w[selected.row]?.[selected.col] ?? 0) : 0
  const modified = version.value > 0 || Object.values(gains.value).some((value) => value !== 1)
  const norms = matrix.w
    .map((row, index) => ({
      index,
      norm: Math.sqrt(row.reduce((sum, value) => sum + value * value * gain * gain, 0)),
      bias: (matrix.b[index] ?? 0) * gain,
    }))
    .sort((a, b) => b.norm - a.norm)
    .slice(0, 12)
  const maxNorm = norms[0]?.norm || 1

  const mutateLayer = (fn: (matrix: Matrix) => void) => {
    fn(extraLayerMatrix(candidate.value, item, layer))
    version.value++
  }
  const resetLayer = () => {
    const source = extraLayerMatrix(base, item, layer)
    const target = extraLayerMatrix(candidate.value, item, layer)
    target.w = source.w.map((row) => row.slice())
    if (item.kind === "rps") {
      ;(candidate.value[layer.bKey] as number[]) = source.b.slice()
    } else {
      ;((candidate.value.actor_state as Record<string, number[] | number[][]>)[layer.bKey] as number[]) =
        source.b.slice()
    }
    gains.value = { ...gains.value, [layer.id]: 1 }
    version.value++
  }
  const resetAll = () => {
    candidate.value = JSON.parse(JSON.stringify(base)) as Record<string, unknown>
    gains.value = {}
    selectedCell.value = null
    version.value++
  }
  const addNoise = () => {
    const rng = deterministicNoise((version.value + 41) * 2654435761)
    mutateLayer((target) => {
      for (const row of target.w) {
        for (let i = 0; i < row.length; i++) row[i] = (row[i] ?? 0) + (rng() - 0.5) * 0.2
      }
    })
  }

  return (
    <div class="playground-grid">
      <div class="view-stack">
        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">
                {item.kind === "rps" ? "RPS actor" : "market allocator"} · {layer.label}
              </span>
              <h3>Weights</h3>
            </div>
            <div class="filter-row">
              <label class="gain-control">
                <span class="muted small">layer gain {gain.toFixed(2)}×</span>
                <input
                  type="range"
                  min="0"
                  max="2"
                  step="0.05"
                  value={gain}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    gains.value = { ...gains.value, [layer.id]: value }
                  }}
                />
              </label>
            </div>
          </div>
          <div class="filter-row layer-tabs">
            {layers.map((entry) => (
              <button
                key={entry.id}
                type="button"
                class={`filter ${layer.id === entry.id ? "active" : ""}`}
                onClick={() => {
                  layerKey.value = entry.id
                  selectedCell.value = null
                }}
              >
                {entry.id === "w1" || entry.id === "w2"
                  ? entry.id
                  : item.kind === "rps"
                    ? entry.id
                    : entry.id.replace("net.", "layer ").replace(".weight", "")}
              </button>
            ))}
          </div>
          <ExtraHeatmap
            rawSignal={candidate}
            item={item}
            layers={layers}
            layerSignal={layerKey}
            gainsSignal={gains}
            versionSignal={version}
            selectedSignal={selectedCell}
            onSelect={(cell) => {
              selectedCell.value = cell
            }}
          />
          <div class="heatmap-stats">
            <span>
              <em>shape</em> {stats.rows}×{stats.cols}
            </span>
            <span>
              <em>min</em> {stats.min.toFixed(3)}
            </span>
            <span>
              <em>max</em> {stats.max.toFixed(3)}
            </span>
            <span>
              <em>mean</em> {stats.mean.toFixed(3)}
            </span>
            <span>
              <em>std</em> {stats.std.toFixed(3)}
            </span>
            <span>
              <em>zeros</em> {stats.zeros}/{stats.count}
            </span>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">perturb · local sandbox only</span>
              <h3>Edit weights</h3>
            </div>
            <span class={`status-pill ${modified ? "evaluated" : "unscored"}`}>{modified ? "modified" : "baseline"}</span>
          </div>
          <div class="filter-row">
            <button type="button" class="btn" onClick={addNoise}>
              Add noise
            </button>
            <button type="button" class="btn" onClick={resetLayer}>
              Reset layer
            </button>
            <button type="button" class="btn ghost" onClick={resetAll}>
              Reset policy
            </button>
          </div>
          {selected ? (
            <div class="weight-editor">
              <span class="eyebrow">
                weight [{selected.row}, {selected.col}] · {layer.label}
              </span>
              <div class="weight-editor-row">
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.005}
                  value={selectedValue}
                  onInput={(event) => {
                    const value = Number((event.target as HTMLInputElement).value)
                    const valid = extraLayerMatrix(candidate.value, item, layer)
                    ;(valid.w[selected.row] as number[])[selected.col] = value
                    version.value++
                  }}
                />
                <span class="weight-value">{selectedValue.toFixed(4)}</span>
                <button
                  type="button"
                  class="btn ghost"
                  onClick={() => {
                    const valid = extraLayerMatrix(candidate.value, item, layer)
                    ;(valid.w[selected.row] as number[])[selected.col] = 0
                    version.value++
                  }}
                >
                  Zero
                </button>
              </div>
            </div>
          ) : (
            <p class="muted small">Click any heatmap cell to edit that weight.</p>
          )}
          <p class="muted small">
            Explainer lab: these weights have no browser replay harness yet, so edits stay local and aren't saved or
            promoted. Reset restores the original file values.
          </p>
        </section>
      </div>

      <aside class="playground-score">
        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">output neuron L2 norms · {layer.label}</span>
              <h3>Head shape</h3>
            </div>
          </div>
          <div class="norm-list">
            {norms.map((row) => (
              <div class="norm-row" key={row.index}>
                <span class="norm-index">#{row.index}</span>
                <div class="norm-bar">
                  <i style={{ width: `${(row.norm / maxNorm) * 100}%` }} />
                </div>
                <span class="norm-value">{row.norm.toFixed(3)}</span>
                <span class="norm-bias muted small">bias {row.bias.toFixed(3)}</span>
              </div>
            ))}
          </div>
          <p class="muted small">
            Top output rows by weight norm. Changing a layer's gain or adding noise reshapes these norms live, showing
            which action/contract/stake or allocator outputs dominate.
          </p>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">file</span>
              <h3>{item.title}</h3>
            </div>
          </div>
          <div class="branch-artifact">{item.artifact}</div>
          <div class="metric-chips" style={{ marginTop: "8px" }}>
            {Object.entries(item.metrics).map(([key, value]) => (
              <span class="metric-chip" key={key}>
                <em>{key}</em> {value}
              </span>
            ))}
          </div>
        </section>
      </aside>
    </div>
  )
}

interface HybridTraceStep {
  step: number
  block: number
  anchor: Record<string, number>[]
  proposal: Record<string, number>[]
  safe: Record<string, number>[]
  overridden: boolean
  reason: string
  reward: number
  fixed_event?: string | null
}

interface HybridTraceResponse {
  env: string
  seed: number
  agents?: string[]
  summary: {
    steps: number
    overrides: number
    violations: number
    total_reward: number
    outcome: Record<string, number | string>
  }
  trace: HybridTraceStep[]
}

const ACTION_LABELS = ["plan", "do", "rest", "reschedule", "spend", "save", "bill", "review"] as const
const OUTCOME_LABELS: Record<string, string> = {
  completed: "tasks done",
  social_connection: "social",
  mental_health: "mental health",
  career_completed: "career tasks",
  breaks_taken: "breaks",
  plans_reviewed: "plans",
  missed_bills: "missed bills",
  overdraft: "overdraft",
  stress: "stress",
  savings: "saved",
  balance: "balance",
}

function hybridActionPills(actions: Record<string, number>[], agents: string[] = []) {
  return (
    <>
      {actions.map((action, index) => {
        const verb = ACTION_LABELS[action.action] ?? `a${action.action}`
        const detail =
          action.action === 1
            ? ` #${action.target}`
            : action.action === 4 || action.action === 5
              ? ` ×${action.amount}`
              : ""
        const who = agents[index] ? `${agents[index]}: ` : ""
        return (
          <span
            class="action-pill"
            key={`${index}-${action.action}-${action.target}-${action.amount}`}
          >
            {who}
            {verb}
            {detail}
          </span>
        )
      })}
    </>
  )
}

function HybridTracePanel() {
  const query = useQuery<HybridTraceResponse>(() => ({
    queryKey: ["hybrid-trace"],
    queryFn: async () => {
      const response = await serviceFetch("/api/playground/hybrid-trace")
      if (!response.ok) throw new Error(`Failed to load hybrid trace (${response.status})`)
      return (await response.json()) as HybridTraceResponse
    },
  }))
  const data = query.data.value
  if (query.error.value) {
    return (
      <section class="panel hybrid-trace">
        <div class="panel-head">
          <div>
            <span class="eyebrow">hybrid anchored layer</span>
            <h3>Brandon trace</h3>
          </div>
        </div>
        <p class="muted small">Couldn’t load the trace. Make sure the trace script can run.</p>
        <button type="button" class="btn ghost" onClick={() => void query.refetch()}>
          Try again
        </button>
      </section>
    )
  }
  if (!data) {
    return (
      <section class="panel hybrid-trace">
        <p class="muted small">Loading Brandon’s day through the shield…</p>
      </section>
    )
  }
  const agents = data.agents ?? []
  const outcome = data.summary.outcome
  const chips = Object.entries(outcome).filter(([key]) => key in OUTCOME_LABELS)
  return (
    <section class="panel hybrid-trace" aria-labelledby="hybrid-trace-heading">
      <div class="panel-head">
        <div>
          <span class="eyebrow">Brandon trace · proposal → shield → action</span>
          <div class="hybrid-trace-title">
            <h3 id="hybrid-trace-heading">Watch the shield think</h3>
            <span class="status-pill good">0 violations</span>
          </div>
          <p class="hybrid-trace-sub">
            Brandon’s agents pitch a move; the shield says yes or swaps in something safer. The swaps
            are the interesting bits — health, attention, relationships and money all get a vote.
          </p>
        </div>
        <span class="metric-chip">
          <em>reward</em> {data.summary.total_reward.toFixed(2)}
        </span>
      </div>
      <div class="hybrid-chips">
        <span class="metric-chip">
          <em>steps</em> {data.summary.steps}
        </span>
        <span class={`metric-chip ${data.summary.overrides > 0 ? "warn" : "good"}`}>
          <em>shield overrides</em> {data.summary.overrides}
        </span>
        {chips.map(([key, value]) => (
          <span class="metric-chip" key={key}>
            <em>{OUTCOME_LABELS[key]}</em>{" "}
            {typeof value === "number" ? Number(value.toFixed(2)) : value}
          </span>
        ))}
      </div>
      <div class="table-scroll">
        <table aria-label="Brandon proposal and shielded actions by step">
          <caption class="sr-only">
            Each row shows the agents’ proposed action, the shielded action that ran, whether it was overridden, and
            the reward.
          </caption>
          <thead>
            <tr>
              <th scope="col">Block</th>
              <th scope="col">Proposal</th>
              <th scope="col">Shielded action</th>
              <th scope="col">Gate</th>
              <th scope="col">Reward</th>
            </tr>
          </thead>
          <tbody>
            {data.trace.slice(0, 8).map((row) => (
              <tr key={row.step}>
                <td>
                  {row.step + 1}
                  {row.fixed_event ? <span class="muted small"> · {row.fixed_event}</span> : null}
                </td>
                <td>{hybridActionPills(row.proposal, agents)}</td>
                <td>{hybridActionPills(row.safe, agents)}</td>
                <td class={row.overridden ? "override-yes" : "override-no"}>
                  {row.overridden ? `overridden · ${row.reason}` : "clean"}
                </td>
                <td>{row.reward.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details>
        <summary>Show the full trace JSON</summary>
        <pre class="hybrid-trace-pre">{JSON.stringify(data.trace, null, 2)}</pre>
      </details>
    </section>
  )
}

function PolicyLabView({ branchId }: { branchId?: string }) {
  const query = useQuery<PlaygroundData>(() => ({
    queryKey: ["playground-data"],
    queryFn: async () => {
      const response = await fetch(`${import.meta.env.BASE_URL}playground-data.json`, { cache: "no-store" })
      if (!response.ok) throw new Error(`Failed to load playground data (${response.status})`)
      return (await response.json()) as PlaygroundData
    },
  }))
  const selectedId = useSignal("")

  const data = query.data.value
  if (query.isLoading.value && !data) {
    return (
      <div class="view-stack">
        <p class="muted">Loading policy lab…</p>
      </div>
    )
  }
  if (query.error.value || !data) {
    return (
      <section class="panel">
        <p class="empty">Could not load playground data. Run <code>bun scripts/sync-data.ts</code>.</p>
      </section>
    )
  }
  const homeoOptions = data.policies.map((item) => ({ kind: "homeo" as const, ...item }))
  const mappoOptions = (data.mappoPolicies ?? []).map((item) => ({ kind: "mappo" as const, ...item }))
  const extraOptions = data.extraPolicies ?? []
  const options = [...homeoOptions, ...mappoOptions, ...extraOptions]
  const initial =
    options.find((policy) => policy.id === selectedId.value) ??
    options.find((policy) => policy.family === branchId) ??
    options.find((policy) => policy.kind === "homeo" && policy.branch === branchId) ??
    options[0]
  if (!initial) return <p class="empty">No editable policies found.</p>
  const active = options.find((policy) => policy.id === initial.id) ?? initial
  return (
    <div class="view-stack">
      <HybridTracePanel />
      <div class="hero-line">
        <div>
          <span class="eyebrow">playground · policy lab</span>
          <h2>Weights &amp; policies</h2>
          <p class="muted">
            Tweak homeoSociety MLP layers or MAPPO actors and watch action-match accuracy shift live on real rollouts.
          </p>
        </div>
        <label class="policy-picker">
          <span class="eyebrow">policy</span>
          <select
            class="preset-select"
            value={active.id}
            onChange={(event) => {
              selectedId.value = (event.target as HTMLSelectElement).value
            }}
          >
            <optgroup label="homeoSociety branch MLPs">
              {homeoOptions.map((policy) => (
                <option key={policy.id} value={policy.id}>
                  {policy.family} · {policy.title}
                </option>
              ))}
            </optgroup>
            {mappoOptions.length > 0 ? (
              <optgroup label="MAPPO actors">
                {mappoOptions.map((policy) => (
                  <option key={policy.id} value={policy.id}>
                    {policy.family} · {policy.title}
                  </option>
                ))}
              </optgroup>
            ) : null}
            {extraOptions.length > 0 ? (
              <optgroup label="RPS & market weights">
                {extraOptions.map((policy) => (
                  <option key={policy.id} value={policy.id}>
                    {policy.family} · {policy.title}
                  </option>
                ))}
              </optgroup>
            ) : null}
          </select>
        </label>
      </div>
      <section class="panel policy-meta">
        <div class="policy-meta-main">
          <strong>{active.title}</strong>
          <span class="branch-artifact">{active.artifact}</span>
        </div>
        <div class="metric-chips">
          {Object.entries(active.metrics).map(([key, value]) => (
            <span class="metric-chip" key={key}>
              <em>{key}</em> {value}
            </span>
          ))}
        </div>
      </section>
      {active.kind === "homeo" ? (
        <PolicyEditor key={active.id} item={active} data={data} />
      ) : active.kind === "mappo" ? (
        <MappoEditor key={active.id} item={active} data={data} />
      ) : (
        <GenericWeightEditor key={active.id} item={active} />
      )}
    </div>
  )
}

export function PlaygroundView({ branchId }: { branchId?: string }) {
  const chamber = branchId === "chamber"
  const promotions = branchId === "promotions"
  return (
    <div class="view-stack">
      <nav class="subtabs" aria-label="Playground sections">
        <a class={chamber || promotions ? "subtab" : "subtab active"} href="#/playground">
          Weights lab
        </a>
        <a class={chamber ? "subtab active" : "subtab"} href="#/playground/chamber">
          Agent chamber
        </a>
        <a class={promotions ? "subtab active" : "subtab"} href="#/playground/promotions">
          Promotions
        </a>
      </nav>
      {chamber ? <ChamberView /> : promotions ? <PromotionsView /> : <PolicyLabView branchId={branchId} />}
    </div>
  )
}
