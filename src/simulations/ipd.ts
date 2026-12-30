import { makeRng } from "./random"
import { argmaxAction, PolicyEvaluator } from "./policy"

export type Move = "C" | "D"
export type Strategy =
  | "always-cooperate"
  | "always-defect"
  | "tit-for-tat"
  | "grudger"
  | "generous-tit-for-tat"
  | "random"
  | "pavlov"

export const STRATEGIES: Strategy[] = [
  "always-cooperate",
  "always-defect",
  "tit-for-tat",
  "grudger",
  "generous-tit-for-tat",
  "random",
  "pavlov",
]

export const STRATEGY_LABELS: Record<Strategy, string> = {
  "always-cooperate": "All-C",
  "always-defect": "All-D",
  "tit-for-tat": "TFT",
  grudger: "Grudger",
  "generous-tit-for-tat": "Gen-TFT",
  random: "Random",
  pavlov: "Pavlov",
}

export interface IpdAgent {
  id: number
  name: string
  strategy: Strategy
  score: number
  reputation: number
  lastMove: Move | null
}

export interface IpdEdge {
  a: number
  b: number
  aMove: Move
  bMove: Move
  aPayoff: number
  bPayoff: number
}

export interface IpdSnapshot {
  kind: "ipd"
  seed: string
  round: number
  agents: IpdAgent[]
  edges: IpdEdge[]
  stats: {
    cooperationRate: number
    avgScore: number
    totalMatches: number
    topAgent: string
  }
  history: { round: number; coop: number; avg: number }[]
  events: string[]
  externalPolicy: boolean
}

const POLICY_ACTIONS = ["C", "D"] as const
const POLICY_FEATURES = 7
const NAMES = ["Ada", "Ben", "Cleo", "Dax", "Eve", "Fay", "Gus", "Hal", "Ivy", "Jon", "Kit", "Lou"]
const PAYOFF: Record<Move, Record<Move, number>> = {
  C: { C: 3, D: 0 },
  D: { C: 5, D: 1 },
}

interface Memory {
  oppLast: Move
  ownLast: Move
  betrayed: boolean
}

interface AgentState {
  agent: IpdAgent
  memories: Map<number, Memory>
}

export class IpdSim {
  readonly kind = "ipd" as const
  readonly seed: string
  round = 0
  agents: AgentState[]
  edges: IpdEdge[] = []
  history: { round: number; coop: number; avg: number }[] = []
  events: string[] = []
  totalMatches = 0
  private rng: () => number
  private policy: PolicyEvaluator | null = null

  setPolicy(spec: unknown): void {
    this.policy = spec === null ? null : new PolicyEvaluator(spec, POLICY_FEATURES, POLICY_ACTIONS)
  }

  constructor(seed: string, count = 12) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.agents = Array.from({ length: count }, (_, i) => ({
      agent: {
        id: i,
        name: NAMES[i % NAMES.length]!,
        strategy: STRATEGIES[i % STRATEGIES.length]!,
        score: 0,
        reputation: 0.5,
        lastMove: null,
      },
      memories: new Map(),
    }))
  }

  private log(line: string): void {
    this.events.push(`r${this.round} ${line}`)
    if (this.events.length > 24) this.events.shift()
  }

  private choose(state: AgentState, opponentId: number): Move {
    const strategy = state.agent.strategy
    const memory = state.memories.get(opponentId)
    const oppLast = memory?.oppLast
    if (this.policy) {
      const opponent = this.agents.find((s) => s.agent.id === opponentId)?.agent
      const features = [
        1,
        oppLast === "C" ? 1 : 0,
        oppLast === "D" ? 1 : 0,
        memory?.ownLast === "C" ? 1 : 0,
        memory?.ownLast === "D" ? 1 : 0,
        state.agent.reputation,
        opponent?.reputation ?? 0.5,
      ]
      return argmaxAction(this.policy.scores(features), POLICY_ACTIONS) as Move
    }
    switch (strategy) {
      case "always-cooperate":
        return "C"
      case "always-defect":
        return "D"
      case "tit-for-tat":
        return oppLast ?? "C"
      case "grudger":
        return memory?.betrayed ? "D" : "C"
      case "generous-tit-for-tat":
        if (oppLast === "D") return this.rng() < 0.15 ? "C" : "D"
        return "C"
      case "random":
        return this.rng() < 0.5 ? "C" : "D"
      case "pavlov": {
        if (!memory) return "C"
        if (memory.ownLast === "D" && memory.oppLast === "D") return "C"
        if (memory.ownLast === "C" && memory.oppLast === "D") return "D"
        return memory.ownLast
      }
    }
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tick()
  }

  private tick(): void {
    this.round++
    const n = this.agents.length
    const moves = new Map<string, Move>()
    for (let i = 0; i < n; i++) {
      const a = this.agents[i]!
      const b = this.agents[(i + 1) % n]!
      moves.set(`${i}-${(i + 1) % n}`, this.choose(a, b.agent.id))
      moves.set(`${(i + 1) % n}-${i}`, this.choose(b, a.agent.id))
    }

    const edges: IpdEdge[] = []
    const pairSeen = new Set<string>()
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n
      const key = i < j ? `${i}-${j}` : `${j}-${i}`
      if (pairSeen.has(key)) continue
      pairSeen.add(key)
      const a = this.agents[i]!
      const b = this.agents[j]!
      const aMove = moves.get(`${i}-${j}`) ?? "C"
      const bMove = moves.get(`${j}-${i}`) ?? "C"
      const aPayoff = PAYOFF[aMove][bMove]
      const bPayoff = PAYOFF[bMove][aMove]
      a.agent.score += aPayoff
      b.agent.score += bPayoff
      const aMem = a.memories.get(b.agent.id)
      a.memories.set(b.agent.id, {
        oppLast: bMove,
        ownLast: aMove,
        betrayed: (aMem?.betrayed ?? false) || bMove === "D",
      })
      const bMem = b.memories.get(a.agent.id)
      b.memories.set(a.agent.id, {
        oppLast: aMove,
        ownLast: bMove,
        betrayed: (bMem?.betrayed ?? false) || aMove === "D",
      })
      a.agent.lastMove = aMove
      b.agent.lastMove = bMove
      edges.push({ a: i, b: j, aMove, bMove, aPayoff, bPayoff })
      this.totalMatches++
      const line = `${a.agent.name} (${STRATEGY_LABELS[a.agent.strategy]}) vs ${b.agent.name} (${STRATEGY_LABELS[b.agent.strategy]}): ${aMove} vs ${bMove} → ${aPayoff} / ${bPayoff}`
      if (aMove === "D" || bMove === "D") this.log(line)
    }
    this.edges = edges

    for (const state of this.agents) {
      const edgeMoves = edges.filter((e) => e.a === state.agent.id || e.b === state.agent.id)
      const coop = edgeMoves.filter((e) => (e.a === state.agent.id ? e.aMove : e.bMove) === "C").length
      const total = Math.max(1, edgeMoves.length)
      state.agent.reputation = Number((state.agent.reputation * 0.7 + (coop / total) * 0.3).toFixed(3))
    }

    const coopMoves = edges.reduce((count, e) => count + (e.aMove === "C" ? 1 : 0) + (e.bMove === "C" ? 1 : 0), 0)
    const coop = coopMoves / Math.max(1, edges.length * 2)
    const avg = this.agents.reduce((sum, s) => sum + s.agent.score, 0) / Math.max(1, this.agents.length)
    this.history.push({ round: this.round, coop: Number(coop.toFixed(3)), avg: Number(avg.toFixed(2)) })
    if (this.history.length > 80) this.history.shift()
  }

  snapshot(): IpdSnapshot {
    const agents = this.agents.map((s) => ({ ...s.agent }))
    const top = [...agents].sort((a, b) => b.score - a.score)[0]
    const coopMoves = this.edges.reduce(
      (count, e) => count + (e.aMove === "C" ? 1 : 0) + (e.bMove === "C" ? 1 : 0),
      0,
    )
    const cooperationRate = this.edges.length ? coopMoves / (this.edges.length * 2) : 0
    const avgScore = agents.length ? agents.reduce((s, a) => s + a.score, 0) / agents.length : 0
    return {
      kind: this.kind,
      seed: this.seed,
      round: this.round,
      agents,
      edges: this.edges.map((e) => ({ ...e })),
      stats: {
        cooperationRate: Number(cooperationRate.toFixed(3)),
        avgScore: Number(avgScore.toFixed(2)),
        totalMatches: this.totalMatches,
        topAgent: top?.name ?? "—",
      },
      history: this.history.map((h) => ({ ...h })),
      events: [...this.events],
      externalPolicy: this.policy !== null,
    }
  }
}
