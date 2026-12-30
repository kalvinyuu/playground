import { makeRng, pick } from "./random"
import { argmaxAction, PolicyEvaluator } from "./policy"

export interface SugarAgent {
  id: number
  name: string
  x: number
  y: number
  sugar: number
  spice: number
  vision: number
  metSugar: number
  metSpice: number
  age: number
}

export interface SugarSnapshot {
  kind: "sugarscape"
  seed: string
  gen: number
  width: number
  height: number
  sugar: number[][]
  spice: number[][]
  agents: SugarAgent[]
  stats: {
    population: number
    births: number
    deaths: number
    trades: number
    meanWealth: number
    maxWealth: number
    gini: number
  }
  history: { gen: number; pop: number; mean: number; gini: number }[]
  events: string[]
  externalPolicy: boolean
}

const POLICY_ACTIONS = ["stay", "N", "S", "E", "W"] as const
const POLICY_FEATURES = 13

const W = 26
const H = 16
const MAX_POP = 110
const MAX_RESOURCE = 4
const NAMES = [
  "Ada",
  "Ben",
  "Cleo",
  "Dax",
  "Eve",
  "Fay",
  "Gus",
  "Hal",
  "Ivy",
  "Jon",
  "Kit",
  "Lou",
]

function gini(wealth: number[]): number {
  if (wealth.length <= 1) return 0
  const sorted = [...wealth].sort((a, b) => a - b)
  const total = sorted.reduce((sum, v) => sum + v, 0)
  if (total <= 0) return 0
  let cumulative = 0
  for (let i = 0; i < sorted.length; i++) cumulative += (i + 1) * sorted[i]!
  return Math.max(0, Math.min(1, (2 * cumulative) / (sorted.length * total) - (sorted.length + 1) / sorted.length))
}

export class SugarscapeSim {
  readonly kind = "sugarscape" as const
  readonly seed: string
  width = W
  height = H
  gen = 0
  sugar: number[][]
  spice: number[][]
  capacitySugar: number[][]
  capacitySpice: number[][]
  agents: SugarAgent[] = []
  births = 0
  deaths = 0
  trades = 0
  events: string[] = []
  history: { gen: number; pop: number; mean: number; gini: number }[] = []
  private rng: () => number
  private nextId = 1
  private policy: PolicyEvaluator | null = null

  setPolicy(spec: unknown): void {
    this.policy = spec === null ? null : new PolicyEvaluator(spec, POLICY_FEATURES, POLICY_ACTIONS)
  }

  private policyFeatures(agent: SugarAgent): number[] {
    const cell = (x: number, y: number): [number, number] => {
      if (x < 0 || y < 0 || x >= W || y >= H) return [0, 0]
      return [this.sugar[y]![x]! / MAX_RESOURCE, this.spice[y]![x]! / MAX_RESOURCE]
    }
    const cur = cell(agent.x, agent.y)
    const north = cell(agent.x, agent.y - 1)
    const south = cell(agent.x, agent.y + 1)
    const east = cell(agent.x + 1, agent.y)
    const west = cell(agent.x - 1, agent.y)
    return [
      1,
      Math.min(2, agent.sugar / 50),
      Math.min(2, agent.spice / 50),
      cur[0],
      cur[1],
      north[0],
      north[1],
      south[0],
      south[1],
      east[0],
      east[1],
      west[0],
      west[1],
    ]
  }

  constructor(seed: string) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.capacitySugar = Array.from({ length: H }, () => Array(W).fill(0))
    this.capacitySpice = Array.from({ length: H }, () => Array(W).fill(0))
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const sugarHill = Math.exp(-((x - 6) ** 2 / 64 + (y - H / 2) ** 2 / 130))
        const spiceHill = Math.exp(-((x - 20) ** 2 / 64 + (y - H / 2) ** 2 / 130))
        this.capacitySugar[y]![x] = Math.round(MAX_RESOURCE * sugarHill)
        this.capacitySpice[y]![x] = Math.round(MAX_RESOURCE * spiceHill)
      }
    }
    this.sugar = this.capacitySugar.map((row) => [...row])
    this.spice = this.capacitySpice.map((row) => [...row])
    const used = new Set<string>()
    for (let i = 0; i < 46; i++) {
      let x = 0
      let y = 0
      for (let tries = 0; tries < 200; tries++) {
        x = Math.floor(this.rng() * W)
        y = Math.floor(this.rng() * H)
        if (!used.has(`${x},${y}`)) break
      }
      used.add(`${x},${y}`)
      this.agents.push({
        id: this.nextId++,
        name: pick(this.rng, NAMES),
        x,
        y,
        sugar: 12 + Math.floor(this.rng() * 22),
        spice: 12 + Math.floor(this.rng() * 22),
        vision: 1 + Math.floor(this.rng() * 4),
        metSugar: 1 + Math.floor(this.rng() * 2),
        metSpice: 1 + Math.floor(this.rng() * 2),
        age: 0,
      })
    }
    this.recordHistory()
  }

  private log(line: string): void {
    this.events.push(`g${this.gen} ${line}`)
    if (this.events.length > 20) this.events.shift()
  }

  private recordHistory(): void {
    const wealth = this.agents.map((a) => a.sugar + a.spice)
    const mean = wealth.length ? wealth.reduce((s, v) => s + v, 0) / wealth.length : 0
    this.history.push({
      gen: this.gen,
      pop: this.agents.length,
      mean: Number(mean.toFixed(2)),
      gini: Number(gini(wealth).toFixed(3)),
    })
    if (this.history.length > 80) this.history.shift()
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tick()
  }

  private tick(): void {
    this.gen++
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        this.sugar[y]![x] = Math.min(this.capacitySugar[y]![x]!, this.sugar[y]![x]! + 1)
        this.spice[y]![x] = Math.min(this.capacitySpice[y]![x]!, this.spice[y]![x]! + 1)
      }
    }

    const occupancy = new Map<string, SugarAgent>()
    for (const a of this.agents) occupancy.set(`${a.x},${a.y}`, a)
    const order = [...this.agents].sort(() => this.rng() - 0.5)
    const dead = new Set<number>()

    const moveAgent = (a: SugarAgent) => {
      let bestX = a.x
      let bestY = a.y
      if (this.policy) {
        const action = argmaxAction(this.policy.scores(this.policyFeatures(a)), POLICY_ACTIONS)
        const dx = action === "E" ? 1 : action === "W" ? -1 : 0
        const dy = action === "S" ? 1 : action === "N" ? -1 : 0
        const nx = a.x + dx
        const ny = a.y + dy
        if (nx >= 0 && ny >= 0 && nx < W && ny < H) {
          const occupant = occupancy.get(`${nx},${ny}`)
          if (!occupant || occupant === a) {
            bestX = nx
            bestY = ny
          }
        }
      } else {
        let bestScore = -1
        for (let dy = -a.vision; dy <= a.vision; dy++) {
          for (let dx = -a.vision; dx <= a.vision; dx++) {
            const x = a.x + dx
            const y = a.y + dy
            if (x < 0 || y < 0 || x >= W || y >= H) continue
            const occupant = occupancy.get(`${x},${y}`)
            if (occupant && occupant !== a) continue
            const score =
              this.sugar[y]![x]! * (a.sugar < 12 ? 2 : a.metSpice) +
              this.spice[y]![x]! * (a.spice < 12 ? 2 : a.metSugar) +
              this.rng() * 0.01
            if (score > bestScore) {
              bestScore = score
              bestX = x
              bestY = y
            }
          }
        }
      }
      occupancy.delete(`${a.x},${a.y}`)
      a.x = bestX
      a.y = bestY
      occupancy.set(`${a.x},${a.y}`, a)
      a.sugar += this.sugar[a.y]![a.x]!
      a.spice += this.spice[a.y]![a.x]!
      this.sugar[a.y]![a.x] = 0
      this.spice[a.y]![a.x] = 0
    }

    for (const a of order) {
      moveAgent(a)
      a.sugar -= a.metSugar
      a.spice -= a.metSpice
      a.age++
      if (a.sugar <= 0 || a.spice <= 0) {
        dead.add(a.id)
        occupancy.delete(`${a.x},${a.y}`)
        this.deaths++
        this.log(`${a.name} starved at (${a.x},${a.y})`)
        continue
      }
      if (a.sugar >= 30 && a.spice >= 30 && a.age > 2 && this.agents.length < MAX_POP) {
        const dirs = [
          [1, 0],
          [-1, 0],
          [0, 1],
          [0, -1],
        ]
        for (const [dx, dy] of dirs) {
          const nx = a.x + dx!
          const ny = a.y + dy!
          if (nx < 0 || ny < 0 || nx >= W || ny >= H || occupancy.has(`${nx},${ny}`)) continue
          const child: SugarAgent = {
            id: this.nextId++,
            name: pick(this.rng, NAMES),
            x: nx,
            y: ny,
            sugar: Math.floor(a.sugar / 2),
            spice: Math.floor(a.spice / 2),
            vision: Math.max(1, Math.min(4, a.vision + (this.rng() < 0.3 ? (this.rng() < 0.5 ? -1 : 1) : 0))),
            metSugar: Math.max(1, Math.min(3, a.metSugar + (this.rng() < 0.2 ? 1 : 0))),
            metSpice: Math.max(1, Math.min(3, a.metSpice + (this.rng() < 0.2 ? 1 : 0))),
            age: 0,
          }
          a.sugar -= Math.ceil(a.sugar / 2)
          a.spice -= Math.ceil(a.spice / 2)
          this.agents.push(child)
          occupancy.set(`${nx},${ny}`, child)
          this.births++
          this.log(`${a.name} had ${child.name}`)
          break
        }
      }
    }
    if (dead.size) this.agents = this.agents.filter((a) => !dead.has(a.id))

    // Simple 1:1 barter between adjacent neighbours with opposite surpluses.
    const traded = new Set<string>()
    for (const a of this.agents) {
      const dirs = [
        [1, 0],
        [0, 1],
      ]
      for (const [dx, dy] of dirs) {
        const b = occupancy.get(`${a.x + dx!},${a.y + dy!}`)
        if (!b || b === a || dead.has(b.id)) continue
        const pair = a.id < b.id ? `${a.id}-${b.id}` : `${b.id}-${a.id}`
        if (traded.has(pair)) continue
        if (a.sugar > a.metSugar * 8 && b.spice > b.metSpice * 8 && a.spice < b.spice && b.sugar < a.sugar) {
          const amount = Math.min(2, Math.floor(Math.min(a.sugar - a.metSugar * 4, b.spice - b.metSpice * 4)))
          if (amount > 0) {
            a.sugar -= amount
            b.sugar += amount
            b.spice -= amount
            a.spice += amount
            this.trades++
            traded.add(pair)
            this.log(`${a.name} traded ${amount} sugar to ${b.name} for spice`)
          }
        }
      }
    }
    this.recordHistory()
  }

  snapshot(): SugarSnapshot {
    const wealth = this.agents.map((a) => a.sugar + a.spice)
    const meanWealth = wealth.length ? wealth.reduce((s, v) => s + v, 0) / wealth.length : 0
    const maxWealth = wealth.length ? Math.max(...wealth) : 0
    return {
      kind: this.kind,
      seed: this.seed,
      gen: this.gen,
      width: W,
      height: H,
      sugar: this.sugar.map((row) => [...row]),
      spice: this.spice.map((row) => [...row]),
      agents: this.agents.map((a) => ({ ...a })),
      stats: {
        population: this.agents.length,
        births: this.births,
        deaths: this.deaths,
        trades: this.trades,
        meanWealth: Number(meanWealth.toFixed(2)),
        maxWealth,
        gini: Number(gini(wealth).toFixed(3)),
      },
      history: this.history.map((h) => ({ ...h })),
      events: [...this.events],
      externalPolicy: this.policy !== null,
    }
  }
}
