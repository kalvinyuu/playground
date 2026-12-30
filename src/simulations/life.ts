import { makeRng } from "./random"

export interface LifeRule {
  id: LifeRuleId
  label: string
  birth: string
  survive: string
}

export type LifeRuleId = "life" | "highlife" | "seeds" | "daynight"

export const LIFE_RULES: LifeRule[] = [
  { id: "life", label: "Conway Life", birth: "3", survive: "23" },
  { id: "highlife", label: "HighLife", birth: "36", survive: "23" },
  { id: "seeds", label: "Seeds", birth: "2", survive: "" },
  { id: "daynight", label: "Day & Night", birth: "3678", survive: "34678" },
]

export interface LifeSnapshot {
  kind: "life"
  seed: string
  gen: number
  width: number
  height: number
  cells: number[]
  rule: LifeRuleId
  rules: LifeRule[]
  stats: { population: number; density: number }
  history: { gen: number; pop: number }[]
  events: string[]
  externalPolicy: boolean
}

const W = 44
const H = 28

export class LifeSim {
  readonly kind = "life" as const
  readonly seed: string
  gen = 0
  width = W
  height = H
  cells: number[] = Array.from({ length: W * H }, () => 0)
  rule: LifeRuleId = "life"
  history: { gen: number; pop: number }[] = []
  events: string[] = []
  private rng: () => number

  constructor(seed: string) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.randomize()
  }

  setPolicy(_spec?: unknown): void {
    throw new Error("external policies are not supported for cellular automata")
  }

  private ruleDef(): LifeRule {
    return LIFE_RULES.find((rule) => rule.id === this.rule) ?? LIFE_RULES[0]!
  }

  private log(line: string): void {
    this.events.push(`g${this.gen} ${line}`)
    if (this.events.length > 12) this.events.shift()
  }

  private population(): number {
    let pop = 0
    for (const cell of this.cells) if (cell) pop++
    return pop
  }

  private randomize(): void {
    for (let i = 0; i < this.cells.length; i++) this.cells[i] = this.rng() < 0.28 ? 1 : 0
    this.recordHistory()
  }

  private recordHistory(): void {
    this.history.push({ gen: this.gen, pop: this.population() })
    if (this.history.length > 80) this.history.shift()
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tick()
  }

  private tick(): void {
    const { birth, survive } = this.ruleDef()
    const next = Array.from({ length: W * H }, () => 0)
    let born = 0
    let died = 0
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let neighbours = 0
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue
            const nx = (x + dx + W) % W
            const ny = (y + dy + H) % H
            neighbours += this.cells[ny * W + nx]!
          }
        }
        const alive = this.cells[y * W + x] === 1
        const nextAlive = alive
          ? survive.includes(String(neighbours))
          : birth.includes(String(neighbours))
        if (nextAlive) next[y * W + x] = 1
        if (nextAlive && !alive) born++
        if (alive && !nextAlive) died++
      }
    }
    this.cells = next
    this.gen++
    this.recordHistory()
    if (born || died) {
      if (this.gen % 10 === 0 || this.population() === 0)
        this.log(`pop ${this.population()} (+${born} / -${died})`)
    } else if (this.gen % 20 === 0) {
      this.log("still life reached")
    }
  }

  act(command: unknown): void {
    const cmd = (command ?? {}) as Record<string, unknown>
    const action = String(cmd.action ?? "")
    if (action === "toggle") {
      const x = Math.floor(Number(cmd.x))
      const y = Math.floor(Number(cmd.y))
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x >= W || y >= H) return
      this.cells[y * W + x] = this.cells[y * W + x] ? 0 : 1
      this.recordHistory()
      return
    }
    if (action === "setRule") {
      const rule = String(cmd.rule ?? "")
      if (!LIFE_RULES.some((item) => item.id === rule)) throw new Error("unknown life rule")
      this.rule = rule as LifeRuleId
      this.log(`rule set to ${this.ruleDef().label}`)
      return
    }
    if (action === "clear") {
      this.cells.fill(0)
      this.recordHistory()
      this.log("cleared grid")
      return
    }
    if (action === "randomize") {
      this.randomize()
      this.log("randomised grid")
      return
    }
    throw new Error(`unknown life action "${action}"`)
  }

  snapshot(): LifeSnapshot {
    const population = this.population()
    return {
      kind: this.kind,
      seed: this.seed,
      gen: this.gen,
      width: W,
      height: H,
      cells: [...this.cells],
      rule: this.rule,
      rules: LIFE_RULES.map((rule) => ({ ...rule })),
      stats: { population, density: Number((population / (W * H)).toFixed(3)) },
      history: this.history.map((item) => ({ ...item })),
      events: [...this.events],
      externalPolicy: false,
    }
  }
}
