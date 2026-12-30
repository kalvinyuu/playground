import { makeRng } from "./random"

export type CyclicMode = "cyclic" | "excitable"

export interface CyclicSnapshot {
  kind: "cyclic"
  seed: string
  tick: number
  width: number
  height: number
  states: number
  mode: CyclicMode
  cells: number[]
  stats: {
    entropy: number
    changeRate: number
    excited: number
  }
  history: { tick: number; entropy: number; changeRate: number }[]
  events: string[]
  externalPolicy: boolean
}

const W = 48
const H = 30
const STATES = 12

export class CyclicSim {
  readonly kind = "cyclic" as const
  readonly seed: string
  tick = 0
  width = W
  height = H
  states = STATES
  mode: CyclicMode = "cyclic"
  cells: number[] = Array.from({ length: W * H }, () => 0)
  history: { tick: number; entropy: number; changeRate: number }[] = []
  events: string[] = []
  private rng: () => number

  constructor(seed: string) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.resetCells("cyclic")
    this.recordHistory(0)
  }

  setPolicy(_spec?: unknown): void {
    throw new Error("external policies are not supported for cellular automata")
  }

  private log(line: string): void {
    this.events.push(`t${this.tick} ${line}`)
    if (this.events.length > 12) this.events.shift()
  }

  private resetCells(mode: CyclicMode): void {
    this.mode = mode
    this.cells = Array.from({ length: W * H }, () => 0)
    if (mode === "cyclic") {
      for (let i = 0; i < this.cells.length; i++) this.cells[i] = Math.floor(this.rng() * STATES)
    } else {
      for (let i = 0; i < this.cells.length; i++) this.cells[i] = this.rng() < 0.006 ? 1 : 0
      // A guaranteed spark near the middle starts a visible wave.
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          this.cells[(Math.floor(H / 2) + dy) * W + Math.floor(W / 2) + dx] = 1
        }
      }
    }
  }

  private entropy(): number {
    const counts = Array.from({ length: STATES }, () => 0)
    for (const cell of this.cells) counts[Math.min(STATES - 1, Math.max(0, cell))]++
    const total = this.cells.length
    let entropy = 0
    for (const count of counts) {
      if (!count) continue
      const p = count / total
      entropy -= p * Math.log2(p)
    }
    return Number((entropy / Math.log2(STATES)).toFixed(3))
  }

  private recordHistory(changeRate: number): void {
    this.history.push({
      tick: this.tick,
      entropy: this.entropy(),
      changeRate: Number(changeRate.toFixed(3)),
    })
    if (this.history.length > 80) this.history.shift()
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tickOnce()
  }

  private tickOnce(): void {
    this.tick++
    // Slow pacemaker keeps excitable waves circulating instead of dying out.
    if (this.mode === "excitable" && this.tick % 14 === 0) {
      const cx = Math.floor(W / 2)
      const cy = Math.floor(H / 2)
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          this.cells[(cy + dy) * W + (cx + dx)] = 1
        }
      }
    }
    const next = Array.from({ length: W * H }, () => 0)
    let changed = 0
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x
        const value = this.cells[idx]!
        let nextValue = value
        if (this.mode === "cyclic") {
          const wanted = (value + 1) % STATES
          let triggered = false
          for (let dy = -1; dy <= 1 && !triggered; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue
              const nx = (x + dx + W) % W
              const ny = (y + dy + H) % H
              if (this.cells[ny * W + nx] === wanted) {
                triggered = true
                break
              }
            }
          }
          if (triggered) nextValue = wanted
        } else {
          if (value === 0) {
            let excited = false
            for (let dy = -1; dy <= 1 && !excited; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                if (dx === 0 && dy === 0) continue
                const nx = (x + dx + W) % W
                const ny = (y + dy + H) % H
                if (this.cells[ny * W + nx] === 1) {
                  excited = true
                  break
                }
              }
            }
            nextValue = excited ? 1 : 0
          } else if (value === 1) nextValue = 2
          else nextValue = 0
        }
        next[idx] = nextValue
        if (nextValue !== value) changed++
      }
    }
    this.cells = next
    this.recordHistory(changed / (W * H))
  }

  act(command: unknown): void {
    const cmd = (command ?? {}) as Record<string, unknown>
    const action = String(cmd.action ?? "")
    if (action === "inject") {
      const x = Math.floor(Number(cmd.x))
      const y = Math.floor(Number(cmd.y))
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x >= W || y >= H) return
      this.cells[y * W + x] = 1
      return
    }
    if (action === "setMode") {
      const mode = String(cmd.mode ?? "")
      if (mode !== "cyclic" && mode !== "excitable") throw new Error("unknown cyclic mode")
      this.mode = mode
      this.tick = 0
      this.history = []
      this.resetCells(mode)
      this.log(`mode ${mode}`)
      this.recordHistory(0)
      return
    }
    if (action === "randomize") {
      this.resetCells(this.mode)
      this.log("randomised field")
      this.recordHistory(0)
      return
    }
    if (action === "clear") {
      this.cells.fill(0)
      this.log("cleared field")
      return
    }
    throw new Error(`unknown cyclic action "${action}"`)
  }

  snapshot(): CyclicSnapshot {
    let excited = 0
    for (const cell of this.cells) if (cell === 1) excited++
    const last = this.history.at(-1)
    return {
      kind: this.kind,
      seed: this.seed,
      tick: this.tick,
      width: W,
      height: H,
      states: STATES,
      mode: this.mode,
      cells: [...this.cells],
      stats: {
        entropy: this.entropy(),
        changeRate: last?.changeRate ?? 0,
        excited: Number((excited / this.cells.length).toFixed(3)),
      },
      history: this.history.map((item) => ({ ...item })),
      events: [...this.events],
      externalPolicy: false,
    }
  }
}
