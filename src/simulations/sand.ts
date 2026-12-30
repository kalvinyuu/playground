import { makeRng } from "./random"

export const SAND_MATERIALS = ["empty", "sand", "water", "fire", "stone", "oil"] as const
export type SandMaterial = (typeof SAND_MATERIALS)[number]

const IDS: Record<SandMaterial, number> = {
  empty: 0,
  sand: 1,
  water: 2,
  fire: 3,
  stone: 4,
  oil: 5,
}

export interface SandSnapshot {
  kind: "sand"
  seed: string
  tick: number
  width: number
  height: number
  cells: number[]
  materials: readonly SandMaterial[]
  autoRain: boolean
  stats: {
    sand: number
    water: number
    fire: number
    stone: number
    oil: number
    particles: number
  }
  history: { tick: number; particles: number }[]
  events: string[]
  externalPolicy: boolean
}

const W = 72
const H = 44

export class SandSim {
  readonly kind = "sand" as const
  readonly seed: string
  tick = 0
  width = W
  height = H
  cells: number[] = Array.from({ length: W * H }, () => 0)
  autoRain = true
  history: { tick: number; particles: number }[] = []
  events: string[] = []
  private rng: () => number

  constructor(seed: string) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.seedScene()
  }

  setPolicy(_spec?: unknown): void {
    throw new Error("external policies are not supported for cellular automata")
  }

  private log(line: string): void {
    this.events.push(`t${this.tick} ${line}`)
    if (this.events.length > 12) this.events.shift()
  }

  private at(x: number, y: number): number {
    if (x < 0 || y < 0 || x >= W || y >= H) return IDS.stone
    return this.cells[y * W + x]!
  }

  private set(x: number, y: number, material: SandMaterial): void {
    if (x < 0 || y < 0 || x >= W || y >= H) return
    this.cells[y * W + x] = IDS[material]
  }

  private blob(x: number, y: number, material: SandMaterial, radius: number): void {
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        if (dx * dx + dy * dy <= radius * radius + 1 && this.rng() < 0.75) {
          this.set(x + dx, y + dy, material)
        }
      }
    }
  }

  private seedScene(): void {
    // Stone ledges create varied falling paths.
    for (let i = 0; i < 4; i++) {
      const y = 10 + i * 9
      const start = Math.floor(this.rng() * (W - 18))
      const length = 12 + Math.floor(this.rng() * 22)
      const gap = 3 + Math.floor(this.rng() * 4)
      const gapStart = start + 4 + Math.floor(this.rng() * Math.max(1, length - 8))
      for (let x = start; x < Math.min(W - 1, start + length); x++) {
        if (x >= gapStart && x < gapStart + gap) continue
        this.set(x, y, "stone")
      }
    }
    for (let i = 0; i < 18; i++) {
      const x = Math.floor(this.rng() * W)
      const y = Math.floor(this.rng() * 20)
      const material: SandMaterial =
        this.rng() < 0.55 ? "sand" : this.rng() < 0.75 ? "water" : "oil"
      this.blob(x, y, material, 1 + Math.floor(this.rng() * 2))
    }
    for (let i = 0; i < 3; i++) {
      this.blob(Math.floor(this.rng() * W), 18 + Math.floor(this.rng() * 20), "sand", 2)
    }
    this.recordHistory()
  }

  private recordHistory(): void {
    this.history.push({ tick: this.tick, particles: this.particleCount() })
    if (this.history.length > 80) this.history.shift()
  }

  private particleCount(): number {
    let count = 0
    for (const cell of this.cells) if (cell !== 0) count++
    return count
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tickOnce()
  }

  private moveParticle(from: number, x: number, y: number, nx: number, ny: number): boolean {
    if (nx < 0 || ny < 0 || nx >= W || ny >= H) return false
    const target = ny * W + nx
    if (this.cells[target] !== 0) return false
    this.cells[target] = this.cells[from]!
    this.cells[from] = 0
    return true
  }

  private tickOnce(): void {
    this.tick++
    if (this.autoRain && this.tick % 2 === 0) {
      const x = Math.floor(this.rng() * W)
      if (this.cells[x] === 0) {
        const r = this.rng()
        const material: SandMaterial = r < 0.5 ? "sand" : r < 0.86 ? "water" : "oil"
        this.cells[x] = IDS[material]
      }
    }

    // Movement pass, bottom-up so particles fall one cell per tick.
    for (let y = H - 2; y >= 0; y--) {
      const leftToRight = this.rng() < 0.5
      for (let k = 0; k < W; k++) {
        const x = leftToRight ? k : W - 1 - k
        const idx = y * W + x
        const cell = this.cells[idx]!
        if (cell !== IDS.sand && cell !== IDS.water && cell !== IDS.oil) continue
        if (this.moveParticle(idx, x, y, x, y + 1)) continue
        if (cell === IDS.water || cell === IDS.oil) {
          const dir = this.rng() < 0.5 ? -1 : 1
          if (this.moveParticle(idx, x, y, x + dir, y + 1)) continue
          if (this.moveParticle(idx, x, y, x - dir, y + 1)) continue
          const spread = this.rng() < 0.7 ? dir : -dir
          this.moveParticle(idx, x, y, x + spread, y)
          continue
        }
        const dir = this.rng() < 0.5 ? -1 : 1
        if (this.moveParticle(idx, x, y, x + dir, y + 1)) continue
        this.moveParticle(idx, x, y, x - dir, y + 1)
      }
    }

    // Fire burns oil and is quenched by water.
    const fireCells: number[] = []
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] === IDS.fire) fireCells.push(i)
    for (const idx of fireCells) {
      const y = Math.floor(idx / W)
      const x = idx % W
      const around = [this.at(x, y - 1), this.at(x + 1, y), this.at(x, y + 1), this.at(x - 1, y)]
      if (around.includes(IDS.water)) {
        this.cells[idx] = 0
        continue
      }
      let lit = false
      const neighbours: [number, number][] = [
        [x, y - 1],
        [x + 1, y],
        [x, y + 1],
        [x - 1, y],
      ]
      for (const [nx, ny] of neighbours) {
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue
        const nidx = ny * W + nx
        if (this.cells[nidx] === IDS.oil && !lit) {
          this.cells[nidx] = IDS.fire
          lit = true
        }
      }
      if (!lit && this.rng() < 0.18) this.cells[idx] = 0
    }

    this.recordHistory()
  }

  act(command: unknown): void {
    const cmd = (command ?? {}) as Record<string, unknown>
    const action = String(cmd.action ?? "")
    if (action === "paint") {
      const x = Math.floor(Number(cmd.x))
      const y = Math.floor(Number(cmd.y))
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x >= W || y >= H) return
      const material = String(cmd.material ?? "sand") as SandMaterial
      if (!SAND_MATERIALS.includes(material)) throw new Error(`unknown material "${material}"`)
      const brush = Math.max(0, Math.min(5, Math.round(Number(cmd.brush) || 2)))
      for (let dy = -brush; dy <= brush; dy++) {
        for (let dx = -brush; dx <= brush; dx++) {
          if (dx * dx + dy * dy <= brush * brush + brush) this.set(x + dx, y + dy, material)
        }
      }
      return
    }
    if (action === "clear") {
      this.cells.fill(0)
      this.log("scene cleared")
      return
    }
    if (action === "reset") {
      this.cells.fill(0)
      this.tick = 0
      this.history = []
      this.seedScene()
      this.log("scene reset")
      return
    }
    if (action === "setRain") {
      this.autoRain = Boolean(cmd.enabled)
      return
    }
    throw new Error(`unknown sand action "${action}"`)
  }

  snapshot(): SandSnapshot {
    const counts = { sand: 0, water: 0, fire: 0, stone: 0, oil: 0 }
    for (const cell of this.cells) {
      if (cell === IDS.sand) counts.sand++
      else if (cell === IDS.water) counts.water++
      else if (cell === IDS.fire) counts.fire++
      else if (cell === IDS.stone) counts.stone++
      else if (cell === IDS.oil) counts.oil++
    }
    return {
      kind: this.kind,
      seed: this.seed,
      tick: this.tick,
      width: W,
      height: H,
      cells: [...this.cells],
      materials: SAND_MATERIALS,
      autoRain: this.autoRain,
      stats: {
        ...counts,
        particles: counts.sand + counts.water + counts.fire + counts.stone + counts.oil,
      },
      history: this.history.map((item) => ({ ...item })),
      events: [...this.events],
      externalPolicy: false,
    }
  }
}
