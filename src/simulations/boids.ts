import { makeRng } from "./random"
import { PolicyEvaluator } from "./policy"

export interface Boid {
  id: number
  x: number
  y: number
  vx: number
  vy: number
}

export interface BoidsSnapshot {
  kind: "boids"
  seed: string
  tick: number
  width: number
  height: number
  boids: Boid[]
  stats: {
    count: number
    order: number
    meanSpeed: number
    meanNeighbors: number
  }
  history: { tick: number; order: number }[]
  events: string[]
  externalPolicy: boolean
}

const POLICY_FEATURES = 9
const POLICY_OUTPUTS = ["ax", "ay"] as const
const W = 600
const H = 400
const COUNT = 140
const PERCEPTION = 58
const SEPARATION = 22
const MAX_SPEED = 4
const MIN_SPEED = 1.4
const MAX_FORCE = 0.16

export class BoidsSim {
  readonly kind = "boids" as const
  readonly seed: string
  tick = 0
  width = W
  height = H
  boids: Boid[] = []
  history: { tick: number; order: number }[] = []
  private lastMeanNeighbors = 0
  private rng: () => number
  private policy: PolicyEvaluator | null = null

  setPolicy(spec: unknown): void {
    this.policy = spec === null ? null : new PolicyEvaluator(spec, POLICY_FEATURES, POLICY_OUTPUTS, POLICY_OUTPUTS)
  }

  constructor(seed: string) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.boids = Array.from({ length: COUNT }, (_, id) => {
      const angle = this.rng() * Math.PI * 2
      const speed = 1.6 + this.rng() * 1.6
      return {
        id,
        x: this.rng() * W,
        y: this.rng() * H,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
      }
    })
    this.history.push({ tick: 0, order: Number(this.orderParameter().toFixed(3)) })
  }

  private orderParameter(): number {
    if (!this.boids.length) return 0
    let sx = 0
    let sy = 0
    let totalSpeed = 0
    for (const b of this.boids) {
      const speed = Math.hypot(b.vx, b.vy) || 1
      sx += b.vx / speed
      sy += b.vy / speed
      totalSpeed += speed
    }
    return Math.min(1, Math.hypot(sx, sy) / this.boids.length)
  }

  private wrap(value: number, max: number): number {
    return ((value % max) + max) % max
  }

  private limit(x: number, y: number, max: number): [number, number] {
    const mag = Math.hypot(x, y)
    if (mag <= max || mag === 0) return [x, y]
    return [(x / mag) * max, (y / mag) * max]
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tickOnce()
  }

  private tickOnce(): void {
    this.tick++
    const next: Boid[] = []
    let totalNeighbors = 0
    for (const b of this.boids) {
      let sepX = 0
      let sepY = 0
      let alignX = 0
      let alignY = 0
      let cohesionX = 0
      let cohesionY = 0
      let count = 0
      for (const other of this.boids) {
        if (other.id === b.id) continue
        let dx = other.x - b.x
        let dy = other.y - b.y
        if (dx > W / 2) dx -= W
        if (dx < -W / 2) dx += W
        if (dy > H / 2) dy -= H
        if (dy < -H / 2) dy += H
        const dist = Math.hypot(dx, dy)
        if (dist > PERCEPTION || dist === 0) continue
        count++
        alignX += other.vx
        alignY += other.vy
        cohesionX += dx
        cohesionY += dy
        if (dist < SEPARATION) {
          sepX -= dx / (dist * dist)
          sepY -= dy / (dist * dist)
        }
      }
      totalNeighbors += count
      let accX = 0
      let accY = 0
      if (this.policy) {
        const scores = this.policy.scores([1, alignX, alignY, cohesionX, cohesionY, sepX, sepY, b.vx, b.vy])
        accX = scores.ax ?? 0
        accY = scores.ay ?? 0
        ;[accX, accY] = this.limit(accX, accY, 0.5)
      } else {
        if (count > 0) {
          const alignMag = Math.hypot(alignX, alignY) || 1
          const desiredAlignX = (alignX / alignMag) * MAX_SPEED
          const desiredAlignY = (alignY / alignMag) * MAX_SPEED
          const cohMag = Math.hypot(cohesionX, cohesionY) || 1
          const desiredCohX = (cohesionX / cohMag) * MAX_SPEED
          const desiredCohY = (cohesionY / cohMag) * MAX_SPEED
          accX += (desiredAlignX - b.vx) * 0.05 + (desiredCohX - b.vx) * 0.035
          accY += (desiredAlignY - b.vy) * 0.05 + (desiredCohY - b.vy) * 0.035
        }
        const sepMag = Math.hypot(sepX, sepY)
        if (sepMag > 0) {
          accX += (sepX / sepMag) * 0.09
          accY += (sepY / sepMag) * 0.09
        }
        ;[accX, accY] = this.limit(accX, accY, MAX_FORCE)
      }
      let vx = b.vx + accX
      let vy = b.vy + accY
      const speed = Math.hypot(vx, vy)
      if (speed > MAX_SPEED) {
        vx = (vx / speed) * MAX_SPEED
        vy = (vy / speed) * MAX_SPEED
      } else if (speed < MIN_SPEED && speed > 0) {
        vx = (vx / speed) * MIN_SPEED
        vy = (vy / speed) * MIN_SPEED
      }
      next.push({
        id: b.id,
        x: this.wrap(b.x + vx, W),
        y: this.wrap(b.y + vy, H),
        vx,
        vy,
      })
    }
    this.boids = next
    this.lastMeanNeighbors = totalNeighbors / Math.max(1, this.boids.length)
    const order = this.orderParameter()
    if (this.tick % 2 === 0) {
      this.history.push({ tick: this.tick, order: Number(order.toFixed(3)) })
      if (this.history.length > 80) this.history.shift()
    }
    void totalNeighbors
  }

  snapshot(): BoidsSnapshot {
    const count = this.boids.length
    const meanSpeed = count
      ? this.boids.reduce((sum, b) => sum + Math.hypot(b.vx, b.vy), 0) / count
      : 0
    const order = this.orderParameter()
    return {
      kind: this.kind,
      seed: this.seed,
      tick: this.tick,
      width: W,
      height: H,
      boids: this.boids.map((b) => ({ ...b })),
      stats: {
        count,
        order: Number(order.toFixed(3)),
        meanSpeed: Number(meanSpeed.toFixed(2)),
        meanNeighbors: Number(this.lastMeanNeighbors.toFixed(1)),
      },
      history: this.history.map((h) => ({ ...h })),
      events: [
        `separation radius ${SEPARATION}`,
        `alignment + cohesion radius ${PERCEPTION}`,
        `max speed ${MAX_SPEED}`,
      ],
      externalPolicy: this.policy !== null,
    }
  }
}
