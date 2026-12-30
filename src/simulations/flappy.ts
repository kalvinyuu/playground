import { makeRng } from "./random"
import { PolicyEvaluator } from "./policy"

export interface FlappyBird {
  id: number
  y: number
  vy: number
  score: number
  alive: boolean
  genome: number[]
}

export interface FlappyPipe {
  x: number
  gapY: number
  scored: boolean
}

export interface FlappySnapshot {
  kind: "flappy"
  seed: string
  gen: number
  tick: number
  width: number
  height: number
  birdX: number
  birdRadius: number
  groundY: number
  gap: number
  pipeWidth: number
  birds: FlappyBird[]
  pipes: FlappyPipe[]
  stats: {
    generation: number
    alive: number
    population: number
    bestScore: number
    bestEver: number
    meanScore: number
  }
  history: { gen: number; best: number; mean: number }[]
  events: string[]
  externalPolicy: boolean
}

const POLICY_FEATURES = 3
const POLICY_OUTPUTS = ["flap"] as const
const W = 600
const H = 400
const GROUND_Y = 360
const BIRD_X = 130
const BIRD_R = 9
const GRAVITY = 0.46
const FLAP_V = -6.6
const PIPE_W = 56
const GAP = 112
const PIPE_SPEED = 2.4
const SPACING = 210
const POP = 14
const MAX_TICKS = 900
const FIRST_PIPE_X = 480

function approxGauss(rng: () => number): number {
  return (rng() + rng() + rng() + rng() - 2) * 1.2
}

export class FlappySim {
  readonly kind = "flappy" as const
  readonly seed: string
  gen = 0
  tick = 0
  birds: FlappyBird[] = []
  pipes: FlappyPipe[] = []
  history: { gen: number; best: number; mean: number }[] = []
  events: string[] = []
  bestEver = 0
  private rng: () => number
  private genRng: () => number
  private nextGapIndex = 0
  private policy: PolicyEvaluator | null = null

  setPolicy(spec: unknown): void {
    this.policy = spec === null ? null : new PolicyEvaluator(spec, POLICY_FEATURES, POLICY_OUTPUTS, POLICY_OUTPUTS)
  }

  constructor(seed: string) {
    this.seed = seed
    this.rng = makeRng(seed)
    this.genRng = makeRng(`${seed}:0`)
    this.birds = Array.from({ length: POP }, (_, id) => ({
      id,
      y: H / 2 + (id - (POP - 1) / 2) * 1.5,
      vy: 0,
      score: 0,
      alive: true,
      genome: [approxGauss(this.rng), -1.5 + approxGauss(this.rng), -0.8 + approxGauss(this.rng)],
    }))
    this.resetPipes()
  }

  private log(line: string): void {
    this.events.push(`g${this.gen} ${line}`)
    if (this.events.length > 16) this.events.shift()
  }

  private nextGapY(): number {
    return 92 + Math.floor(this.genRng() * 176)
  }

  private resetPipes(): void {
    this.genRng = makeRng(`${this.seed}:${this.gen}`)
    this.nextGapIndex = 0
    this.pipes = [
      { x: FIRST_PIPE_X, gapY: this.nextGapY(), scored: false },
      { x: FIRST_PIPE_X + SPACING, gapY: this.nextGapY(), scored: false },
    ]
  }

  private flapDecision(bird: FlappyBird, gapCenter: number): boolean {
    const rel = (gapCenter - bird.y) / 100
    const vy = bird.vy / 6
    if (this.policy) {
      return (this.policy.scores([1, rel, vy]).flap ?? 0) > 0
    }
    const g = bird.genome
    return (g[0] ?? 0) + (g[1] ?? 0) * rel + (g[2] ?? 0) * vy > 0
  }

  private evolve(): void {
    const scored = this.birds.map((bird) => ({
      bird,
      fitness: bird.score * 100 + this.tick,
    }))
    const sorted = [...scored].sort((a, b) => b.fitness - a.fitness)
    const bestScore = Math.max(...this.birds.map((b) => b.score))
    const meanScore = this.birds.reduce((s, b) => s + b.score, 0) / this.birds.length
    this.bestEver = Math.max(this.bestEver, bestScore)
    this.history.push({
      gen: this.gen,
      best: bestScore,
      mean: Number(meanScore.toFixed(2)),
    })
    if (this.history.length > 80) this.history.shift()
    this.log(`gen ended · best score ${bestScore} · best fitness ${sorted[0]!.fitness} · mean ${meanScore.toFixed(1)}`)

    const elites = sorted.slice(0, Math.max(2, Math.floor(POP / 3)))
    const nextGenomes: number[][] = []
    for (const elite of elites.slice(0, 4)) nextGenomes.push([...elite.bird.genome])
    while (nextGenomes.length < POP) {
      const parent = elites[Math.floor(this.rng() * elites.length)]!.bird.genome
      const mutationScale = nextGenomes.length < POP * 0.75 ? 0.35 : 0.9
      nextGenomes.push(parent.map((value) => Number((value + approxGauss(this.rng) * mutationScale).toFixed(3))))
    }
    this.gen++
    this.tick = 0
    this.birds = nextGenomes.map((genome, id) => ({
      id,
      y: H / 2 + (id - (POP - 1) / 2) * 1.5,
      vy: 0,
      score: 0,
      alive: true,
      genome,
    }))
    this.resetPipes()
  }

  step(steps = 1): void {
    for (let s = 0; s < steps; s++) this.tickOnce()
  }

  private tickOnce(): void {
    if (this.birds.every((b) => !b.alive)) {
      this.evolve()
      return
    }
    this.tick++
    if (this.tick > MAX_TICKS) {
      for (const bird of this.birds) bird.alive = false
      this.evolve()
      return
    }

    for (const pipe of this.pipes) pipe.x -= PIPE_SPEED
    const last = this.pipes[this.pipes.length - 1]!
    if (last.x < W + 80 - SPACING) {
      this.pipes.push({ x: W + 80, gapY: this.nextGapY(), scored: false })
    }
    if (this.pipes[0] && this.pipes[0]!.x + PIPE_W < 0) this.pipes.shift()

    const nextPipe = this.pipes.find((p) => p.x + PIPE_W >= BIRD_X)
    const gapCenter = nextPipe?.gapY ?? H / 2

    for (const bird of this.birds) {
      if (!bird.alive) continue
      if (this.flapDecision(bird, gapCenter)) bird.vy = FLAP_V
      else bird.vy += GRAVITY
      bird.vy = Math.min(9, bird.vy)
      bird.y += bird.vy
      if (bird.y - BIRD_R < 0 || bird.y + BIRD_R > GROUND_Y) {
        bird.alive = false
        continue
      }
      for (const pipe of this.pipes) {
        if (BIRD_X + BIRD_R > pipe.x && BIRD_X - BIRD_R < pipe.x + PIPE_W) {
          if (bird.y - BIRD_R < pipe.gapY - GAP / 2 || bird.y + BIRD_R > pipe.gapY + GAP / 2) {
            bird.alive = false
            break
          }
        }
      }
    }

    for (const pipe of this.pipes) {
      if (!pipe.scored && pipe.x + PIPE_W < BIRD_X) {
        pipe.scored = true
        for (const bird of this.birds) if (bird.alive) bird.score++
      }
    }
    if (this.birds.every((b) => !b.alive)) this.evolve()
  }

  snapshot(): FlappySnapshot {
    const alive = this.birds.filter((b) => b.alive).length
    const bestScore = Math.max(...this.birds.map((b) => b.score))
    const meanScore = this.birds.reduce((s, b) => s + b.score, 0) / this.birds.length
    return {
      kind: this.kind,
      seed: this.seed,
      gen: this.gen,
      tick: this.tick,
      width: W,
      height: H,
      birdX: BIRD_X,
      birdRadius: BIRD_R,
      groundY: GROUND_Y,
      gap: GAP,
      pipeWidth: PIPE_W,
      birds: this.birds.map((b) => ({ ...b, genome: [...b.genome] })),
      pipes: this.pipes.map((p) => ({ ...p })),
      stats: {
        generation: this.gen,
        alive,
        population: this.birds.length,
        bestScore,
        bestEver: this.bestEver,
        meanScore: Number(meanScore.toFixed(2)),
      },
      history: this.history.map((h) => ({ ...h })),
      events: [...this.events],
      externalPolicy: this.policy !== null,
    }
  }
}
