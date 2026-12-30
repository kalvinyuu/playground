import { describe, expect, test } from "bun:test"
import { createSimulation, isSimKind, SIM_KINDS } from "./index"

describe("mainstream simulations", () => {
  test("kind validation covers every simulation", () => {
    expect([...SIM_KINDS]).toEqual(["sugarscape", "ipd", "flappy", "boids", "life", "sand", "cyclic"])
    for (const kind of SIM_KINDS) expect(isSimKind(kind)).toBe(true)
    expect(isSimKind("nope")).toBe(false)
  })

  test("Game of Life variants, painting and actions are deterministic", () => {
    const a = createSimulation("life", "life-seed")
    const b = createSimulation("life", "life-seed")
    a.act({ action: "setRule", rule: "highlife" })
    b.act({ action: "setRule", rule: "highlife" })
    a.act({ action: "toggle", x: 3, y: 4 })
    b.act({ action: "toggle", x: 3, y: 4 })
    a.step(12)
    b.step(12)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.rule).toBe("highlife")
    expect(sa.rules.length).toBe(4)
    expect(sa.gen).toBe(12)
    expect(sa.stats.population).toBeGreaterThanOrEqual(0)
    expect(sa.history.length).toBeGreaterThan(10)
    a.act({ action: "clear" })
    expect(a.snapshot().stats.population).toBe(0)
    a.act({ action: "randomize" })
    expect(a.snapshot().stats.population).toBeGreaterThan(0)
    expect(() => a.act({ action: "bogus" })).toThrow()
  })

  test("Falling sand paints materials and settles with fire/oil interactions", () => {
    const a = createSimulation("sand", "sand-seed")
    const b = createSimulation("sand", "sand-seed")
    a.act({ action: "paint", x: 10, y: 5, material: "sand", brush: 2 })
    b.act({ action: "paint", x: 10, y: 5, material: "sand", brush: 2 })
    a.act({ action: "paint", x: 30, y: 5, material: "oil", brush: 1 })
    b.act({ action: "paint", x: 30, y: 5, material: "oil", brush: 1 })
    a.act({ action: "paint", x: 33, y: 4, material: "fire", brush: 0 })
    b.act({ action: "paint", x: 33, y: 4, material: "fire", brush: 0 })
    a.step(25)
    b.step(25)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.kind).toBe("sand")
    expect(sa.tick).toBe(25)
    expect(sa.cells.length).toBe(sa.width * sa.height)
    expect(sa.stats.sand).toBeGreaterThan(0)
    expect(sa.stats.particles).toBeGreaterThan(0)
    expect(sa.materials).toContain("oil")
    expect(() => a.act({ action: "paint", x: 1, y: 1, material: "lava" })).toThrow()
    a.act({ action: "clear" })
    expect(a.snapshot().stats.particles).toBe(0)
  })

  test("Cyclic and excitable media support modes, injection and stats", () => {
    const a = createSimulation("cyclic", "cyclic-seed")
    const b = createSimulation("cyclic", "cyclic-seed")
    a.step(10)
    b.step(10)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.kind).toBe("cyclic")
    expect(sa.mode).toBe("cyclic")
    expect(sa.stats.entropy).toBeGreaterThanOrEqual(0)
    expect(sa.stats.entropy).toBeLessThanOrEqual(1)
    expect(sa.stats.changeRate).toBeGreaterThanOrEqual(0)
    expect(sa.cells.length).toBe(sa.width * sa.height)
    a.act({ action: "inject", x: 2, y: 2 })
    expect(a.snapshot().cells[2 * sa.width + 2]).toBe(1)
    a.act({ action: "setMode", mode: "excitable" })
    const excitable = a.snapshot()
    expect(excitable.mode).toBe("excitable")
    expect(excitable.stats.excited).toBeGreaterThan(0)
    a.act({ action: "clear" })
    expect(a.snapshot().cells.every((cell) => cell === 0)).toBe(true)
    a.act({ action: "randomize" })
    expect(a.snapshot().cells.some((cell) => cell !== 0)).toBe(true)
  })

  test("Sugarscape is deterministic, bounded and sustains a population", () => {
    const a = createSimulation("sugarscape", "sugar-seed")
    const b = createSimulation("sugarscape", "sugar-seed")
    a.step(30)
    b.step(30)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.kind).toBe("sugarscape")
    expect(sa.stats.population).toBeGreaterThan(0)
    expect(sa.stats.gini).toBeGreaterThanOrEqual(0)
    expect(sa.stats.gini).toBeLessThanOrEqual(1)
    for (const row of sa.sugar) for (const value of row) expect(value).toBeGreaterThanOrEqual(0)
    for (const row of sa.spice) for (const value of row) expect(value).toBeLessThanOrEqual(4)
    for (const agent of sa.agents) {
      expect(agent.x).toBeGreaterThanOrEqual(0)
      expect(agent.x).toBeLessThan(sa.width)
      expect(agent.y).toBeGreaterThanOrEqual(0)
      expect(agent.y).toBeLessThan(sa.height)
      expect(agent.sugar).toBeGreaterThan(0)
      expect(agent.spice).toBeGreaterThan(0)
    }
    expect(sa.history.length).toBeGreaterThan(10)
  })

  test("Prisoner's Dilemma ring is deterministic and scores accumulate", () => {
    const a = createSimulation("ipd", "ipd-seed")
    const b = createSimulation("ipd", "ipd-seed")
    a.step(8)
    b.step(8)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.kind).toBe("ipd")
    expect(sa.agents.length).toBe(12)
    expect(sa.round).toBe(8)
    expect(sa.stats.totalMatches).toBe(8 * 12)
    expect(sa.stats.cooperationRate).toBeGreaterThanOrEqual(0)
    expect(sa.stats.cooperationRate).toBeLessThanOrEqual(1)
    for (const agent of sa.agents) {
      expect(agent.score).toBeGreaterThan(0)
      expect(agent.reputation).toBeGreaterThanOrEqual(0)
      expect(agent.reputation).toBeLessThanOrEqual(1)
    }
    expect(sa.edges.length).toBe(12)
    expect(sa.history.length).toBe(8)
  })

  test("Flappy bird evolves generations and stays bounded", () => {
    const a = createSimulation("flappy", "flap-seed")
    const b = createSimulation("flappy", "flap-seed")
    a.step(600)
    b.step(600)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.kind).toBe("flappy")
    a.step(6000)
    const later = a.snapshot()
    expect(later.gen).toBeGreaterThan(0)
    expect(later.birds.length).toBe(14)
    expect(later.history.length).toBeGreaterThan(0)
    expect(later.stats.bestEver).toBeGreaterThanOrEqual(0)
    for (const bird of later.birds) {
      expect(bird.genome.length).toBe(3)
      expect(Number.isFinite(bird.y)).toBe(true)
      expect(bird.score).toBeGreaterThanOrEqual(0)
    }
  })

  test("external policies can drive every simulation", () => {
    const zeros = (n: number) => Array(n).fill(0)

    const sugar = createSimulation("sugarscape", "policy-sugar")
    sugar.setPolicy({
      type: "linear",
      weights: { stay: [1, ...zeros(12)] },
    })
    sugar.step(3)
    expect(sugar.snapshot().externalPolicy).toBe(true)
    expect(sugar.snapshot().agents.length).toBeGreaterThan(0)

    const ipd = createSimulation("ipd", "policy-ipd")
    ipd.setPolicy({
      type: "linear",
      weights: { C: [1, ...zeros(6)], D: zeros(7) },
    })
    ipd.step(3)
    expect(ipd.snapshot().externalPolicy).toBe(true)
    expect(ipd.snapshot().stats.cooperationRate).toBe(1)

    const flappy = createSimulation("flappy", "policy-flap")
    flappy.setPolicy({
      type: "linear",
      weights: { flap: [-15, -100, 0.5] },
    })
    flappy.step(400)
    expect(flappy.snapshot().externalPolicy).toBe(true)
    expect(flappy.snapshot().stats.bestScore).toBeGreaterThan(0)

    const boids = createSimulation("boids", "policy-boids")
    boids.setPolicy({
      type: "linear",
      weights: { ax: zeros(9), ay: zeros(9) },
    })
    boids.step(3)
    expect(boids.snapshot().externalPolicy).toBe(true)

    expect(() => sugar.setPolicy({ type: "linear", weights: { stay: [1] } })).toThrow()
    expect(() => boids.setPolicy({ type: "linear", weights: { ax: zeros(9) } })).toThrow()
    sugar.setPolicy(null)
    expect(sugar.snapshot().externalPolicy).toBe(false)
  })

  test("MLP policy checkpoints evaluate layers", () => {
    const ipd = createSimulation("ipd", "policy-mlp")
    ipd.setPolicy({
      type: "mlp",
      outputs: ["C", "D"],
      layers: [
        { w: [[1, 0, 0, 0, 0, 0, 0]], b: [0] },
        { w: [[0], [1]], b: [1, 0] },
      ],
    })
    ipd.step(2)
    expect(ipd.snapshot().externalPolicy).toBe(true)
    expect(ipd.snapshot().stats.cooperationRate).toBe(1)
    expect(() =>
      ipd.setPolicy({
        type: "mlp",
        outputs: ["C", "D"],
        layers: [{ w: [[1, 2, 3]], b: [0] }],
      }),
    ).toThrow()
  })

  test("Boids flock deterministically within the torus", () => {
    const a = createSimulation("boids", "boid-seed")
    const b = createSimulation("boids", "boid-seed")
    a.step(40)
    b.step(40)
    const sa = a.snapshot()
    expect(sa).toEqual(b.snapshot())
    expect(sa.kind).toBe("boids")
    expect(sa.boids.length).toBe(140)
    expect(sa.stats.order).toBeGreaterThanOrEqual(0)
    expect(sa.stats.order).toBeLessThanOrEqual(1)
    expect(sa.stats.meanNeighbors).toBeGreaterThan(0)
    for (const boid of sa.boids) {
      expect(boid.x).toBeGreaterThanOrEqual(0)
      expect(boid.x).toBeLessThan(sa.width)
      expect(boid.y).toBeGreaterThanOrEqual(0)
      expect(boid.y).toBeLessThan(sa.height)
    }
    expect(sa.history.length).toBeGreaterThan(10)
  })
})
