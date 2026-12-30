import { describe, expect, test } from "bun:test"
import { scoreMappo, scorePolicy, type PolicyJson } from "./PlaygroundView"

function tinyPolicy(): PolicyJson {
  const head = { w: [[0], [0]], b: [0, 0] }
  return {
    branch: "math",
    obs_dim: 1,
    n_branches: 1,
    hidden: 1,
    head_sizes: [2, 2, 2, 2, 2, 2],
    fc1: { w: [[0, 0]], b: [0] },
    fc2: { w: [[0]], b: [0] },
    heads: [head, head, head, head, head, head],
  }
}

const sample = {
  gen: 1,
  agent: "Homer",
  obs: [1],
  action: { state: 0, social: 0, target: 0, tool: 0, diary: 0, topic: 0 },
  mask: Array.from({ length: 6 }, () => [1, 1]),
  reward: 1,
  passed: true,
}

describe("scorePolicy", () => {
  test("matches recorded actions with zero weights and responds to layer gain", () => {
    const base = scorePolicy(tinyPolicy(), {}, [sample], ["math"])
    expect(base.overallMatch).toBe(1)
    expect(base.perHead.every((head) => head.match === 1)).toBe(true)
    // bias head-0 toward action 1 so argmax flips away from recorded 0
    const flipped = tinyPolicy()
    flipped.heads[0]!.b = [0, 1]
    const changed = scorePolicy(flipped, {}, [sample], ["math"])
    expect(changed.perHead[0]!.match).toBe(0)
    expect(changed.overallMatch).toBeLessThan(base.overallMatch)
    // gain scaling still applies without crashing
    const gained = scorePolicy(flipped, { "head-0": 0.5 }, [sample], ["math"])
    expect(gained.samples).toBe(1)
  })
})

describe("scoreMappo", () => {
  test("scores heads with masks and responds to weight edits", () => {
    const actor = {
      env: "router",
      contract_version: 1,
      obs_dim: 1,
      agents: ["router"],
      heads: { model: 2 },
      hidden: 1,
      state: {
        "actor_fc1.weight": [[0]],
        "actor_fc1.bias": [0],
        "actor_fc2.weight": [[0]],
        "actor_fc2.bias": [0],
        "heads.model.weight": [
          [0],
          [0],
        ],
        "heads.model.bias": [0, 0],
      },
    }
    const rollout = {
      agent: "router",
      episode: 1,
      step: 0,
      obs: [1],
      mask: { model: [1, 1] },
      action: { model: 0 },
      reward: 0,
      executed: true,
    }
    const base = scoreMappo(actor, [rollout], {})
    expect(base.overallMatch).toBe(1)
    const edited = {
      ...actor,
      state: { ...actor.state, "heads.model.bias": [0, 1] },
    }
    const changed = scoreMappo(edited, [rollout], {})
    expect(changed.perHead[0]!.match).toBe(0)
  })
})
