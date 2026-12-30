export interface LinearPolicySpec {
  type: "linear"
  weights: Record<string, number[]>
}

export interface MlpLayer {
  w: number[][]
  b: number[]
}

export interface MlpPolicySpec {
  type: "mlp"
  outputs: string[]
  layers: MlpLayer[]
}

export type PolicySpec = LinearPolicySpec | MlpPolicySpec

const finiteVector = (value: unknown, length: number, label: string): number[] => {
  if (!Array.isArray(value) || value.length !== length) {
    throw new Error(`${label} must be an array of ${length} numbers`)
  }
  const out: number[] = []
  for (const item of value) {
    const n = Number(item)
    if (!Number.isFinite(n)) throw new Error(`${label} must contain finite numbers`)
    out.push(n)
  }
  return out
}

const validateSpec = (
  raw: unknown,
  featureCount: number,
  allowed: readonly string[],
  required: readonly string[],
): PolicySpec => {
  if (!raw || typeof raw !== "object") throw new Error("policy must be a JSON object")
  const type = (raw as { type?: unknown }).type
  if (type !== "linear" && type !== "mlp") throw new Error('policy.type must be "linear" or "mlp"')
  if (type === "linear") {
    const weights = (raw as { weights?: unknown }).weights
    if (!weights || typeof weights !== "object" || Array.isArray(weights)) {
      throw new Error("linear policy needs a weights object")
    }
    const entries = Object.entries(weights as Record<string, unknown>)
    if (entries.length === 0) throw new Error("linear policy weights is empty")
    const clean: Record<string, number[]> = {}
    for (const [name, value] of entries) {
      if (!allowed.includes(name)) {
        throw new Error(`unknown output "${name}" (allowed: ${allowed.join(", ")})`)
      }
      clean[name] = finiteVector(value, featureCount, `weights.${name}`)
    }
    for (const name of required) {
      if (!clean[name]) throw new Error(`weights.${name} is required`)
    }
    return { type, weights: clean }
  }

  const outputs = (raw as { outputs?: unknown }).outputs
  if (!Array.isArray(outputs) || outputs.length === 0) {
    throw new Error("mlp policy needs a non-empty outputs array")
  }
  const cleanOutputs: string[] = []
  for (const item of outputs) {
    if (typeof item !== "string" || !allowed.includes(item)) {
      throw new Error(`unknown output "${String(item)}" (allowed: ${allowed.join(", ")})`)
    }
    cleanOutputs.push(item)
  }
  for (const name of required) {
    if (!cleanOutputs.includes(name)) throw new Error(`outputs must include "${name}"`)
  }
  const layers = (raw as { layers?: unknown }).layers
  if (!Array.isArray(layers) || layers.length === 0) {
    throw new Error("mlp policy needs a non-empty layers array")
  }
  const cleanLayers: MlpLayer[] = []
  let inputDim = featureCount
  layers.forEach((layer, index) => {
    if (!layer || typeof layer !== "object") throw new Error(`layers[${index}] must be an object`)
    const w = (layer as { w?: unknown }).w
    const b = (layer as { b?: unknown }).b
    if (!Array.isArray(w) || w.length === 0) throw new Error(`layers[${index}].w must be a non-empty matrix`)
    const rows = w.map((row, rowIndex) => finiteVector(row, inputDim, `layers[${index}].w[${rowIndex}]`))
    const bias = finiteVector(b, rows.length, `layers[${index}].b`)
    cleanLayers.push({ w: rows, b: bias })
    inputDim = rows.length
  })
  if (inputDim !== cleanOutputs.length) {
    throw new Error(`last layer has ${inputDim} outputs but outputs lists ${cleanOutputs.length}`)
  }
  return { type, outputs: cleanOutputs, layers: cleanLayers }
}

export class PolicyEvaluator {
  private readonly spec: PolicySpec

  constructor(raw: unknown, featureCount: number, allowed: readonly string[], required: readonly string[] = []) {
    this.spec = validateSpec(raw, featureCount, allowed, required)
  }

  scores(features: number[]): Record<string, number> {
    const out: Record<string, number> = {}
    if (this.spec.type === "linear") {
      for (const [name, weights] of Object.entries(this.spec.weights)) {
        let sum = 0
        for (let i = 0; i < weights.length; i++) sum += weights[i]! * (features[i] ?? 0)
        out[name] = sum
      }
      return out
    }
    let values = features
    for (let layerIndex = 0; layerIndex < this.spec.layers.length; layerIndex++) {
      const layer = this.spec.layers[layerIndex]!
      const last = layerIndex === this.spec.layers.length - 1
      const next = layer.w.map((row, rowIndex) => {
        let sum = layer.b[rowIndex] ?? 0
        for (let i = 0; i < row.length; i++) sum += row[i]! * (values[i] ?? 0)
        return last ? sum : Math.tanh(sum)
      })
      values = next
    }
    this.spec.outputs.forEach((name, index) => {
      out[name] = values[index] ?? 0
    })
    return out
  }
}

export function argmaxAction(scores: Record<string, number>, actions: readonly string[]): string {
  let best = actions[0]!
  let bestScore = scores[best] ?? 0
  for (const action of actions) {
    const value = scores[action] ?? 0
    if (value > bestScore) {
      best = action
      bestScore = value
    }
  }
  return best
}
