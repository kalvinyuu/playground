import { BoidsSim } from "./boids"
import { CyclicSim } from "./cyclic"
import { FlappySim } from "./flappy"
import { IpdSim } from "./ipd"
import { LifeSim } from "./life"
import { SandSim } from "./sand"
import { SugarscapeSim } from "./sugarscape"

export const SIM_KINDS = ["sugarscape", "ipd", "flappy", "boids", "life", "sand", "cyclic"] as const
export type SimKind = (typeof SIM_KINDS)[number]

export function isSimKind(value: string): value is SimKind {
  return (SIM_KINDS as readonly string[]).includes(value)
}

export type AnySimulation =
  | SugarscapeSim
  | IpdSim
  | FlappySim
  | BoidsSim
  | LifeSim
  | SandSim
  | CyclicSim

export function createSimulation(kind: "sugarscape", seed: string): SugarscapeSim
export function createSimulation(kind: "ipd", seed: string): IpdSim
export function createSimulation(kind: "flappy", seed: string): FlappySim
export function createSimulation(kind: "boids", seed: string): BoidsSim
export function createSimulation(kind: "life", seed: string): LifeSim
export function createSimulation(kind: "sand", seed: string): SandSim
export function createSimulation(kind: "cyclic", seed: string): CyclicSim
export function createSimulation(kind: SimKind, seed: string): AnySimulation
export function createSimulation(kind: SimKind, seed: string): AnySimulation {
  switch (kind) {
    case "sugarscape":
      return new SugarscapeSim(seed)
    case "ipd":
      return new IpdSim(seed)
    case "flappy":
      return new FlappySim(seed)
    case "boids":
      return new BoidsSim(seed)
    case "life":
      return new LifeSim(seed)
    case "sand":
      return new SandSim(seed)
    case "cyclic":
      return new CyclicSim(seed)
  }
}
