export function makeRng(seed: string): () => number {
  let h = 2166136261
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return () => {
    h ^= h << 13
    h ^= h >>> 17
    h ^= h << 5
    return ((h >>> 0) % 1_000_000) / 1_000_000
  }
}

export function randInt(rng: () => number, max: number): number {
  return Math.floor(rng() * max)
}

export function pick<T>(rng: () => number, items: readonly T[]): T {
  return items[randInt(rng, items.length)]!
}
