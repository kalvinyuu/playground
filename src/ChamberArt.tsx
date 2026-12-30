import { useRef } from "preact/hooks"
import { useSignalEffect } from "@preact/signals"

export interface ArtEntry {
  agent: string
  gen: number
  medium: string
  style: string
  groovebox: string | null
  path: string
  passed: boolean
  reward: number
  detail: string
  content: string
}

let audioCtx: AudioContext | null = null
let stopCurrent: (() => void) | null = null

export function stopMusic() {
  stopCurrent?.()
  stopCurrent = null
  if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel()
}

function getAudio(): AudioContext | null {
  if (typeof window === "undefined") return null
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  if (!Ctor) return null
  audioCtx ??= new Ctor()
  if (audioCtx.state === "suspended") void audioCtx.resume()
  return audioCtx
}

const SCALES: Record<string, number[]> = {
  major: [0, 2, 4, 5, 7, 9, 11],
  minor: [0, 2, 3, 5, 7, 8, 10],
  minorPentatonic: [0, 3, 5, 7, 10],
  majorPentatonic: [0, 2, 4, 7, 9],
  dorian: [0, 2, 3, 5, 7, 9, 10],
  blues: [0, 3, 5, 6, 7, 10],
}

const freqOf = (midi: number) => 440 * 2 ** ((midi - 69) / 12)

interface MusicNote {
  track?: string
  pitch?: number
  start?: number
  length?: number
  velocity?: number
}
interface LoopStep {
  on?: boolean
  degree?: number
  velocity?: number
}
interface MusicData {
  tempo?: number
  key?: number
  scale?: string
  notes?: MusicNote[]
  steps?: Record<string, LoopStep[]>
}

function parseMusic(content: string): MusicData | null {
  try {
    const data = JSON.parse(content) as MusicData
    return data && typeof data === "object" ? data : null
  } catch {
    return null
  }
}

function musicRows(content: string): { name: string; cells: number[] }[] {
  const data = parseMusic(content)
  if (!data) return []
  if (Array.isArray(data.notes)) {
    const byTrack = new Map<string, number[]>()
    for (const note of data.notes) {
      const track = note.track ?? "note"
      if (!byTrack.has(track)) byTrack.set(track, Array(16).fill(0))
      const cells = byTrack.get(track)!
      const start = Math.max(0, Math.min(15, Math.round(Number(note.start) || 0)))
      cells[start] = Math.max(cells[start]!, Number(note.velocity) || 0.8)
    }
    return Array.from(byTrack.entries()).map(([name, cells]) => ({ name, cells }))
  }
  return Object.entries(data.steps ?? {}).map(([name, steps]) => ({
    name,
    cells: steps.slice(0, 16).map((step) => (step.on ? (step.velocity ?? 0.8) : 0)),
  }))
}

/** Schedule two bars of an agent's artifact through WebAudio; returns duration in ms. */
export function playMusic(content: string): number | null {
  const data = parseMusic(content)
  const audio = getAudio()
  if (!data || !audio) return null
  stopMusic()
  const tempo = Math.max(40, Math.min(220, Number(data.tempo) || 100))
  const stepDur = 60 / tempo / 4
  const startAt = audio.currentTime + 0.06
  const oscillators: OscillatorNode[] = []
  const key = ((Number(data.key) || 0) % 12 + 12) % 12
  const scale = SCALES[data.scale ?? ""] ?? SCALES.major!

  const tone = (
    frequency: number,
    at: number,
    duration: number,
    volume: number,
    type: OscillatorType,
  ) => {
    const osc = audio.createOscillator()
    const gain = audio.createGain()
    osc.type = type
    osc.frequency.setValueAtTime(Math.max(24, frequency), at)
    gain.gain.setValueAtTime(0.0001, at)
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, volume), at + 0.012)
    gain.gain.exponentialRampToValueAtTime(0.0001, at + Math.max(0.04, duration))
    osc.connect(gain)
    gain.connect(audio.destination)
    osc.start(at)
    osc.stop(at + Math.max(0.05, duration) + 0.02)
    oscillators.push(osc)
  }

  const kick = (at: number, volume: number) => {
    const osc = audio.createOscillator()
    const gain = audio.createGain()
    osc.type = "sine"
    osc.frequency.setValueAtTime(150, at)
    osc.frequency.exponentialRampToValueAtTime(46, at + 0.12)
    gain.gain.setValueAtTime(0.0001, at)
    gain.gain.exponentialRampToValueAtTime(volume * 0.55, at + 0.008)
    gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.17)
    osc.connect(gain)
    gain.connect(audio.destination)
    osc.start(at)
    osc.stop(at + 0.19)
    oscillators.push(osc)
  }

  const scaleNote = (degree: number, octave: number) => {
    const idx = ((degree % scale.length) + scale.length) % scale.length
    const octaveShift = Math.floor(degree / scale.length) * 12
    return key + octave * 12 + scale[idx]! + octaveShift
  }

  const bars = 2
  if (Array.isArray(data.notes)) {
    for (let rep = 0; rep < bars; rep++) {
      for (const note of data.notes) {
        const step = Math.max(0, Math.round(Number(note.start) || 0)) + rep * 16
        const at = startAt + step * stepDur
        const length = Math.max(0.5, Number(note.length) || 1) * stepDur * 0.9
        const volume = Math.min(0.5, (Number(note.velocity) || 0.8) * 0.35)
        const track = note.track ?? "FM lead"
        const pitch = Number(note.pitch) || 60
        if (track === "drumset") {
          if (pitch <= 36) kick(at, volume * 1.4)
          else if (pitch <= 40) tone(190, at, 0.09, volume * 0.5, "triangle")
          else tone(5200, at, 0.035, volume * 0.25, "square")
        } else {
          const type: OscillatorType =
            track === "chip bass" ? "square" : track === "FM lead" ? "triangle" : track === "pd" ? "sawtooth" : "sine"
          tone(freqOf(pitch), at, length, volume, type)
        }
      }
    }
  } else if (data.steps) {
    for (let rep = 0; rep < bars; rep++) {
      for (const [track, steps] of Object.entries(data.steps)) {
        steps.slice(0, 16).forEach((step, index) => {
          if (!step.on) return
          const at = startAt + (rep * 16 + index) * stepDur
          const volume = Math.min(0.5, (Number(step.velocity) || 0.8) * 0.35)
          const degree = Number(step.degree) || 0
          if (track === "kick") kick(at, volume * 1.4)
          else if (track === "snare") tone(185, at, 0.09, volume * 0.5, "triangle")
          else if (track === "hat") tone(5600, at, 0.03, volume * 0.22, "square")
          else if (track === "bass") tone(freqOf(scaleNote(degree, 2)), at, stepDur * 1.8, volume, "square")
          else if (track === "lead") tone(freqOf(scaleNote(degree, 5)), at, stepDur * 1.4, volume * 0.8, "triangle")
          else tone(freqOf(scaleNote(degree, 4)), at, stepDur * 3, volume * 0.6, "sine")
        })
      }
    }
  }
  stopCurrent = () => {
    for (const osc of oscillators) {
      try {
        osc.stop()
      } catch {
        // already stopped
      }
    }
  }
  return Math.ceil((bars * 16 * stepDur + 0.3) * 1000)
}

export function speakArt(text: string): number | null {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return null
  stopMusic()
  const utterance = new SpeechSynthesisUtterance(text)
  utterance.rate = 0.95
  window.speechSynthesis.speak(utterance)
  return Math.max(1800, Math.min(30000, text.length * 70))
}

function hashText(text: string): number {
  let hash = 2166136261
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return hash >>> 0
}

function seeded(hash: number): () => number {
  let state = hash || 1
  return () => {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    return (state >>> 0) / 4294967296
  }
}

const PALETTES: Record<string, string[]> = {
  brutalist: ["#222522", "#8d938a", "#d7d4c8", "#434b44", "#b23a2e"],
  pastel: ["#f4e6e8", "#b9d7e8", "#f6e2b3", "#c8e6c9", "#d6c6e8"],
  geometric: ["#1f4fb8", "#e8b83a", "#b23a2e", "#0e6f6a", "#eee9d8"],
  grimy: ["#2b2a22", "#58523a", "#7e7a5a", "#9f6d3a", "#151712"],
  surreal: ["#3b1f5c", "#e85d75", "#49c6b0", "#f2c14e", "#1b1f4b"],
}

function drawVisualArt(canvas: HTMLCanvasElement, content: string, medium: string) {
  const ctx = canvas.getContext("2d")
  if (!ctx) return
  const width = canvas.width
  const height = canvas.height
  const rng = seeded(hashText(content))
  const style = content.match(/\[([^\]]+)\]/)?.[1] ?? "geometric"
  const palette = PALETTES[style] ?? PALETTES.geometric!
  const gradient = ctx.createLinearGradient(0, 0, width, height)
  gradient.addColorStop(0, palette[0]!)
  gradient.addColorStop(1, palette[1]!)
  ctx.clearRect(0, 0, width, height)
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, width, height)

  if (medium === "sculpture") {
    const cx = width * (0.35 + rng() * 0.3)
    const cy = height * 0.55
    for (let i = 0; i < 8; i++) {
      const radius = 16 + i * (6 + rng() * 5)
      ctx.globalAlpha = 0.18 + rng() * 0.3
      ctx.fillStyle = palette[(i + 2) % palette.length]!
      ctx.beginPath()
      const sides = 3 + Math.floor(rng() * 4)
      for (let s = 0; s < sides; s++) {
        const angle = (s / sides) * Math.PI * 2 + i * 0.3
        const x = cx + Math.cos(angle) * radius * (0.7 + rng() * 0.5)
        const y = cy + Math.sin(angle) * radius * (0.5 + rng() * 0.4)
        if (s === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      }
      ctx.closePath()
      ctx.fill()
    }
  } else if (style === "geometric" || style === "brutalist") {
    for (let i = 0; i < 26; i++) {
      ctx.globalAlpha = 0.25 + rng() * 0.55
      ctx.fillStyle = palette[(i + 1 + Math.floor(rng() * 3)) % palette.length]!
      const w = 12 + rng() * width * 0.32
      const h = 8 + rng() * height * 0.42
      ctx.fillRect(rng() * (width - w * 0.4), rng() * (height - h * 0.4), w, h)
    }
  } else {
    for (let i = 0; i < 34; i++) {
      ctx.globalAlpha = 0.18 + rng() * 0.55
      ctx.fillStyle = palette[(i + 2 + Math.floor(rng() * 3)) % palette.length]!
      ctx.beginPath()
      const x = rng() * width
      const y = rng() * height
      const r = 5 + rng() * height * 0.32
      if (rng() < 0.5) ctx.arc(x, y, r, 0, Math.PI * 2)
      else ctx.ellipse(x, y, r, r * (0.3 + rng() * 0.6), rng() * Math.PI, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  ctx.globalAlpha = 1
}

function VisualArt({ content, medium }: { content: string; medium: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  useSignalEffect(() => {
    const canvas = canvasRef.current
    if (canvas) drawVisualArt(canvas, content, medium)
  })
  return <canvas ref={canvasRef} width={256} height={144} class="art-canvas" aria-label={`${medium} by agent`} />
}

export function ArtCard({
  art,
  playing,
  onPlay,
  onStop,
}: {
  art: ArtEntry
  playing: boolean
  onPlay: () => void
  onStop: () => void
}) {
  const isMusic = art.medium === "music"
  const isVisual = art.medium === "painting" || art.medium === "sculpture"
  const rows = isMusic ? musicRows(art.content) : []
  return (
    <article class={`art-card ${playing ? "playing" : ""} ${art.passed ? "" : "failed"}`}>
      <div class="art-head">
        <div>
          <strong>{art.agent}</strong>
          <span class="art-medium">
            {art.medium} · {art.style}
          </span>
        </div>
        <span class={`art-gen ${art.passed ? "pass" : "fail"}`}>
          g{art.gen} · {art.passed ? "pass" : "fail"}
        </span>
      </div>
      {isMusic ? (
        <div class="art-steps" aria-hidden="true">
          {rows.map((row) => (
            <div class="art-step-row" key={row.name}>
              <span>{row.name}</span>
              {row.cells.map((value, index) => (
                <i key={index} style={{ opacity: value ? 0.35 + value * 0.65 : 0.1 }} />
              ))}
            </div>
          ))}
        </div>
      ) : isVisual ? (
        <VisualArt content={art.content} medium={art.medium} />
      ) : (
        <p class="art-text">{art.content}</p>
      )}
      {isVisual ? <p class="art-caption">{art.content}</p> : null}
      {isMusic || !isVisual ? (
        <div class="art-actions">
          <button type="button" class="btn" onClick={() => (playing ? onStop() : onPlay())}>
            {playing ? "Stop" : isMusic ? "Play" : "Listen"}
          </button>
          <span class="muted small">{isMusic ? `${art.groovebox ?? "WebAudio"} synth` : "spoken"}</span>
        </div>
      ) : null}
    </article>
  )
}
