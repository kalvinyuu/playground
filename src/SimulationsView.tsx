import { useSignal, useSignalEffect } from "@preact/signals"
import { useRef } from "preact/hooks"
import { serviceFetch } from "./pyApi"
import type { BoidsSnapshot } from "./simulations/boids"
import type { CyclicMode, CyclicSnapshot } from "./simulations/cyclic"
import type { FlappySnapshot } from "./simulations/flappy"
import type { IpdSnapshot, Strategy } from "./simulations/ipd"
import type { LifeSnapshot } from "./simulations/life"
import type { SandMaterial, SandSnapshot } from "./simulations/sand"
import type { SimKind } from "./simulations"
import type { SugarSnapshot } from "./simulations/sugarscape"

type PolicyKind = "sugarscape" | "ipd" | "flappy" | "boids"
type SimSnapshot =
  | SugarSnapshot
  | IpdSnapshot
  | FlappySnapshot
  | BoidsSnapshot
  | LifeSnapshot
  | SandSnapshot
  | CyclicSnapshot
type SimData = SimSnapshot & { id: string }

const SIMS: { kind: SimKind; label: string; blurb: string; baseDelay: number }[] = [
  {
    kind: "sugarscape",
    label: "Sugarscape",
    blurb: "Agents harvest sugar and spice hills, move to richer cells, barter, reproduce and starve. Watch wealth inequality form.",
    baseDelay: 420,
  },
  {
    kind: "ipd",
    label: "Prisoner's Dilemma",
    blurb: "A ring of fixed strategies plays repeated prisoner's dilemma. Defections are logged and gossip moves reputation.",
    baseDelay: 900,
  },
  {
    kind: "flappy",
    label: "Flappy Bird",
    blurb: "A population of linear policies evolves live: flap if the weighted gap and fall features say so. Best genomes breed.",
    baseDelay: 35,
  },
  {
    kind: "boids",
    label: "Boids",
    blurb: "Reynolds flocking with separation, alignment and cohesion. The order parameter shows how quickly a flock forms.",
    baseDelay: 50,
  },
  {
    kind: "life",
    label: "Game of Life",
    blurb: "Conway's Game of Life and variants: toggle cells, switch rule strings, randomise, and watch patterns live or settle.",
    baseDelay: 160,
  },
  {
    kind: "sand",
    label: "Falling Sand",
    blurb: "Elemental falling sand, water, fire, stone and oil. Paint materials with the mouse and watch them interact.",
    baseDelay: 90,
  },
  {
    kind: "cyclic",
    label: "Cyclic Media",
    blurb: "Cyclic cellular automata and excitable media: rotating colour waves, spirals and travelling excitation pulses.",
    baseDelay: 120,
  },
]

function isPolicyKind(kind: SimKind): kind is PolicyKind {
  return kind === "sugarscape" || kind === "ipd" || kind === "flappy" || kind === "boids"
}

const STRATEGY_COLORS: Record<Strategy, string> = {
  "always-cooperate": "#1a7a4c",
  "always-defect": "#b23a2e",
  "tit-for-tat": "#1f4fb8",
  grudger: "#7a4fb0",
  "generous-tit-for-tat": "#0e6f6a",
  random: "#9a6a15",
  pavlov: "#a44b7c",
}

const POLICY_EXAMPLES: Record<PolicyKind, object> = {
  sugarscape: {
    type: "linear",
    weights: {
      stay: [0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0],
      N: [0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0],
      S: [0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0],
      E: [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0],
      W: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
    },
  },
  ipd: {
    type: "linear",
    weights: {
      C: [1, 0, 0, 0, 0, 0, 0],
      D: [0, 0, 2, 0, 0, 0, 0],
    },
  },
  flappy: {
    type: "linear",
    weights: {
      flap: [-15, -100, 0.5],
    },
  },
  boids: {
    type: "linear",
    weights: {
      ax: [0, 0.03, 0, 0.004, 0, 0.12, 0, -0.015, 0],
      ay: [0, 0, 0.03, 0, 0.004, 0, 0.12, 0, -0.015],
    },
  },
}

const POLICY_CONTRACTS: Record<PolicyKind, string> = {
  sugarscape:
    "Features (13): [1, sugar/50, spice/50, curSugar/4, curSpice/4, N sugar, N spice, S sugar, S spice, E sugar, E spice, W sugar, W spice]. Outputs: stay, N, S, E, W (argmax). Applied to every agent.",
  ipd:
    "Features (7): [1, oppLastC, oppLastD, ownLastC, ownLastD, myRep, oppRep]. Outputs: C, D (argmax). Applied to every ring agent.",
  flappy:
    "Features (3): [1, (gapCenter − y)/100, vy/6]. Output: flap (flap when score > 0). Applied to every bird.",
  boids:
    "Features (9): [1, alignX, alignY, cohX, cohY, sepX, sepY, vx, vy]. Outputs: ax, ay (steering acceleration, clamped). Applied to every boid.",
}

function api<T>(url: string, init?: RequestInit): Promise<T> {
  return serviceFetch(url, { headers: { "content-type": "application/json" }, ...init }).then(async (response) => {
    const body = (await response.json().catch(() => ({}))) as T & { error?: string }
    if (!response.ok) throw new Error(body.error ?? `Request failed (${response.status})`)
    return body
  })
}

function Sparkline({ values, color = "var(--moss)" }: { values: number[]; color?: string }) {
  if (values.length < 2) return <div class="sim-spark-empty muted small">collecting history…</div>
  const W = 220
  const H = 44
  const min = Math.min(...values)
  const max = Math.max(...values)
  const range = max - min || 1
  const points = values
    .map((value, index) => {
      const x = 4 + (index / (values.length - 1)) * (W - 8)
      const y = 4 + (1 - (value - min) / range) * (H - 8)
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(" ")
  return (
    <svg class="sim-spark" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
      <polyline points={points} fill="none" stroke={color} stroke-width="1.8" />
    </svg>
  )
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div class="sim-metric">
      <em>{label}</em>
      <strong>{value}</strong>
    </div>
  )
}

function Events({ lines }: { lines: string[] }) {
  if (!lines.length) return <p class="muted small">No events yet.</p>
  return (
    <ul class="sim-events">
      {[...lines].reverse().map((line, index) => (
        <li key={`${index}-${line}`}>{line}</li>
      ))}
    </ul>
  )
}

function SugarscapeStage({ data }: { data: SugarSnapshot }) {
  const cell = 22
  const width = data.width * cell
  const height = data.height * cell
  const top = [...data.agents]
    .sort((a, b) => b.sugar + b.spice - (a.sugar + a.spice))
    .slice(0, 7)
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">sugarscape-lite · generation {data.gen}</span>
            <h3>Sugar &amp; spice hills</h3>
          </div>
          <div class="sim-legend">
            <span><i style={{ background: "#d9a520" }} /> sugar</span>
            <span><i style={{ background: "#9a4f1a" }} /> spice</span>
            <span><i style={{ background: "#1f4fb8" }} /> agent</span>
          </div>
        </div>
        <svg class="sim-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Sugarscape resource grid with agents">
          {data.sugar.map((row, y) =>
            row.map((s, x) => {
              const p = data.spice[y]?.[x] ?? 0
              return (
                <g key={`${x}-${y}`}>
                  <rect x={x * cell} y={y * cell} width={cell} height={cell} fill="#eef0e7" stroke="#d5dbcf" stroke-width="0.4" />
                  {s > 0 ? (
                    <rect x={x * cell} y={y * cell} width={cell} height={cell} fill="#d9a520" opacity={0.12 + (s / 4) * 0.72} />
                  ) : null}
                  {p > 0 ? (
                    <rect x={x * cell} y={y * cell} width={cell} height={cell} fill="#9a4f1a" opacity={0.1 + (p / 4) * 0.62} />
                  ) : null}
                </g>
              )
            }),
          )}
          {data.agents.map((agent) => {
            const wealth = agent.sugar + agent.spice
            const radius = 4 + Math.min(5, Math.sqrt(Math.max(0, wealth)) / 3.2)
            return (
              <g key={agent.id}>
                <circle
                  cx={agent.x * cell + cell / 2}
                  cy={agent.y * cell + cell / 2}
                  r={radius}
                  fill={wealth >= data.stats.meanWealth * 1.4 ? "#1f4fb8" : "#0e6f6a"}
                  stroke="#fff"
                  stroke-width="1.4"
                >
                  <title>{`${agent.name} · sugar ${agent.sugar} · spice ${agent.spice} · vision ${agent.vision}`}</title>
                </circle>
              </g>
            )
          })}
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="population" value={data.stats.population} />
            <Metric label="mean wealth" value={data.stats.meanWealth} />
            <Metric label="max wealth" value={data.stats.maxWealth} />
            <Metric label="gini" value={data.stats.gini} />
            <Metric label="births" value={data.stats.births} />
            <Metric label="deaths" value={data.stats.deaths} />
            <Metric label="trades" value={data.stats.trades} />
            <Metric label="gen" value={data.gen} />
          </div>
          <p class="muted small sim-history-label">mean wealth</p>
          <Sparkline values={data.history.map((h) => h.mean)} />
          <p class="muted small sim-history-label">gini</p>
          <Sparkline values={data.history.map((h) => h.gini)} color="var(--amber)" />
        </section>
        <section class="panel">
          <span class="eyebrow">richest agents</span>
          <ul class="sim-list">
            {top.map((agent) => (
              <li key={agent.id}>
                <span>{agent.name}</span>
                <span>{agent.sugar + agent.spice}</span>
              </li>
            ))}
          </ul>
        </section>
        <section class="panel">
          <span class="eyebrow">events</span>
          <Events lines={data.events} />
        </section>
      </aside>
    </div>
  )
}

function IpdStage({ data }: { data: IpdSnapshot }) {
  const cx = 180
  const cy = 180
  const radius = 132
  const positions = data.agents.map((_, index) => {
    const angle = -Math.PI / 2 + (index / data.agents.length) * Math.PI * 2
    return { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius }
  })
  const leaderboard = [...data.agents].sort((a, b) => b.score - a.score)
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">iterated prisoner's dilemma · round {data.round}</span>
            <h3>Ring of strategies</h3>
          </div>
          <div class="sim-legend">
            <span><i style={{ background: "#1a7a4c" }} /> both cooperate</span>
            <span><i style={{ background: "#9a6a15" }} /> one defects</span>
            <span><i style={{ background: "#b23a2e" }} /> both defect</span>
          </div>
        </div>
        <svg class="sim-svg sim-svg-dark" viewBox="0 0 360 360" role="img" aria-label="Ring of prisoner's dilemma agents">
          {data.edges.map((edge, index) => {
            const a = positions[edge.a]!
            const b = positions[edge.b]!
            const color =
              edge.aMove === "C" && edge.bMove === "C"
                ? "#1a7a4c"
                : edge.aMove === "D" && edge.bMove === "D"
                  ? "#b23a2e"
                  : "#9a6a15"
            return (
              <line
                key={`${edge.a}-${edge.b}-${index}`}
                x1={a.x}
                y1={a.y}
                x2={b.x}
                y2={b.y}
                stroke={color}
                stroke-width="3"
                opacity="0.6"
              />
            )
          })}
          {data.agents.map((agent, index) => {
            const pos = positions[index]!
            return (
              <g key={agent.id}>
                <circle cx={pos.x} cy={pos.y} r="17" fill={STRATEGY_COLORS[agent.strategy]} stroke="#fff" stroke-width="2">
                  <title>{`${agent.name} · ${agent.strategy} · score ${agent.score} · rep ${agent.reputation}`}</title>
                </circle>
                <text x={pos.x} y={pos.y + 4} text-anchor="middle" fill="#fff" font-size="11" font-family="var(--sans)" font-weight="600">
                  {agent.name.slice(0, 1)}
                </text>
                <text x={pos.x} y={pos.y + 31} text-anchor="middle" fill="#cfd8cc" font-size="9" font-family="var(--mono)">
                  {agent.name}
                </text>
                <text x={pos.x} y={pos.y - 23} text-anchor="middle" fill="#f2f4ec" font-size="9" font-family="var(--mono)">
                  {agent.score}
                </text>
              </g>
            )
          })}
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="round" value={data.round} />
            <Metric label="cooperation" value={`${(data.stats.cooperationRate * 100).toFixed(0)}%`} />
            <Metric label="avg score" value={data.stats.avgScore} />
            <Metric label="matches" value={data.stats.totalMatches} />
          </div>
          <p class="muted small sim-history-label">cooperation rate</p>
          <Sparkline values={data.history.map((h) => h.coop)} color="var(--blue)" />
        </section>
        <section class="panel">
          <span class="eyebrow">leaderboard</span>
          <ul class="sim-list">
            {leaderboard.map((agent) => (
              <li key={agent.id}>
                <span>
                  <i class="sim-dot" style={{ background: STRATEGY_COLORS[agent.strategy] }} />
                  {agent.name} · {agent.strategy}
                </span>
                <span>{agent.score}</span>
              </li>
            ))}
          </ul>
        </section>
        <section class="panel">
          <span class="eyebrow">defection &amp; gossip log</span>
          <Events lines={data.events} />
        </section>
      </aside>
    </div>
  )
}

function FlappyStage({ data }: { data: FlappySnapshot }) {
  const aliveBirds = data.birds.filter((bird) => bird.alive)
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">evolutionary flappy bird · generation {data.gen}</span>
            <h3>Bird population</h3>
          </div>
          <div class="sim-legend">
            <span><i style={{ background: "#e8b83a" }} /> alive bird</span>
            <span><i style={{ background: "#3d6b2f" }} /> pipes</span>
          </div>
        </div>
        <svg class="sim-svg sim-svg-sky" viewBox={`0 0 ${data.width} ${data.height}`} role="img" aria-label="Flappy Bird evolution">
          <rect x="0" y="0" width={data.width} height={data.groundY} fill="#dbe9e4" />
          <rect x="0" y={data.groundY} width={data.width} height={data.height - data.groundY} fill="#cbbf9a" />
          {[100, 200, 300].map((x) => (
            <line key={x} x1={x} y1="0" x2={x} y2={data.groundY} stroke="#c5d6cf" stroke-width="1" stroke-dasharray="4 7" />
          ))}
          {data.pipes.map((pipe, index) => {
            const topHeight = pipe.gapY - data.gap / 2
            const bottomY = pipe.gapY + data.gap / 2
            return (
              <g key={index}>
                <rect x={pipe.x} y="0" width={data.pipeWidth} height={Math.max(0, topHeight)} fill="#3d6b2f" stroke="#2d5023" stroke-width="2" />
                <rect
                  x={pipe.x}
                  y={bottomY}
                  width={data.pipeWidth}
                  height={Math.max(0, data.groundY - bottomY)}
                  fill="#3d6b2f"
                  stroke="#2d5023"
                  stroke-width="2"
                />
              </g>
            )
          })}
          {aliveBirds.map((bird) => (
            <g key={bird.id}>
              <circle cx={data.birdX} cy={bird.y} r={data.birdRadius} fill="#e8b83a" stroke="#8a5a12" stroke-width="2">
                <title>{`bird ${bird.id} · score ${bird.score}`}</title>
              </circle>
              <circle cx={data.birdX + 3} cy={bird.y - 3} r="1.7" fill="#151c17" />
              <polygon
                points={`${data.birdX + data.birdRadius},${bird.y} ${data.birdX + data.birdRadius + 7},${bird.y + 2} ${data.birdX + data.birdRadius},${bird.y + 4}`}
                fill="#c96a1a"
              />
            </g>
          ))}
          <text x="12" y="24" fill="#151c17" font-family="var(--mono)" font-size="13">
            gen {data.gen} · alive {aliveBirds.length}/{data.birds.length} · best {data.stats.bestScore}
          </text>
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="generation" value={data.gen} />
            <Metric label="alive" value={`${data.stats.alive}/${data.stats.population}`} />
            <Metric label="best score" value={data.stats.bestScore} />
            <Metric label="best ever" value={data.stats.bestEver} />
            <Metric label="mean score" value={data.stats.meanScore} />
            <Metric label="tick" value={data.tick} />
          </div>
          <p class="muted small sim-history-label">best score per generation</p>
          <Sparkline values={data.history.map((h) => h.best)} color="var(--amber)" />
          <p class="muted small sim-history-label">mean score per generation</p>
          <Sparkline values={data.history.map((h) => h.mean)} color="var(--good)" />
        </section>
        <section class="panel">
          <span class="eyebrow">evolution log</span>
          <Events lines={data.events} />
        </section>
      </aside>
    </div>
  )
}

function BoidsStage({ data }: { data: BoidsSnapshot }) {
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">boids flocking · tick {data.tick}</span>
            <h3>Flocking field</h3>
          </div>
          <div class="sim-legend">
            <span><i style={{ background: "#1f4fb8" }} /> heading</span>
            <span>separation · alignment · cohesion</span>
          </div>
        </div>
        <svg class="sim-svg sim-svg-dark" viewBox={`0 0 ${data.width} ${data.height}`} role="img" aria-label="Boids flocking simulation">
          <rect x="0" y="0" width={data.width} height={data.height} fill="#151c17" />
          {data.boids.map((boid) => {
            const angle = (Math.atan2(boid.vy, boid.vx) * 180) / Math.PI
            const hue = (angle + 360) % 360
            return (
              <polygon
                key={boid.id}
                points="7,0 -4,4 -4,-4"
                transform={`translate(${boid.x.toFixed(1)} ${boid.y.toFixed(1)}) rotate(${angle.toFixed(1)})`}
                fill={`hsl(${hue.toFixed(0)} 62% 64%)`}
              />
            )
          })}
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="boids" value={data.stats.count} />
            <Metric label="order" value={data.stats.order} />
            <Metric label="mean speed" value={data.stats.meanSpeed} />
            <Metric label="mean neighbours" value={data.stats.meanNeighbors} />
            <Metric label="tick" value={data.tick} />
            <Metric label="world" value={`${data.width}×${data.height}`} />
          </div>
          <p class="muted small sim-history-label">order parameter</p>
          <Sparkline values={data.history.map((h) => h.order)} color="var(--blue)" />
        </section>
        <section class="panel">
          <span class="eyebrow">rules</span>
          <ul class="sim-events">
            {data.events.map((line, index) => (
              <li key={index}>{line}</li>
            ))}
          </ul>
        </section>
      </aside>
    </div>
  )
}

function gridPoint(
  event: { clientX: number; clientY: number; currentTarget: EventTarget | null },
  cols: number,
  rows: number,
): { x: number; y: number } | null {
  const svg = event.currentTarget as SVGSVGElement
  const rect = svg.getBoundingClientRect()
  if (rect.width <= 0 || rect.height <= 0) return null
  const x = Math.floor(((event.clientX - rect.left) / rect.width) * cols)
  const y = Math.floor(((event.clientY - rect.top) / rect.height) * rows)
  if (x < 0 || y < 0 || x >= cols || y >= rows) return null
  return { x, y }
}

function LifeStage({ data, onAction }: { data: LifeSnapshot; onAction: (payload: Record<string, unknown>) => void }) {
  const cell = 13
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">game of life · generation {data.gen}</span>
            <h3>{data.rules.find((rule) => rule.id === data.rule)?.label ?? data.rule}</h3>
          </div>
          <div class="sim-legend">
            <span><i style={{ background: "#9ee35a" }} /> live cell</span>
            <span>B{data.rules.find((rule) => rule.id === data.rule)?.birth || "–"}/S{data.rules.find((rule) => rule.id === data.rule)?.survive || "–"}</span>
          </div>
        </div>
        <div class="filter-row sim-toolbar">
          <label class="control-field">
            <span class="eyebrow">rule</span>
            <select
              class="preset-select"
              value={data.rule}
              onChange={(event) => onAction({ action: "setRule", rule: (event.target as HTMLSelectElement).value })}
            >
              {data.rules.map((rule) => (
                <option key={rule.id} value={rule.id}>
                  {rule.label} · B{rule.birth || "–"}/S{rule.survive || "–"}
                </option>
              ))}
            </select>
          </label>
          <button type="button" class="btn" onClick={() => onAction({ action: "randomize" })}>
            Randomize
          </button>
          <button type="button" class="btn" onClick={() => onAction({ action: "clear" })}>
            Clear
          </button>
          <span class="muted small">click a cell to toggle</span>
        </div>
        <svg
          class="sim-svg sim-svg-dark sim-svg-pixel"
          viewBox={`0 0 ${data.width * cell} ${data.height * cell}`}
          preserveAspectRatio="none"
          role="img"
          aria-label="Game of Life grid"
          onClick={(event) => {
            const point = gridPoint(event, data.width, data.height)
            if (point) onAction({ action: "toggle", x: point.x, y: point.y })
          }}
        >
          <rect x="0" y="0" width={data.width * cell} height={data.height * cell} fill="#111713" />
          {data.cells.map((value, index) => {
            if (!value) return null
            const x = index % data.width
            const y = Math.floor(index / data.width)
            return <rect key={index} x={x * cell} y={y * cell} width={cell} height={cell} fill="#9ee35a" />
          })}
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="generation" value={data.gen} />
            <Metric label="population" value={data.stats.population} />
            <Metric label="density" value={data.stats.density} />
            <Metric label="grid" value={`${data.width}×${data.height}`} />
          </div>
          <p class="muted small sim-history-label">population history</p>
          <Sparkline values={data.history.map((h) => h.pop)} color="var(--good)" />
        </section>
        <section class="panel">
          <span class="eyebrow">events</span>
          <Events lines={data.events} />
        </section>
      </aside>
    </div>
  )
}

const SAND_COLORS: Record<string, string> = {
  sand: "#d9b45a",
  water: "#4a8fe0",
  fire: "#f06a2a",
  stone: "#70756a",
  oil: "#4a3b2c",
}

function SandStage({ data, onAction }: { data: SandSnapshot; onAction: (payload: Record<string, unknown>) => void }) {
  const material = useSignal<SandMaterial>("sand")
  const brush = useSignal(2)
  const lastPaint = useRef(0)
  const cell = 8
  const paint = (event: PointerEvent) => {
    const now = Date.now()
    if (event.type === "pointermove") {
      if (event.buttons !== 1) return
      if (now - lastPaint.current < 45) return
    }
    lastPaint.current = now
    const point = gridPoint(event, data.width, data.height)
    if (point) onAction({ action: "paint", x: point.x, y: point.y, material: material.value, brush: brush.value })
  }
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">elemental falling sand · tick {data.tick}</span>
            <h3>Sandbox</h3>
          </div>
          <div class="sim-legend">
            {(["sand", "water", "fire", "stone", "oil"] as const).map((name) => (
              <span key={name}>
                <i style={{ background: SAND_COLORS[name] }} /> {name}
              </span>
            ))}
          </div>
        </div>
        <div class="filter-row sim-toolbar">
          <div class="sim-material-row">
            {(["sand", "water", "fire", "stone", "oil", "empty"] as const).map((name) => (
              <button
                key={name}
                type="button"
                class={`sim-tab ${material.value === name ? "active" : ""}`}
                onClick={() => {
                  material.value = name
                }}
              >
                {name === "empty" ? "eraser" : name}
              </button>
            ))}
          </div>
          <label class="sim-brush">
            <span class="eyebrow">brush</span>
            <input
              type="range"
              min="0"
              max="5"
              value={brush.value}
              onInput={(event) => {
                brush.value = Number((event.target as HTMLInputElement).value)
              }}
            />
            <strong>{brush.value}</strong>
          </label>
          <button type="button" class="btn" onClick={() => onAction({ action: "setRain", enabled: !data.autoRain })}>
            {data.autoRain ? "Rain: on" : "Rain: off"}
          </button>
          <button type="button" class="btn" onClick={() => onAction({ action: "reset" })}>
            Reset scene
          </button>
          <span class="muted small">click or drag to paint</span>
        </div>
        <svg
          class="sim-svg sim-svg-dark sim-svg-pixel"
          viewBox={`0 0 ${data.width * cell} ${data.height * cell}`}
          preserveAspectRatio="none"
          role="img"
          aria-label="Elemental falling sand sandbox"
          onPointerDown={paint}
          onPointerMove={paint}
        >
          <rect x="0" y="0" width={data.width * cell} height={data.height * cell} fill="#10140f" />
          {data.cells.map((value, index) => {
            if (!value) return null
            const name = data.materials[value] ?? "empty"
            const x = index % data.width
            const y = Math.floor(index / data.width)
            return (
              <rect
                key={index}
                x={x * cell}
                y={y * cell}
                width={cell}
                height={cell}
                fill={SAND_COLORS[name] ?? "#fff"}
                opacity={name === "fire" ? 0.75 + 0.25 * ((index + data.tick) % 3) / 2 : 1}
              />
            )
          })}
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="tick" value={data.tick} />
            <Metric label="particles" value={data.stats.particles} />
            <Metric label="sand" value={data.stats.sand} />
            <Metric label="water" value={data.stats.water} />
            <Metric label="fire" value={data.stats.fire} />
            <Metric label="oil" value={data.stats.oil} />
            <Metric label="stone" value={data.stats.stone} />
            <Metric label="rain" value={data.autoRain ? "on" : "off"} />
          </div>
          <p class="muted small sim-history-label">particle count</p>
          <Sparkline values={data.history.map((h) => h.particles)} color="var(--amber)" />
        </section>
        <section class="panel">
          <span class="eyebrow">events</span>
          <Events lines={data.events} />
        </section>
      </aside>
    </div>
  )
}

function cyclicColor(mode: CyclicMode, state: number, states: number): string {
  if (mode === "excitable") {
    return state === 1 ? "#ffd166" : state === 2 ? "#7a4fb0" : "#16242b"
  }
  if (state === 0) return "#1b211d"
  const hue = ((state - 1) / Math.max(1, states - 1)) * 300
  return `hsl(${hue.toFixed(0)} 78% 58%)`
}

function CyclicStage({ data, onAction }: { data: CyclicSnapshot; onAction: (payload: Record<string, unknown>) => void }) {
  const cell = 12
  return (
    <div class="sim-layout">
      <section class="panel sim-stage">
        <div class="panel-head">
          <div>
            <span class="eyebrow">cellular automata · tick {data.tick}</span>
            <h3>{data.mode === "cyclic" ? "Cyclic waves" : "Excitable media"}</h3>
          </div>
          <div class="sim-legend">
            <span>{data.mode === "cyclic" ? `${data.states}-state cyclic rule` : "susceptible → excited → refractory"}</span>
          </div>
        </div>
        <div class="filter-row sim-toolbar">
          <label class="control-field">
            <span class="eyebrow">mode</span>
            <select
              class="preset-select"
              value={data.mode}
              onChange={(event) => onAction({ action: "setMode", mode: (event.target as HTMLSelectElement).value })}
            >
              <option value="cyclic">Cyclic · 12 states</option>
              <option value="excitable">Excitable · 3 states</option>
            </select>
          </label>
          <button type="button" class="btn" onClick={() => onAction({ action: "randomize" })}>
            Randomize
          </button>
          <button type="button" class="btn" onClick={() => onAction({ action: "clear" })}>
            Clear
          </button>
          <span class="muted small">click to inject a pulse</span>
        </div>
        <svg
          class="sim-svg sim-svg-dark sim-svg-pixel"
          viewBox={`0 0 ${data.width * cell} ${data.height * cell}`}
          preserveAspectRatio="none"
          role="img"
          aria-label="Cyclic or excitable cellular automata grid"
          onClick={(event) => {
            const point = gridPoint(event, data.width, data.height)
            if (point) onAction({ action: "inject", x: point.x, y: point.y })
          }}
        >
          <rect x="0" y="0" width={data.width * cell} height={data.height * cell} fill="#0f1210" />
          {data.cells.map((state, index) => {
            const x = index % data.width
            const y = Math.floor(index / data.width)
            return (
              <rect
                key={index}
                x={x * cell}
                y={y * cell}
                width={cell}
                height={cell}
                fill={cyclicColor(data.mode, state, data.states)}
              />
            )
          })}
        </svg>
      </section>
      <aside class="view-stack">
        <section class="panel">
          <div class="sim-metrics">
            <Metric label="tick" value={data.tick} />
            <Metric label="mode" value={data.mode} />
            <Metric label="entropy" value={data.stats.entropy} />
            <Metric label="change rate" value={data.stats.changeRate} />
            <Metric label="excited" value={`${(data.stats.excited * 100).toFixed(0)}%`} />
            <Metric label="grid" value={`${data.width}×${data.height}`} />
          </div>
          <p class="muted small sim-history-label">entropy</p>
          <Sparkline values={data.history.map((h) => h.entropy)} color="var(--blue)" />
          <p class="muted small sim-history-label">change rate</p>
          <Sparkline values={data.history.map((h) => h.changeRate)} color="var(--amber)" />
        </section>
        <section class="panel">
          <span class="eyebrow">events</span>
          <Events lines={data.events} />
        </section>
      </aside>
    </div>
  )
}

function SimStage({
  data,
  onAction,
}: {
  data: SimData
  onAction: (payload: Record<string, unknown>) => void
}) {
  switch (data.kind) {
    case "sugarscape":
      return <SugarscapeStage data={data} />
    case "ipd":
      return <IpdStage data={data} />
    case "flappy":
      return <FlappyStage data={data} />
    case "boids":
      return <BoidsStage data={data} />
    case "life":
      return <LifeStage data={data} onAction={onAction} />
    case "sand":
      return <SandStage data={data} onAction={onAction} />
    case "cyclic":
      return <CyclicStage data={data} onAction={onAction} />
  }
}

export function SimulationsView() {
  const kind = useSignal<SimKind>("sugarscape")
  const data = useSignal<SimData | null>(null)
  const seed = useSignal("sim-1")
  const playing = useSignal(false)
  const busy = useSignal(false)
  const speed = useSignal(1)
  const error = useSignal<string | null>(null)
  const policyText = useSignal(JSON.stringify(POLICY_EXAMPLES.sugarscape, null, 2))
  const policyMessage = useSignal<string | null>(null)

  const create = async (target: SimKind = kind.value) => {
    policyMessage.value = null
    busy.value = true
    error.value = null
    playing.value = false
    try {
      const next = await api<SimData>(`/api/simulations/${target}`, {
        method: "POST",
        body: JSON.stringify({ seed: seed.value.trim() || undefined }),
      })
      kind.value = target
      data.value = next
      seed.value = next.seed
    } catch (err) {
      error.value = (err as Error).message
    } finally {
      busy.value = false
    }
  }

  const step = async (steps = 1) => {
    const current = data.value
    if (!current || busy.value) return
    busy.value = true
    error.value = null
    try {
      data.value = await api<SimData>(`/api/simulations/${current.id}/step`, {
        method: "POST",
        body: JSON.stringify({ steps }),
      })
    } catch (err) {
      error.value = (err as Error).message
      playing.value = false
    } finally {
      busy.value = false
    }
  }

  const attachPolicy = async () => {
    const current = data.value
    if (!current) return
    let parsed: unknown
    try {
      parsed = JSON.parse(policyText.value)
    } catch (err) {
      policyMessage.value = `Invalid JSON: ${(err as Error).message}`
      return
    }
    busy.value = true
    error.value = null
    try {
      data.value = await api<SimData>(`/api/simulations/${current.id}/policy`, {
        method: "POST",
        body: JSON.stringify({ policy: parsed }),
      })
      policyMessage.value = "External policy attached"
    } catch (err) {
      policyMessage.value = (err as Error).message
    } finally {
      busy.value = false
    }
  }

  const clearPolicy = async () => {
    const current = data.value
    if (!current) return
    busy.value = true
    error.value = null
    try {
      data.value = await api<SimData>(`/api/simulations/${current.id}/policy`, {
        method: "POST",
        body: JSON.stringify({ policy: null }),
      })
      policyMessage.value = "Built-in rules restored"
    } catch (err) {
      policyMessage.value = (err as Error).message
    } finally {
      busy.value = false
    }
  }

  useSignalEffect(() => {
    const target = kind.value
    void Promise.resolve().then(() => create(target))
  })

  useSignalEffect(() => {
    const target = kind.value
    if (isPolicyKind(target)) {
      policyText.value = JSON.stringify(POLICY_EXAMPLES[target], null, 2)
    }
    policyMessage.value = null
  })

  const act = async (payload: Record<string, unknown>) => {
    const current = data.value
    if (!current) return
    error.value = null
    try {
      data.value = await api<SimData>(`/api/simulations/${current.id}/action`, {
        method: "POST",
        body: JSON.stringify(payload),
      })
    } catch (err) {
      error.value = (err as Error).message
    }
  }

  useSignalEffect(() => {
    if (!playing.value) return
    const mult = speed.value
    const current = kind.value
    const delay = Math.max(16, Math.round((SIMS.find((sim) => sim.kind === current)?.baseDelay ?? 250) / mult))
    const timer = window.setInterval(() => {
      void step(1)
    }, delay)
    return () => window.clearInterval(timer)
  })

  const currentInfo = SIMS.find((sim) => sim.kind === kind.value) ?? SIMS[0]!

  return (
    <div class="view-stack sim-view">
      <section class="panel">
        <div class="panel-head">
          <div>
            <span class="eyebrow">mainstream simulation lab</span>
            <h3>{currentInfo.label}</h3>
            <p class="muted small">{currentInfo.blurb}</p>
          </div>
          <div class="filter-row">
            {data.value?.externalPolicy ? <span class="status-pill active">external policy</span> : null}
            <span class={`live-badge ${playing.value ? "on" : ""}`}>
              <i />
              {playing.value ? "live" : "paused"}
            </span>
            <button type="button" class="btn" disabled={busy.value || !data.value} onClick={() => void step(1)}>
              Step +1
            </button>
            <button type="button" class="btn" disabled={busy.value || !data.value} onClick={() => void step(10)}>
              Step +10
            </button>
            <button
              type="button"
              class="btn"
              disabled={!data.value}
              onClick={() => {
                playing.value = !playing.value
              }}
            >
              {playing.value ? "Pause" : "Play"}
            </button>
          </div>
        </div>
        <div class="sim-tabs">
          {SIMS.map((sim) => (
            <button
              key={sim.kind}
              type="button"
              class={`sim-tab ${kind.value === sim.kind ? "active" : ""}`}
              onClick={() => {
                if (kind.value === sim.kind) return
                kind.value = sim.kind
              }}
            >
              {sim.label}
            </button>
          ))}
        </div>
        <div class="control-row">
          <label class="control-field">
            <span class="eyebrow">seed</span>
            <input
              class="search-input"
              value={seed.value}
              onInput={(event) => {
                seed.value = (event.target as HTMLInputElement).value
              }}
            />
          </label>
          <label class="control-field">
            <span class="eyebrow">speed</span>
            <select
              class="preset-select"
              value={String(speed.value)}
              onChange={(event) => {
                speed.value = Number((event.target as HTMLSelectElement).value)
              }}
            >
              <option value="0.5">slow · 0.5×</option>
              <option value="1">watch · 1×</option>
              <option value="2">fast · 2×</option>
              <option value="4">turbo · 4×</option>
            </select>
          </label>
          <button
            type="button"
            class="btn"
            disabled={busy.value}
            onClick={() => void create(kind.value)}
          >
            Run seed
          </button>
          <button
            type="button"
            class="btn"
            disabled={busy.value}
            onClick={() => {
              seed.value = `sim-${Date.now().toString(36)}`
              void create(kind.value)
            }}
          >
            New seed
          </button>
          {error.value ? <span class="muted small down-text">{error.value}</span> : null}
        </div>
      </section>

      {isPolicyKind(kind.value) ? (
        <section class="panel">
          <div class="panel-head">
            <div>
              <span class="eyebrow">external policy playback</span>
              <h3>Attach external policy</h3>
            </div>
            <span class={`status-pill ${data.value?.externalPolicy ? "active" : "unscored"}`}>
              {data.value?.externalPolicy ? "external policy" : "built-in rules"}
            </span>
          </div>
          <p class="muted small">{POLICY_CONTRACTS[kind.value]}</p>
          <textarea
            class="sim-policy-input"
            rows={7}
            spellcheck={false}
            value={policyText.value}
            onInput={(event) => {
              policyText.value = (event.target as HTMLTextAreaElement).value
            }}
          />
          <div class="filter-row sim-policy-actions">
            <button type="button" class="btn" disabled={busy.value || !data.value} onClick={() => void attachPolicy()}>
              Attach policy
            </button>
            <button
              type="button"
              class="btn"
              disabled={busy.value || !data.value || !data.value.externalPolicy}
              onClick={() => void clearPolicy()}
            >
              Use built-in rules
            </button>
            <button
              type="button"
              class="btn"
              disabled={!data.value}
              onClick={() => {
                if (isPolicyKind(kind.value)) {
                  policyText.value = JSON.stringify(POLICY_EXAMPLES[kind.value], null, 2)
                }
              }}
            >
              Load example
            </button>
            {policyMessage.value ? <span class="muted small">{policyMessage.value}</span> : null}
          </div>
          <p class="muted small">
            JSON checkpoint: <code>{"{ type: 'linear', weights: { output: [feature...] } }"}</code> or an MLP{" "}
            <code>{"{ type: 'mlp', outputs: [...], layers: [{ w, b }] }"}</code>. Feature 0 is always bias 1.
          </p>
        </section>
      ) : null}

      {data.value ? (
        <SimStage data={data.value} onAction={(payload) => void act(payload)} />
      ) : (
        <section class="panel">
          <p class="muted small">Spinning up simulation…</p>
        </section>
      )}
    </div>
  )
}
