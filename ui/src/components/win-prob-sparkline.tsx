import { Lock } from 'lucide-react'
import { clamp, cn, fmtPct, fmtSigned } from '@/lib/utils'

export interface WinProbSample {
  probHome: number
  clock: string
  period: number
  ts: number
}

export function WinProbSparkline({
  samples,
  pregameProbHome,
  currentProbHome,
  homeAbbr,
  awayAbbr,
  pretipLocked,
  state,
}: {
  samples?: WinProbSample[]
  pregameProbHome: number
  currentProbHome: number
  homeAbbr: string
  awayAbbr: string
  pretipLocked?: boolean
  state: 'pre' | 'in' | 'post'
}) {
  const preProb = clamp(pregameProbHome, 0.01, 0.99)
  const curProb = clamp(currentProbHome, 0.01, 0.99)

  const series: number[] = [preProb]
  if (samples && samples.length > 0) {
    for (const pt of samples) {
      series.push(clamp(pt.probHome, 0.01, 0.99))
    }
  }
  const lastVal = series[series.length - 1]
  if (series.length === 1 || Math.abs(lastVal - curProb) >= 0.0005) {
    series.push(curProb)
  }

  const width = 240
  const height = 40
  const padX = 5
  const padY = 5
  const innerW = width - padX * 2
  const innerH = height - padY * 2

  const yFor = (p: number) => padY + (1 - clamp(p, 0, 1)) * innerH
  const stepX = series.length > 1 ? innerW / (series.length - 1) : innerW

  const coords = series.map((p, idx) => ({
    x: padX + idx * stepX,
    y: yFor(p),
  }))

  const polylinePoints = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ')
  const anchorY = yFor(preProb)
  const midY = yFor(0.5)
  const lastCoord = coords[coords.length - 1]
  const deltaPp = (curProb - preProb) * 100

  return (
    <div className="mt-2 rounded-md border border-hairline bg-elevated/35 px-2.5 py-2">
      <div className="mb-1 flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums">
        <div className="flex items-center gap-1.5 text-fg-muted">
          <span>Pre-Tip {homeAbbr} {fmtPct(preProb, 0)}</span>
          {pretipLocked && (
            <span className="inline-flex items-center gap-0.5 text-emerald-600 dark:text-emerald-400">
              <Lock className="h-2.5 w-2.5" />
              <span>locked</span>
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {samples && samples.length > 1 && (
            <span className="text-fg-muted">{samples.length} polls</span>
          )}
          <span
            className={cn(
              'font-medium',
              state === 'pre'
                ? 'text-fg-muted'
                : deltaPp >= 3
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : deltaPp <= -3
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-fg-secondary',
            )}
          >
            {homeAbbr} {fmtSigned(deltaPp, 1, 'pp')}
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-10 w-full overflow-visible"
        role="img"
        aria-label={`${homeAbbr} vs ${awayAbbr} win probability trajectory from ${fmtPct(preProb, 0)} pre-tip to ${fmtPct(curProb, 1)}`}
      >
        {/* 50% neutral reference hairline */}
        <line
          x1={padX}
          y1={midY}
          x2={width - padX}
          y2={midY}
          stroke="var(--border-strong)"
          strokeWidth="1"
          strokeDasharray="2 3"
        />

        {/* Pre-tip anchor horizontal guide */}
        <line
          x1={padX}
          y1={anchorY}
          x2={width - padX}
          y2={anchorY}
          stroke="var(--fg-muted)"
          strokeOpacity="0.35"
          strokeWidth="1"
          strokeDasharray="1 2"
        />

        {/* Win probability trajectory hairline */}
        <polyline
          fill="none"
          stroke="var(--accent-blue)"
          strokeWidth="1.5"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={polylinePoints}
        />

        {/* Pre-tip anchor hollow marker */}
        <circle
          cx={coords[0].x}
          cy={coords[0].y}
          r="2.6"
          fill="var(--bg-surface)"
          stroke="var(--fg-secondary)"
          strokeWidth="1.4"
        />

        {/* Current live probability dot */}
        <circle
          cx={lastCoord.x}
          cy={lastCoord.y}
          r="2.8"
          fill="var(--accent-blue)"
        />
      </svg>

      <div className="mt-0.5 flex items-center justify-between font-mono text-[9px] text-fg-muted">
        <span>100% {homeAbbr} (top) · 0% ({awayAbbr})</span>
        <span className="tabular-nums">
          Live {homeAbbr} {fmtPct(curProb, 1)}
        </span>
      </div>
    </div>
  )
}
