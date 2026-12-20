import type { ReactNode } from 'react'
import { AlertCircle, RefreshCw } from 'lucide-react'
import { cn, clamp, fmtSigned } from '@/lib/utils'
import type { SteamSignal, TeamRankingRow } from '@/lib/types'

export function StatusDot({
  tone = 'emerald',
  className,
}: {
  tone?: 'teal' | 'emerald' | 'amber' | 'rose' | 'blue' | 'muted'
  className?: string
}) {
  const toneClass = {
    teal: 'bg-teal-500',
    emerald: 'bg-emerald-500',
    amber: 'bg-amber-500',
    rose: 'bg-rose-500',
    blue: 'bg-accent',
    muted: 'bg-fg-muted',
  }[tone]
  return <span className={cn('inline-block h-1.5 w-1.5 shrink-0 rounded-full', toneClass, className)} />
}

export function TeamDot({
  color,
  size = 'sm',
  className,
}: {
  color?: string | null
  size?: 'xs' | 'sm' | 'md'
  className?: string
}) {
  const sizeClass = {
    xs: 'h-1.5 w-1.5',
    sm: 'h-2 w-2',
    md: 'h-2.5 w-2.5',
  }[size]

  return (
    <span
      className={cn(
        'inline-block shrink-0 rounded-full ring-1 ring-black/15 dark:ring-white/20',
        sizeClass,
        className,
      )}
      style={{ backgroundColor: color || '#68707e' }}
    />
  )
}

export function SegmentedPowerBar({
  netRating,
  isTopTier = false,
  ticks = 8,
}: {
  netRating: number
  isTopTier?: boolean
  ticks?: number
}) {
  // Map typical NBA AdjNet range [-11, +12] into 1..8 active segments
  const normalized = clamp((netRating + 11) / 23, 0, 1)
  const filled = Math.max(1, Math.round(normalized * ticks))

  return (
    <div
      className="inline-flex items-center gap-[2px] align-middle"
      aria-label={`Power index ${filled} of ${ticks}`}
      title={`AdjNet ${fmtSigned(netRating, 1)}`}
    >
      {Array.from({ length: ticks }, (_, idx) => {
        const active = idx < filled
        return (
          <span
            key={idx}
            className={cn(
              'h-3 w-[3px] rounded-[1px] transition-[background-color,opacity] duration-150',
              active
                ? isTopTier
                  ? 'bg-accent'
                  : 'bg-fg/70'
                : 'bg-fg/12',
            )}
          />
        )
      })}
    </div>
  )
}

export function ProbSplitBar({
  leftProb,
  leftColor,
  rightColor,
  markerProb,
  height = 'md',
  className,
}: {
  leftProb: number
  leftColor?: string
  rightColor?: string
  markerProb?: number | null
  height?: 'sm' | 'md' | 'lg'
  className?: string
}) {
  const pct = clamp(leftProb * 100, 1, 99)
  const markerPct = markerProb !== null && markerProb !== undefined ? clamp(markerProb * 100, 1, 99) : null
  const heightClass = {
    sm: 'h-1.5',
    md: 'h-2',
    lg: 'h-2.5',
  }[height]

  return (
    <div className={cn('relative w-full', className)}>
      <div className={cn('flex w-full overflow-hidden rounded-sm bg-elevated', heightClass)}>
        <div
          className="h-full transition-[width] duration-200"
          style={{
            width: `${pct}%`,
            backgroundColor: leftColor || 'var(--accent-blue)',
          }}
        />
        <div
          className="h-full flex-1 transition-[width] duration-200"
          style={{
            backgroundColor: rightColor || 'var(--border-strong)',
          }}
        />
      </div>
      {markerPct !== null && (
        <div
          className="pointer-events-none absolute -top-0.5 -bottom-0.5 w-[2px] -translate-x-1/2 bg-fg"
          style={{ left: `${markerPct}%` }}
          title={`Pre-game: ${markerPct.toFixed(1)}%`}
        />
      )}
    </div>
  )
}

export function SteamBadge({ steam }: { steam?: SteamSignal | null }) {
  if (!steam || steam.severity === 'none') return null

  const deltaLabel =
    steam.delta_pp !== null && steam.delta_pp !== undefined
      ? `${fmtSigned(steam.delta_pp, 1)}pp`
      : null

  if (steam.severity === 'critical') {
    return (
      <span className="inline-flex items-center gap-1 rounded-sm border border-rose-500/30 bg-rose-500/12 px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums text-rose-600 dark:text-rose-400">
        <StatusDot tone="rose" />
        STEAM {deltaLabel ?? 'CRIT'}
      </span>
    )
  }

  if (steam.severity === 'high') {
    return (
      <span className="inline-flex items-center gap-1 rounded-sm border border-amber-500/30 bg-amber-500/12 px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums text-amber-700 dark:text-amber-400">
        <StatusDot tone="amber" />
        STEAM {deltaLabel ?? 'HIGH'}
      </span>
    )
  }

  return (
    <span className="font-mono text-[11px] tabular-nums text-fg-muted">
      Kalshi {deltaLabel ?? 'watch'}
    </span>
  )
}

export function SegmentedControl<T extends string>({
  value,
  onChange,
  options,
  size = 'sm',
  className,
}: {
  value: T
  onChange: (next: T) => void
  options: Array<{ value: T; label: string }>
  size?: 'xs' | 'sm'
  className?: string
}) {
  return (
    <div
      className={cn(
        'inline-flex items-center rounded-md border border-hairline bg-elevated p-0.5',
        className,
      )}
      role="tablist"
    >
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={cn(
              'rounded-sm font-medium transition-[color,background-color,border-color] duration-150',
              size === 'xs' ? 'px-2 py-0.5 text-[11px]' : 'px-2.5 py-1 text-[12px]',
              active
                ? 'bg-surface text-fg ring-1 ring-hairline dark:bg-hover'
                : 'text-fg-secondary hover:text-fg',
            )}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}

export function TeamSelect({
  value,
  onChange,
  teams,
  label,
  excludeTeamId,
  className,
}: {
  value: string
  onChange: (teamId: string) => void
  teams: TeamRankingRow[]
  label?: string
  excludeTeamId?: string
  className?: string
}) {
  const sorted = [...teams].sort((a, b) => a.name.localeCompare(b.name))
  return (
    <div className={cn('flex flex-col gap-1', className)}>
      {label && (
        <label className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
          {label}
        </label>
      )}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="h-9 w-full rounded-md border border-hairline bg-elevated px-2.5 text-[13px] font-medium text-fg transition-[border-color,background-color] duration-150 hover:border-strong focus:border-accent focus:outline-none"
      >
        {sorted.map((t) => (
          <option key={t.team_id} value={t.team_id} disabled={t.team_id === excludeTeamId}>
            {t.abbr} — {t.name} ({t.wins}-{t.losses})
          </option>
        ))}
      </select>
    </div>
  )
}

export function InlineError({
  title = 'Unable to load data',
  message,
  onRetry,
}: {
  title?: string
  message?: string
  onRetry?: () => void
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-rose-500/25 bg-rose-500/[0.06] px-3.5 py-2.5 text-[13px]">
      <div className="flex items-center gap-2 text-rose-600 dark:text-rose-400">
        <AlertCircle className="h-4 w-4 shrink-0" />
        <span className="font-medium">{title}</span>
        {message && <span className="text-fg-secondary">— {message}</span>}
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-sm border border-hairline bg-surface px-2.5 py-1 text-[12px] font-medium text-fg transition-[background-color,border-color] duration-150 hover:bg-hover"
        >
          <RefreshCw className="h-3 w-3" />
          Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-hairline bg-surface px-6 py-10 text-center surface-inset">
      <p className="text-[14px] font-medium text-fg">{title}</p>
      {description && <p className="mt-1 max-w-md text-[12px] text-fg-secondary">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function SkeletonTableRows({ rows = 8, cols = 8 }: { rows?: number; cols?: number }) {
  return (
    <>
      {Array.from({ length: rows }, (_, r) => (
        <tr key={r} className="border-b border-hairline">
          {Array.from({ length: cols }, (_, c) => (
            <td key={c} className="px-3 py-2.5">
              <div
                className={cn(
                  'h-3.5 rounded-sm bg-elevated',
                  c === 1 ? 'w-32' : 'ml-auto w-12',
                )}
              />
            </td>
          ))}
        </tr>
      ))}
    </>
  )
}
