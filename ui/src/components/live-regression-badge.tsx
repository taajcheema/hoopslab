import type { LiveRegressionAlert } from '@/lib/types'
import { cn, fmtSigned } from '@/lib/utils'
import { StatusDot } from '@/components/ui'

type AlertTone = 'emerald' | 'amber' | 'neutral'

function resolveTierPresentation(tierRaw: string | undefined): {
  code: 'REGRESSION_BUY' | 'STRONG_LIVE_EDGE' | 'WATCH' | 'NONE'
  shortLabel: string
  tone: AlertTone
  dotTone: 'emerald' | 'amber' | 'blue'
} {
  const norm = (tierRaw ?? 'NONE').trim().toUpperCase()
  if (norm === 'REGRESSION_BUY') {
    return {
      code: 'REGRESSION_BUY',
      shortLabel: 'REGRESSION BUY',
      tone: 'emerald',
      dotTone: 'emerald',
    }
  }
  if (norm === 'STRONG_LIVE_EDGE') {
    return {
      code: 'STRONG_LIVE_EDGE',
      shortLabel: 'STRONG LIVE EDGE',
      tone: 'amber',
      dotTone: 'amber',
    }
  }
  if (norm === 'WATCH') {
    return {
      code: 'WATCH',
      shortLabel: 'WATCH',
      tone: 'neutral',
      dotTone: 'blue',
    }
  }
  return {
    code: 'NONE',
    shortLabel: 'NONE',
    tone: 'neutral',
    dotTone: 'blue',
  }
}

function fmtEdgePp(val: number | null | undefined): string | null {
  if (typeof val !== 'number' || Number.isNaN(val)) return null
  const abs = Math.abs(val)
  const pp = abs > 0 && abs < 1 ? val * 100 : val
  return `${pp >= 0 ? '+' : ''}${Math.abs(pp).toFixed(1)}pp`
}

export function isActiveRegressionAlert(alert?: LiveRegressionAlert | null): boolean {
  if (!alert?.tier) return false
  return resolveTierPresentation(alert.tier).code !== 'NONE'
}

export function LiveRegressionBadge({
  alert,
  variant = 'compact',
  className,
}: {
  alert?: LiveRegressionAlert | null
  variant?: 'compact' | 'panel'
  className?: string
}) {
  if (!alert || !alert.tier) return null
  const meta = resolveTierPresentation(alert.tier)
  if (meta.code === 'NONE') return null

  const edgeText = fmtEdgePp(alert.edge_pp)
  const ootEdgeText =
    typeof alert.expected_oot_edge_pp === 'number' && !Number.isNaN(alert.expected_oot_edge_pp)
      ? `${fmtSigned(alert.expected_oot_edge_pp, 1, 'pp')} OOT`
      : null

  const pillToneClass: Record<AlertTone, string> = {
    emerald:
      'border-emerald-500/40 bg-emerald-500/14 text-emerald-700 dark:border-emerald-400/40 dark:bg-emerald-500/15 dark:text-emerald-300',
    amber:
      'border-amber-500/40 bg-amber-500/12 text-amber-800 dark:border-amber-400/35 dark:bg-amber-500/14 dark:text-amber-300',
    neutral: 'border-hairline bg-elevated text-fg-secondary',
  }

  const panelToneClass: Record<AlertTone, string> = {
    emerald:
      'border-emerald-500/35 bg-emerald-500/[0.08] text-fg',
    amber:
      'border-amber-500/35 bg-amber-500/[0.07] text-fg',
    neutral: 'border-hairline bg-elevated/60 text-fg',
  }

  if (variant === 'compact') {
    const titleParts = [
      alert.label || meta.shortLabel,
      alert.edge_team ? `Side: ${alert.edge_team}` : null,
      edgeText ? `Edge: ${edgeText}` : null,
      ootEdgeText,
      alert.reason || null,
    ].filter(Boolean)

    return (
      <span
        title={titleParts.join(' · ')}
        className={cn(
          'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide tabular-nums',
          pillToneClass[meta.tone],
          className,
        )}
      >
        <StatusDot tone={meta.dotTone} />
        <span>{meta.shortLabel}</span>
        {edgeText && <span>{edgeText}</span>}
      </span>
    )
  }

  const tags: string[] = []
  if (alert.is_trailing_fav) tags.push('Trailing Fav')
  if (alert.opp_hot_shooting) tags.push('Opp Hot 3P/xEFG')
  if (alert.edge_side && !alert.edge_team) tags.push(`${alert.edge_side.toUpperCase()} Side`)

  return (
    <div
      role="status"
      className={cn(
        'rounded-md border px-3 py-2 font-mono text-[11px] tabular-nums',
        panelToneClass[meta.tone],
        className,
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={cn(
              'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide',
              pillToneClass[meta.tone],
            )}
          >
            <StatusDot tone={meta.dotTone} />
            <span>{meta.shortLabel}</span>
            {edgeText && <span>{edgeText}</span>}
          </span>
          {alert.edge_team && (
            <span className="font-semibold text-fg">
              Buy {alert.edge_team.toUpperCase()}
            </span>
          )}
          {!alert.edge_team && alert.edge_side && (
            <span className="font-semibold text-fg">
              Buy {alert.edge_side.toUpperCase()}
            </span>
          )}
        </div>

        {ootEdgeText && (
          <span
            className={cn(
              'text-[10px] font-medium',
              meta.tone === 'emerald'
                ? 'text-emerald-700 dark:text-emerald-300'
                : meta.tone === 'amber'
                  ? 'text-amber-800 dark:text-amber-300'
                  : 'text-fg-secondary',
            )}
          >
            {ootEdgeText}
          </span>
        )}
      </div>

      {(alert.reason || tags.length > 0) && (
        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px] text-fg-secondary">
          <span className="font-sans text-[11px] text-fg-secondary">
            {alert.reason || alert.label || 'Q1–Q3 live mean-reversion edge vs Brownian baseline'}
          </span>
          {tags.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              {tags.map((t) => (
                <span
                  key={t}
                  className="rounded-sm border border-hairline bg-surface px-1.5 py-0.5 text-[9.5px] text-fg-muted"
                >
                  {t}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
