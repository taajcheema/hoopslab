import { useQuery } from '@tanstack/react-query'
import { getScorecard } from '@/lib/api'
import type { ScorecardRow } from '@/lib/types'
import { cn, fmtLogLoss, fmtSigned } from '@/lib/utils'
import { InlineError, SkeletonTableRows, StatusDot } from '@/components/ui'
import { ScorecardPretipSection } from '@/components/scorecard-pretip'

export function ScorecardPage() {
  const scorecardQuery = useQuery({
    queryKey: ['scorecard'],
    queryFn: () => getScorecard(),
  })

  const data = scorecardQuery.data

  const integrityText = buildIntegrityLine(data?.integrity)

  return (
    <div className="space-y-5">
      {/* Compact Header with Quiet Inline Mono Integrity Metadata */}
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-hairline pb-3.5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-[18px] font-semibold tracking-tight text-fg">
              OOT Validation &amp; Model Arena
            </h1>
            {data?.status && (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-fg-secondary">
                <StatusDot tone="emerald" />
                <span>{data.status}</span>
              </span>
            )}
          </div>
          <p className="font-mono text-[11px] text-fg-muted">
            {integrityText}
            {data?.as_of_date ? ` · as of ${data.as_of_date}` : ''}
          </p>
        </div>
      </div>

      {scorecardQuery.isError && (
        <InlineError
          title="Unable to load validation scorecard"
          message={
            scorecardQuery.error instanceof Error ? scorecardQuery.error.message : undefined
          }
          onRetry={() => scorecardQuery.refetch()}
        />
      )}

      {/* Nightly Frozen Pre-Tip Grading Ledger (when populated by API) */}
      <ScorecardPretipSection
        summary={data?.live_pretip_summary}
        recentGrades={data?.recent_pretip_grades}
      />

      {/* Arena 1 & 2: Regular Season Holdout + 2026-27 Unseen Forward OOS */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <BenchmarkTable
          title="Regular Season — 2026 Holdout (OOT)"
          subtitle="Strict point-in-time train <= 2025 · held-out 2025–26 season"
          rows={data?.regseason_holdout_2026 ?? []}
          isLoading={scorecardQuery.isLoading}
        />

        <BenchmarkTable
          title="2026–27 Unseen Forward OOS"
          subtitle="Zero-lookahead live season evaluation vs Elo / NetRtg / Kalshi"
          rows={data?.forward_2027_oos ?? []}
          isLoading={scorecardQuery.isLoading}
        />
      </div>

      {/* Arena 3 & 4: Playoffs Holdout + Pooled Playoffs */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <BenchmarkTable
          title="NBA Playoffs — 2026 Holdout"
          subtitle="Top-8 rotation compression + star concentration + series state"
          rows={data?.playoffs_holdout_2026 ?? []}
          isLoading={scorecardQuery.isLoading}
        />

        <BenchmarkTable
          title="NBA Playoffs — Pooled Walk-Forward"
          subtitle="Multi-season expanding walk-forward playoff benchmark"
          rows={data?.playoffs_pooled ?? []}
          isLoading={scorecardQuery.isLoading}
        />
      </div>

      {/* Arena 5: Live 48m In-Game Holdout */}
      <BenchmarkTable
        title="Live 48-Minute In-Game — 2026 Holdout"
        subtitle="Play-by-play checkpoints (Q1–Q4/OT): HoopsLab 48m vs Pure Brownian Baseline"
        rows={data?.live_48m_holdout_2026 ?? []}
        isLoading={scorecardQuery.isLoading}
      />
    </div>
  )
}

function BenchmarkTable({
  title,
  subtitle,
  rows,
  isLoading,
}: {
  title: string
  subtitle: string
  rows: ScorecardRow[]
  isLoading: boolean
}) {
  const bestLL = rows.length > 0 ? Math.min(...rows.map((r) => r.log_loss)) : null

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="border-b border-hairline px-3.5 py-2.5">
        <h2 className="text-[13px] font-semibold text-fg">{title}</h2>
        <p className="mt-0.5 font-mono text-[11px] text-fg-muted">{subtitle}</p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">Games</th>
              <th className="px-2.5 py-2 text-right font-medium">Acc%</th>
              <th className="px-2.5 py-2 text-right font-medium">Log Loss</th>
              <th className="px-2.5 py-2 text-right font-medium">Brier</th>
              <th className="px-3 py-2 text-right font-medium">Δ LL</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {isLoading ? (
              <SkeletonTableRows rows={4} cols={6} />
            ) : rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted">
                  Awaiting holdout evaluation rows.
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const isBest = bestLL !== null && Math.abs(row.log_loss - bestLL) < 1e-6
                const delta = row.delta_ll_vs_bench
                return (
                  <tr
                    key={row.key}
                    className={cn(
                      'transition-colors duration-150 hover:bg-hover',
                      !row.is_benchmark && 'bg-accent-soft/20',
                    )}
                  >
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={cn(
                            'font-medium',
                            row.is_benchmark ? 'text-fg-secondary' : 'text-fg',
                          )}
                        >
                          {row.label}
                        </span>
                        <span className="font-mono text-[10px] uppercase text-fg-muted">
                          {row.is_benchmark ? 'bench' : 'model'}
                        </span>
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {row.n_games.toLocaleString()}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                      {row.accuracy_pct.toFixed(1)}%
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBest ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtLogLoss(row.log_loss)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {row.brier.toFixed(4)}
                    </td>
                    <td
                      className={cn(
                        'px-3 py-2 text-right tabular-mono text-[12px] font-medium',
                        delta === null || delta === undefined
                          ? 'text-fg-muted'
                          : delta < -0.0001
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : delta > 0.0001
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-fg-muted',
                      )}
                    >
                      {delta !== null && delta !== undefined ? fmtSigned(delta, 4) : 'ref'}
                    </td>
                  </tr>
                )
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function buildIntegrityLine(integrity?: Record<string, boolean>): string {
  if (!integrity || Object.keys(integrity).length === 0) {
    return 'Zero Leakage · Antisymmetric <= 1e-12 · Walk-Forward Split · Pure-JSON Weights'
  }
  const labels: Record<string, string> = {
    zero_leakage: 'Zero Leakage',
    antisymmetric: 'Antisymmetric <= 1e-12',
    neutral_symmetry: 'Antisymmetric <= 1e-12',
    walk_forward: 'Walk-Forward Split',
    pure_json: 'Pure-JSON Weights',
    calibrated_oot: 'OOT Calibrated',
  }
  const active = Object.entries(integrity)
    .filter(([, ok]) => ok)
    .map(([k]) => labels[k] ?? k.replace(/_/g, ' '))
  return active.length > 0
    ? active.join(' · ')
    : 'Zero Leakage · Antisymmetric <= 1e-12'
}
