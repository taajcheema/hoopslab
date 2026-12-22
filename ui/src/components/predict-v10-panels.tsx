import { useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import type { PropsOracle, QsqProfile, SlateGameRow, TotalsPrediction } from '@/lib/types'
import { cn, fmtPct, fmtSigned } from '@/lib/utils'
import { ProbSplitBar, StatusDot } from '@/components/ui'

export const REGSEASON_VERSION_OPTIONS = [
  { id: 'v10', label: 'v10' },
  { id: 'v10_market', label: 'v10 Shock Mkt' },
  { id: 'v8', label: 'v8' },
  { id: 'v8_market', label: 'v8 Mkt' },
  { id: 'v7', label: 'v7' },
  { id: 'v7_market', label: 'v7 Mkt' },
  { id: 'v6', label: 'v6' },
  { id: 'v6_market', label: 'v6 Mkt' },
  { id: 'v5', label: 'v5' },
  { id: 'v4', label: 'v4' },
  { id: 'v3', label: 'v3' },
  { id: 'v2', label: 'v2' },
  { id: 'v1', label: 'v1' },
] as const

export const PLAYOFF_VERSION_OPTIONS = [
  { id: 'playoffs_v5', label: 'Playoffs v5' },
  { id: 'playoffs_v4', label: 'Playoffs v4' },
  { id: 'playoffs_v3', label: 'Playoffs v3' },
  { id: 'playoffs_v2', label: 'Playoffs v2' },
  { id: 'playoffs_v1', label: 'Playoffs v1' },
] as const

function isNum(v: number | null | undefined): v is number {
  return typeof v === 'number' && !Number.isNaN(v)
}

function fmtOuPickTone(pick: string): string {
  const up = pick.trim().toUpperCase()
  if (up === 'OVER') {
    return 'border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-400'
  }
  if (up === 'UNDER') {
    return 'border-accent/40 bg-accent-soft text-accent'
  }
  return 'border-hairline bg-elevated text-fg-secondary'
}

export function TotalsOverUnderCard({
  totals,
  awayAbbr,
  homeAbbr,
}: {
  totals?: TotalsPrediction | null
  awayAbbr: string
  homeAbbr: string
}) {
  if (!totals || !isNum(totals.predicted_total)) return null

  const marketOu = isNum(totals.market_ou)
    ? totals.market_ou
    : isNum(totals.dk_over_under)
      ? totals.dk_over_under
      : null
  const openOu = isNum(totals.open_ou) ? totals.open_ou : null
  const hybridTotal = isNum(totals.market_hybrid_total) ? totals.market_hybrid_total : null
  const overProb = isNum(totals.over_prob) ? totals.over_prob : null
  const underProb =
    isNum(totals.under_prob)
      ? totals.under_prob
      : overProb !== null
        ? 1 - overProb
        : null
  const edgePts =
    isNum(totals.edge_vs_market)
      ? totals.edge_vs_market
      : marketOu !== null
        ? totals.predicted_total - marketOu
        : null
  const pick = (totals.ou_pick ?? 'PASS').toString().trim().toUpperCase()
  const tier = totals.ou_tier ? totals.ou_tier.toString().trim() : null
  const refResid = isNum(totals.ref_crew_fta_resid) ? totals.ref_crew_fta_resid : null

  const ouMoveMoved = openOu !== null && marketOu !== null && Math.abs(marketOu - openOu) >= 0.25

  return (
    <section
      aria-label="Over/Under totals projection"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-[13px] font-semibold text-fg">
            Over / Under Game Totals ({awayAbbr} @ {homeAbbr})
          </h2>
          <span
            className={cn(
              'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide',
              fmtOuPickTone(pick),
            )}
          >
            {pick === 'OVER' && <StatusDot tone="emerald" />}
            {pick === 'UNDER' && <StatusDot tone="blue" />}
            <span>{pick}</span>
          </span>
          {tier && tier.toUpperCase() !== 'PASS' && tier.toUpperCase() !== 'NONE' && (
            <span className="rounded-sm border border-hairline bg-elevated px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-secondary">
              {tier}
            </span>
          )}
        </div>

        <span className="font-mono text-[11px] text-fg-muted">
          {totals.model_version ?? 'totals_v1'} · O/D-RAPM + Pace + Ref Whistle
        </span>
      </div>

      <div className="grid grid-cols-2 divide-y divide-hairline sm:grid-cols-4 sm:divide-x sm:divide-y-0">
        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Model Total ± σ
          </div>
          <div className="mt-0.5 flex items-baseline gap-1.5 tabular-mono">
            <span className="text-[18px] font-semibold text-fg">
              {totals.predicted_total.toFixed(1)}
            </span>
            {isNum(totals.sigma_total) && (
              <span className="text-[11px] text-fg-muted">±{totals.sigma_total.toFixed(1)}</span>
            )}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            Pure fundamental pace/ORAPM
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            DK O/U Market
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-fg">
            {ouMoveMoved && openOu !== null && marketOu !== null
              ? `${openOu.toFixed(1)} → ${marketOu.toFixed(1)}`
              : marketOu !== null
                ? marketOu.toFixed(1)
                : openOu !== null
                  ? `${openOu.toFixed(1)} (open)`
                  : 'No live O/U'}
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-secondary">
            {hybridTotal !== null ? `Hybrid ${hybridTotal.toFixed(1)}` : 'Awaiting closing line'}
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Over / Under Prob
          </div>
          <div className="mt-0.5 flex items-baseline gap-2 tabular-mono text-[14px] font-semibold">
            {overProb !== null && underProb !== null ? (
              <>
                <span className={overProb >= 0.5 ? 'text-emerald-600 dark:text-emerald-400' : 'text-fg-secondary'}>
                  O {fmtPct(overProb, 1)}
                </span>
                <span className="text-fg-muted">/</span>
                <span className={underProb > 0.5 ? 'text-accent' : 'text-fg-secondary'}>
                  U {fmtPct(underProb, 1)}
                </span>
              </>
            ) : (
              <span className="text-fg-muted">—</span>
            )}
          </div>
          <div
            className={cn(
              'mt-0.5 font-mono text-[10px] tabular-nums',
              edgePts !== null && Math.abs(edgePts) >= 3
                ? 'font-medium text-emerald-600 dark:text-emerald-400'
                : 'text-fg-muted',
            )}
          >
            {edgePts !== null ? `Edge ${fmtSigned(edgePts, 1, ' pts')} vs Mkt` : 'No market delta'}
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Ref Crew Whistle
          </div>
          <div
            className={cn(
              'mt-0.5 tabular-mono text-[15px] font-semibold',
              refResid !== null && refResid >= 0.6
                ? 'text-emerald-600 dark:text-emerald-400'
                : refResid !== null && refResid <= -0.6
                  ? 'text-accent'
                  : 'text-fg',
            )}
          >
            {refResid !== null ? fmtSigned(refResid, 2, ' FTA') : '—'}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            {refResid !== null
              ? Math.abs(refResid) < 0.25
                ? 'Neutral whistle crew'
                : refResid > 0
                  ? 'High-foul Over crew'
                  : 'Let-play Under crew'
              : 'Crew TBD pre-tip'}
          </div>
        </div>
      </div>

      {overProb !== null && underProb !== null && (
        <div className="border-t border-hairline bg-elevated/30 px-4 py-2">
          <ProbSplitBar
            leftProb={overProb}
            leftColor={overProb >= 0.5 ? '#10b981' : 'var(--border-strong)'}
            rightColor={underProb > 0.5 ? 'var(--accent-blue)' : 'var(--border-strong)'}
            markerProb={0.5}
            height="sm"
          />
          <div className="mt-1 flex items-center justify-between font-mono text-[10px] tabular-nums text-fg-muted">
            <span>OVER {fmtPct(overProb, 1)}</span>
            {marketOu !== null && <span>Line {marketOu.toFixed(1)}</span>}
            <span>UNDER {fmtPct(underProb, 1)}</span>
          </div>
        </div>
      )}
    </section>
  )
}

export function PropsOraclePanel({
  oracle,
  awayAbbr,
  homeAbbr,
}: {
  oracle?: PropsOracle | null
  awayAbbr: string
  homeAbbr: string
}) {
  const [showBumps, setShowBumps] = useState(false)

  if (!oracle) return null

  const scratches = Array.isArray(oracle.soft_scratches) ? oracle.soft_scratches : []
  const restrictions = Array.isArray(oracle.minutes_restrictions) ? oracle.minutes_restrictions : []
  const bumps = Array.isArray(oracle.usage_bumps) ? oracle.usage_bumps : []
  const alertCount = scratches.length + restrictions.length
  const hasAnySignal =
    alertCount > 0 ||
    bumps.length > 0 ||
    (oracle.available && isNum(oracle.props_count) && oracle.props_count > 0)

  if (!hasAnySignal) return null

  const parAdj = isNum(oracle.props_par_adjustment_pts) ? oracle.props_par_adjustment_pts : null
  const totalSig = isNum(oracle.props_implied_total_signal)
    ? oracle.props_implied_total_signal
    : null

  return (
    <section
      aria-label="Live DraftKings player props oracle"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <StatusDot tone={scratches.length > 0 ? 'rose' : restrictions.length > 0 ? 'amber' : 'emerald'} />
          <h2 className="text-[13px] font-semibold text-fg">
            Live DraftKings Player-Props Oracle ({awayAbbr} @ {homeAbbr})
          </h2>
          {isNum(oracle.props_count) && oracle.props_count > 0 && (
            <span className="font-mono text-[11px] tabular-nums text-fg-muted">
              {oracle.props_count} props tracked
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
          {parAdj !== null && (
            <span
              className={cn(
                'font-medium',
                parAdj > 0.1
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : parAdj < -0.1
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-fg-secondary',
              )}
              title="Net Home minus Away PAR adjustment implied by DraftKings player props"
            >
              Props PAR ({homeAbbr}): {fmtSigned(parAdj, 2, ' pts')}
            </span>
          )}
          {totalSig !== null && Math.abs(totalSig) >= 0.05 && (
            <span className="text-fg-secondary">
              Implied Total Δ {fmtSigned(totalSig, 1)}
            </span>
          )}
        </div>
      </div>

      {alertCount === 0 ? (
        <div className="px-3.5 py-2.5 font-mono text-[11px] text-fg-secondary">
          No soft scratches or minutes restrictions detected across posted DraftKings props.
        </div>
      ) : (
        <div className="divide-y divide-hairline">
          {scratches.map((item, idx) => {
            const teamTag = item.team_id ? item.team_id.toUpperCase() : ''
            const teammates = isNum(item.team_posted_pts_props) ? item.team_posted_pts_props : null
            return (
              <div
                key={`scratch-${item.player_id ?? item.name}-${idx}`}
                className="flex flex-wrap items-center justify-between gap-2 bg-rose-500/[0.04] px-3.5 py-2 font-mono text-[11px] tabular-nums"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 rounded-sm border border-rose-500/35 bg-rose-500/12 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-rose-600 dark:text-rose-400">
                    <StatusDot tone="rose" />
                    SOFT SCRATCH
                  </span>
                  <span className="font-sans text-[12.5px] font-semibold text-fg">
                    {item.name}
                  </span>
                  {teamTag && <span className="text-[10px] text-fg-muted">{teamTag}</span>}
                  <span className="text-fg-secondary">
                    · 0 props{teammates !== null ? ` vs ${teammates} teammates` : ''}
                  </span>
                </div>

                <div className="flex items-center gap-3 text-[11px]">
                  {isNum(item.season_mpg) && (
                    <span className="text-fg-muted">{item.season_mpg.toFixed(1)}m avg</span>
                  )}
                  {isNum(item.soft_scratch_par_delta) && (
                    <span className="font-medium text-rose-600 dark:text-rose-400">
                      {fmtSigned(item.soft_scratch_par_delta, 2, ' PAR')}
                    </span>
                  )}
                </div>
              </div>
            )
          })}

          {restrictions.map((item, idx) => {
            const teamTag = item.team_id ? item.team_id.toUpperCase() : ''
            const ratioPct = isNum(item.minutes_ratio) ? Math.round(item.minutes_ratio * 100) : null
            return (
              <div
                key={`cap-${item.player_id ?? item.name}-${idx}`}
                className="flex flex-wrap items-center justify-between gap-2 bg-amber-500/[0.04] px-3.5 py-2 font-mono text-[11px] tabular-nums"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 rounded-sm border border-amber-500/35 bg-amber-500/12 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-800 dark:text-amber-300">
                    <StatusDot tone="amber" />
                    MINUTES CAP
                  </span>
                  <span className="font-sans text-[12.5px] font-semibold text-fg">
                    {item.name}
                  </span>
                  {teamTag && <span className="text-[10px] text-fg-muted">{teamTag}</span>}
                  <span className="text-fg-secondary">
                    ·{' '}
                    {isNum(item.implied_minutes) ? `${item.implied_minutes.toFixed(1)}m implied` : 'Restricted'}
                    {isNum(item.season_mpg) ? ` vs ${item.season_mpg.toFixed(1)}m` : ''}
                    {ratioPct !== null ? ` (${ratioPct}%)` : ''}
                  </span>
                </div>

                <div className="flex items-center gap-3 text-[11px]">
                  {isNum(item.prop_pts) && (
                    <span className="text-fg-muted">PTS {item.prop_pts.toFixed(1)}</span>
                  )}
                  {isNum(item.minutes_par_delta) && (
                    <span className="font-medium text-amber-700 dark:text-amber-400">
                      {fmtSigned(item.minutes_par_delta, 2, ' PAR')}
                    </span>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {bumps.length > 0 && (
        <div className="border-t border-hairline">
          <button
            type="button"
            onClick={() => setShowBumps((v) => !v)}
            className="flex w-full items-center justify-between bg-elevated/30 px-3.5 py-1.5 text-left font-mono text-[11px] text-fg-secondary transition-colors duration-150 hover:bg-hover hover:text-fg"
          >
            <span className="inline-flex items-center gap-1.5">
              {showBumps ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
              <span>Usage Bumps ({bumps.length})</span>
              <span className="hidden text-fg-muted sm:inline">
                · Role players priced above season minutes
              </span>
            </span>
            <span className="text-[10px] uppercase tracking-wider text-fg-muted">
              {showBumps ? 'Hide' : 'Show'}
            </span>
          </button>

          {showBumps && (
            <div className="divide-y divide-hairline border-t border-hairline">
              {bumps.slice(0, 8).map((item, idx) => (
                <div
                  key={`bump-${item.player_id ?? item.name}-${idx}`}
                  className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-1.5 font-mono text-[11px] tabular-nums"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-sm border border-accent/35 bg-accent-soft px-1.5 py-0.5 text-[9.5px] font-medium uppercase tracking-wide text-accent">
                      USAGE BUMP
                    </span>
                    <span className="font-sans text-[12px] font-medium text-fg">{item.name}</span>
                    {item.team_id && (
                      <span className="text-[10px] text-fg-muted">{item.team_id.toUpperCase()}</span>
                    )}
                    <span className="text-fg-secondary">
                      {isNum(item.implied_minutes) ? `${item.implied_minutes.toFixed(1)}m implied` : ''}
                      {isNum(item.season_mpg) ? ` vs ${item.season_mpg.toFixed(1)}m` : ''}
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5 text-[10.5px] text-fg-muted">
                    {isNum(item.prop_pts) && <span>PTS {item.prop_pts.toFixed(1)}</span>}
                    {isNum(item.minutes_ratio) && (
                      <span className="text-emerald-600 dark:text-emerald-400">
                        {Math.round(item.minutes_ratio * 100)}%
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  )
}

export function QsqShotCreationCard({
  profile,
  awayAbbr,
  homeAbbr,
}: {
  profile?: QsqProfile | null
  awayAbbr: string
  homeAbbr: string
}) {
  if (!profile) return null
  const hasCore =
    isNum(profile.home_qsq_off_pps) ||
    isNum(profile.away_qsq_off_pps) ||
    isNum(profile.home_qsq_net) ||
    isNum(profile.away_qsq_net) ||
    isNum(profile.qsq_rim_collision) ||
    isNum(profile.home_return_circadian_net)

  if (!hasCore) return null

  const offDiff =
    isNum(profile.home_qsq_off_pps) && isNum(profile.away_qsq_off_pps)
      ? profile.home_qsq_off_pps - profile.away_qsq_off_pps
      : null
  const defDiff =
    isNum(profile.home_qsq_def_pps) && isNum(profile.away_qsq_def_pps)
      ? profile.away_qsq_def_pps - profile.home_qsq_def_pps
      : null
  const netDiff =
    isNum(profile.home_qsq_net) && isNum(profile.away_qsq_net)
      ? profile.home_qsq_net - profile.away_qsq_net
      : null

  return (
    <section
      aria-label="2nd-Gen qSQ Shot-Creation Profile"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            2nd-Gen qSQ Shot-Creation &amp; Circadian Edge
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            12-archetype × 4-context hierarchical expected PPS · 2.5M shots (-103.6 bps vs spatial-only)
          </p>
        </div>
        {profile.source && (
          <span className="font-mono text-[10.5px] text-fg-muted">{profile.source}</span>
        )}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-4 py-2 font-medium">qSQ Metric (PPS)</th>
              <th className="px-3 py-2 text-right font-medium">{awayAbbr} (Away)</th>
              <th className="px-3 py-2 text-right font-medium">{homeAbbr} (Home)</th>
              <th className="px-4 py-2 text-right font-medium">Edge ({homeAbbr})</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline font-mono text-[12px] tabular-nums">
            <tr className="transition-colors duration-150 hover:bg-hover">
              <td className="px-4 py-2 font-sans text-[12.5px] font-medium text-fg">
                qSQ Off PPS
              </td>
              <td className="px-3 py-2 text-right text-fg-secondary">
                {isNum(profile.away_qsq_off_pps) ? profile.away_qsq_off_pps.toFixed(3) : '—'}
              </td>
              <td className="px-3 py-2 text-right text-fg">
                {isNum(profile.home_qsq_off_pps) ? profile.home_qsq_off_pps.toFixed(3) : '—'}
              </td>
              <td
                className={cn(
                  'px-4 py-2 text-right font-medium',
                  offDiff !== null && offDiff > 0.002
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : offDiff !== null && offDiff < -0.002
                      ? 'text-rose-600 dark:text-rose-400'
                      : 'text-fg-secondary',
                )}
              >
                {offDiff !== null ? fmtSigned(offDiff, 3) : '—'}
              </td>
            </tr>
            <tr className="transition-colors duration-150 hover:bg-hover">
              <td className="px-4 py-2 font-sans text-[12.5px] font-medium text-fg">
                qSQ Def PPS <span className="font-mono text-[10px] text-fg-muted">(lower better)</span>
              </td>
              <td className="px-3 py-2 text-right text-fg-secondary">
                {isNum(profile.away_qsq_def_pps) ? profile.away_qsq_def_pps.toFixed(3) : '—'}
              </td>
              <td className="px-3 py-2 text-right text-fg">
                {isNum(profile.home_qsq_def_pps) ? profile.home_qsq_def_pps.toFixed(3) : '—'}
              </td>
              <td
                className={cn(
                  'px-4 py-2 text-right font-medium',
                  defDiff !== null && defDiff > 0.002
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : defDiff !== null && defDiff < -0.002
                      ? 'text-rose-600 dark:text-rose-400'
                      : 'text-fg-secondary',
                )}
              >
                {defDiff !== null ? fmtSigned(defDiff, 3) : '—'}
              </td>
            </tr>
            <tr className="transition-colors duration-150 hover:bg-hover">
              <td className="px-4 py-2 font-sans text-[12.5px] font-medium text-fg">
                qSQ Net PPS
              </td>
              <td className="px-3 py-2 text-right text-fg-secondary">
                {isNum(profile.away_qsq_net) ? fmtSigned(profile.away_qsq_net, 4) : '—'}
              </td>
              <td className="px-3 py-2 text-right text-fg">
                {isNum(profile.home_qsq_net) ? fmtSigned(profile.home_qsq_net, 4) : '—'}
              </td>
              <td
                className={cn(
                  'px-4 py-2 text-right font-semibold',
                  netDiff !== null && netDiff > 0.002
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : netDiff !== null && netDiff < -0.002
                      ? 'text-rose-600 dark:text-rose-400'
                      : 'text-fg',
                )}
              >
                {netDiff !== null ? fmtSigned(netDiff, 4) : '—'}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-1 divide-y divide-hairline border-t border-hairline bg-elevated/30 sm:grid-cols-2 sm:divide-x sm:divide-y-0">
        <div className="flex items-center justify-between px-4 py-2.5 font-mono text-[11px] tabular-nums">
          <span className="text-[10px] uppercase tracking-wider text-fg-muted">
            qSQ Rim Collision ({homeAbbr})
          </span>
          <span
            className={cn(
              'font-semibold',
              isNum(profile.qsq_rim_collision) && profile.qsq_rim_collision > 0.002
                ? 'text-emerald-600 dark:text-emerald-400'
                : isNum(profile.qsq_rim_collision) && profile.qsq_rim_collision < -0.002
                  ? 'text-rose-600 dark:text-rose-400'
                  : 'text-fg',
            )}
          >
            {isNum(profile.qsq_rim_collision) ? fmtSigned(profile.qsq_rim_collision, 3) : '—'}
          </span>
        </div>

        <div className="flex items-center justify-between px-4 py-2.5 font-mono text-[11px] tabular-nums">
          <span className="text-[10px] uppercase tracking-wider text-fg-muted">
            Home Return Circadian Net
          </span>
          <span
            className={cn(
              'font-semibold',
              isNum(profile.home_return_circadian_net) && profile.home_return_circadian_net > 0.05
                ? 'text-emerald-600 dark:text-emerald-400'
                : isNum(profile.home_return_circadian_net) && profile.home_return_circadian_net < -0.05
                  ? 'text-amber-700 dark:text-amber-400'
                  : 'text-fg-secondary',
            )}
          >
            {isNum(profile.home_return_circadian_net)
              ? Math.abs(profile.home_return_circadian_net) < 0.05
                ? '0.00 (Neutral)'
                : fmtSigned(profile.home_return_circadian_net, 2)
              : '—'}
          </span>
        </div>
      </div>
    </section>
  )
}

export function SlateV10Pills({ game }: { game: SlateGameRow }) {
  const predTotal = isNum(game.predicted_total)
    ? game.predicted_total
    : isNum(game.totals?.predicted_total)
      ? game.totals.predicted_total
      : null
  const dkOu = isNum(game.dk_over_under)
    ? game.dk_over_under
    : isNum(game.totals?.market_ou)
      ? game.totals.market_ou
      : isNum(game.totals?.dk_over_under)
        ? game.totals.dk_over_under
        : null
  const ouPick = (game.ou_pick ?? game.totals?.ou_pick ?? '').toString().trim().toUpperCase()
  const ouEdge = isNum(game.ou_edge_pts)
    ? game.ou_edge_pts
    : isNum(game.totals?.edge_vs_market)
      ? game.totals.edge_vs_market
      : null

  const scratchCount =
    typeof game.props_soft_scratch_count === 'number'
      ? game.props_soft_scratch_count
      : Array.isArray(game.props_oracle?.soft_scratches)
        ? game.props_oracle.soft_scratches.length
        : 0
  const capCount =
    typeof game.props_restriction_count === 'number'
      ? game.props_restriction_count
      : Array.isArray(game.props_oracle?.minutes_restrictions)
        ? game.props_oracle.minutes_restrictions.length
        : 0
  const parAdj = isNum(game.props_par_adj_pts)
    ? game.props_par_adj_pts
    : isNum(game.props_oracle?.props_par_adjustment_pts)
      ? game.props_oracle.props_par_adjustment_pts
      : null

  const hasTotals = predTotal !== null || dkOu !== null
  const hasPropsAlert = scratchCount > 0 || capCount > 0

  if (!hasTotals && !hasPropsAlert) return null

  return (
    <div className="flex flex-wrap items-center gap-1.5 font-mono text-[9.5px] tabular-nums">
      {hasTotals && (
        <span
          title={
            ouEdge !== null
              ? `Totals v1 edge vs market: ${fmtSigned(ouEdge, 1, ' pts')}`
              : 'v10 Game Totals Over/Under projection'
          }
          className={cn(
            'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 font-medium',
            ouPick === 'OVER'
              ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
              : ouPick === 'UNDER'
                ? 'border-accent/35 bg-accent-soft text-accent'
                : 'border-hairline bg-elevated text-fg-secondary',
          )}
        >
          {dkOu !== null && <span>O/U {dkOu.toFixed(1)}</span>}
          {dkOu !== null && predTotal !== null && <span className="opacity-60">·</span>}
          {predTotal !== null && <span className="text-fg">Pred {predTotal.toFixed(1)}</span>}
          {(ouPick === 'OVER' || ouPick === 'UNDER') && (
            <span className="font-semibold">{ouPick}</span>
          )}
        </span>
      )}

      {scratchCount > 0 && (
        <span
          title={
            parAdj !== null
              ? `DraftKings Props Oracle soft scratch alert (net PAR adj ${fmtSigned(parAdj, 2)} pts)`
              : 'DraftKings Props Oracle soft scratch alert'
          }
          className="inline-flex items-center gap-1 rounded-sm border border-rose-500/35 bg-rose-500/10 px-1.5 py-0.5 font-medium text-rose-600 dark:text-rose-400"
        >
          <StatusDot tone="rose" />
          <span>
            {scratchCount} Soft {scratchCount === 1 ? 'Scratch' : 'Scratches'}
          </span>
        </span>
      )}

      {capCount > 0 && (
        <span
          title={
            parAdj !== null
              ? `DraftKings Props Oracle minutes cap alert (net PAR adj ${fmtSigned(parAdj, 2)} pts)`
              : 'DraftKings Props Oracle minutes restriction alert'
          }
          className="inline-flex items-center gap-1 rounded-sm border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-medium text-amber-800 dark:text-amber-300"
        >
          <StatusDot tone="amber" />
          <span>
            {capCount} Min {capCount === 1 ? 'Cap' : 'Caps'}
          </span>
        </span>
      )}
    </div>
  )
}
