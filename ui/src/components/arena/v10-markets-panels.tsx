import type { ArenaTotalsRow } from '@/lib/types'
import { cn, fmtSigned } from '@/lib/utils'
import { StatusDot } from '@/components/ui'

type Obj = Record<string, unknown>

function asObj(v: unknown): Obj | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : null
}

function asNum(v: unknown): number | null {
  return typeof v === 'number' && !Number.isNaN(v) ? v : null
}

function asStr(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v.trim() : null
}

interface NormalizedTotalsRow {
  key: string
  label: string
  isBenchmark: boolean
  isChampion: boolean
  cvMae: number | null
  ho26Mae: number | null
  oos27Mae: number | null
  pooledMae: number | null
  pooledRmse: number | null
  deltaVsVegas: number | null
  ouNote: string
}

const DEFAULT_TOTALS_ROWS: NormalizedTotalsRow[] = [
  {
    key: 'totals_v1_market',
    label: 'Totals v1 Market Hybrid (GP-Steam)',
    isBenchmark: false,
    isChampion: true,
    cvMae: 14.182,
    ho26Mae: 14.583,
    oos27Mae: 13.933,
    pooledMae: 14.233,
    pooledRmse: 17.987,
    deltaVsVegas: -0.013,
    ouNote: 'Beats Vegas Close (21–27, 25–27, 27 OOS)',
  },
  {
    key: 'totals_v1',
    label: 'Totals v1 Pure Fundamental (22f + Refs)',
    isBenchmark: false,
    isChampion: false,
    cvMae: 14.493,
    ho26Mae: 14.92,
    oos27Mae: 14.507,
    pooledMae: 14.563,
    pooledRmse: 18.408,
    deltaVsVegas: 0.316,
    ouNote: '60.6% (+15.6% ROI) vs Open ≥5pt · 53.1% Close',
  },
  {
    key: 'vegas_closing_ou',
    label: 'Vegas Closing Over/Under (Benchmark)',
    isBenchmark: true,
    isChampion: false,
    cvMae: 14.199,
    ho26Mae: 14.568,
    oos27Mae: 13.977,
    pooledMae: 14.246,
    pooledRmse: 17.995,
    deltaVsVegas: null,
    ouNote: '100% closing O/U coverage (7,644g)',
  },
  {
    key: 'league_pit_baseline',
    label: 'Era-Neutral League PIT Mean',
    isBenchmark: true,
    isChampion: false,
    cvMae: 15.68,
    ho26Mae: 15.96,
    oos27Mae: 15.51,
    pooledMae: 15.783,
    pooledRmse: 19.917,
    deltaVsVegas: 1.537,
    ouNote: '13,621g baseline (totals_v1 -1.185 MAE)',
  },
]

function mapTotalsRows(list: unknown[]): NormalizedTotalsRow[] {
  const out: NormalizedTotalsRow[] = []
  for (const item of list) {
    const r = asObj(item)
    if (!r) continue
    const key = asStr(r.key) ?? asStr(r.id) ?? asStr(r.model) ?? `totals_${out.length}`
    const kLow = key.toLowerCase()
    const isBench = Boolean(
      r.is_benchmark || kLow.includes('vegas') || kLow.includes('league') || kLow.includes('bench'),
    )
    const isChamp = Boolean(!isBench && (kLow.includes('market') || r.is_champion))
    const pooled = asObj(r.pooled_2021_2027) ?? asObj(r.pooled)
    const cv = asObj(r.cv_2021_2025) ?? asObj(r.cv)
    const ho26 = asObj(r.holdout_2026) ?? asObj(r.ho26)
    const oos27 = asObj(r.oos_2027) ?? asObj(r.forward_2027) ?? asObj(r.oos27)

    const openPct = asNum(r.ou_ge5_open_pct)
    const openRoi = asNum(r.ou_ge5_open_roi_pct)
    const closePct = asNum(r.ou_ge5_close_pct)
    const note =
      asStr(r.note) ??
      (openPct !== null && openRoi !== null
        ? `${openPct.toFixed(1)}% (${fmtSigned(openRoi, 1, '% ROI')}) vs Open ≥5pt`
        : closePct !== null
          ? `${closePct.toFixed(1)}% vs Close ≥5pt`
          : isBench
            ? 'Closing O/U benchmark'
            : 'Pure-JSON O/U engine')

    out.push({
      key,
      label: asStr(r.label) ?? key,
      isBenchmark: isBench,
      isChampion: isChamp,
      cvMae: asNum(r.cv_mae ?? cv?.mae ?? cv?.total_mae),
      ho26Mae: asNum(r.ho26_mae ?? r.holdout_2026_mae ?? ho26?.mae ?? ho26?.total_mae),
      oos27Mae: asNum(r.oos27_mae ?? r.forward_2027_mae ?? oos27?.mae ?? oos27?.total_mae),
      pooledMae: asNum(r.pooled_mae ?? r.mae ?? r.total_mae ?? pooled?.mae ?? pooled?.total_mae),
      pooledRmse: asNum(r.pooled_rmse ?? r.rmse ?? r.total_rmse ?? pooled?.rmse ?? pooled?.total_rmse),
      deltaVsVegas: asNum(r.delta_mae_vs_vegas ?? r.delta_vs_vegas ?? pooled?.delta_mae_vs_vegas),
      ouNote: note,
    })
  }
  return out
}

function normalizeTotalsLadder(
  raw: ArenaTotalsRow[] | Record<string, unknown> | null | undefined,
): {
  rows: NormalizedTotalsRow[]
  openGe5Pct: number
  openGe5Roi: number
  refDeltaMae: number
  refDeltaRmse: number
} {
  let rows: NormalizedTotalsRow[] = []
  let openGe5Pct = 60.55
  let openGe5Roi = 15.59
  let refDeltaMae = -0.0278
  let refDeltaRmse = -0.0347

  if (Array.isArray(raw)) {
    rows = mapTotalsRows(raw)
  } else {
    const obj = asObj(raw)
    if (obj) {
      const list = Array.isArray(obj.rows)
        ? obj.rows
        : Array.isArray(obj.ladder)
          ? obj.ladder
          : Array.isArray(obj.models)
            ? obj.models
            : null
      if (list) rows = mapTotalsRows(list)

      const opening = asObj(obj.opening_ou_edge) ?? asObj(obj.vs_opening_ou)
      const ref = asObj(obj.ref_crew_ablation) ?? asObj(obj.referee_crew)
      openGe5Pct = asNum(opening?.ge_5pt_win_pct ?? obj.open_ge5_win_pct) ?? openGe5Pct
      openGe5Roi = asNum(opening?.ge_5pt_roi_pct ?? obj.open_ge5_roi_pct) ?? openGe5Roi
      refDeltaMae = asNum(ref?.pooled_25_27_dmae ?? obj.ref_dmae) ?? refDeltaMae
      refDeltaRmse = asNum(ref?.pooled_25_27_drmse ?? obj.ref_drmse) ?? refDeltaRmse
    }
  }

  return {
    rows: rows.length > 0 ? rows : DEFAULT_TOTALS_ROWS,
    openGe5Pct,
    openGe5Roi,
    refDeltaMae,
    refDeltaRmse,
  }
}

export function TotalsLadderCard({
  data,
}: {
  data?: ArenaTotalsRow[] | Record<string, unknown> | null
}) {
  const { rows, openGe5Pct, openGe5Roi, refDeltaMae, refDeltaRmse } = normalizeTotalsLadder(data)
  const validPooled = rows
    .map((r) => r.pooledMae)
    .filter((v): v is number => v !== null && !Number.isNaN(v))
  const bestPooled = validPooled.length > 0 ? Math.min(...validPooled) : null

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <StatusDot tone="emerald" />
          <h2 className="text-[13px] font-semibold text-fg">
            NBA Over / Under Game Totals Engine (v10c)
          </h2>
          <span className="font-mono text-[11px] text-fg-muted">
            Era-neutral PIT O/D-RAPM + Pace + Ref Crew Whistle · 7,644g (2021–2027)
          </span>
        </div>
        <span className="font-mono text-[11px] tabular-nums text-emerald-600 dark:text-emerald-400">
          {openGe5Pct.toFixed(1)}% ({fmtSigned(openGe5Roi, 1, '% ROI')}) vs Open O/U ≥5pt
        </span>
      </div>

      {/* Flat Hairline-Divided 3-Metric Highlight Strip */}
      <div className="grid grid-cols-1 divide-y divide-hairline border-b border-hairline bg-elevated/30 sm:grid-cols-3 sm:divide-x sm:divide-y-0">
        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Pure Fundamental vs Open O/U (≥5pt)
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-emerald-600 dark:text-emerald-400">
            {openGe5Pct.toFixed(1)}%
            <span className="ml-1.5 text-[11px] font-medium">
              ({fmtSigned(openGe5Roi, 1, '% ROI')})
            </span>
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            399–260 across 2025–2027 · 59.8% (+14.1% ROI) at ≥4pt
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            totals_v1_market vs Vegas Closing
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-accent">
            14.233 MAE
            <span className="ml-1.5 text-[11px] font-normal text-emerald-600 dark:text-emerald-400">
              (-0.013 vs Vegas)
            </span>
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            Beats Vegas Closing on 21–27 (-0.013), 25–27 (-0.021) &amp; 27 OOS (-0.044)
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Referee Crew Whistle (G4)
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-emerald-600 dark:text-emerald-400">
            Unanimous 4/4 Splits
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            25–27 dMAE {fmtSigned(refDeltaMae, 4)} · dRMSE {fmtSigned(refDeltaRmse, 4)} (EB shrunk k=30)
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Totals Model</th>
              <th className="px-2.5 py-2 text-right font-medium">CV MAE</th>
              <th className="px-2.5 py-2 text-right font-medium">HO26 MAE</th>
              <th className="px-2.5 py-2 text-right font-medium">OOS27 MAE</th>
              <th className="px-2.5 py-2 text-right font-medium">Pooled MAE</th>
              <th className="hidden px-2.5 py-2 text-right font-medium md:table-cell">RMSE</th>
              <th className="px-2.5 py-2 text-right font-medium">Δ vs Vegas</th>
              <th className="hidden px-3.5 py-2 text-right font-medium lg:table-cell">O/U Signal</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[12.5px]">
            {rows.map((row) => {
              const isBest =
                bestPooled !== null &&
                row.pooledMae !== null &&
                Math.abs(row.pooledMae - bestPooled) < 1e-4
              return (
                <tr
                  key={row.key}
                  className={cn(
                    'transition-colors duration-150 hover:bg-hover',
                    row.isChampion && 'bg-accent-soft/20',
                  )}
                >
                  <td className="px-3.5 py-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={cn(
                          'font-medium',
                          row.isBenchmark ? 'text-fg-secondary' : 'text-fg',
                        )}
                      >
                        {row.label}
                      </span>
                      {row.isChampion && (
                        <span className="font-mono text-[10px] font-medium uppercase text-accent">
                          active
                        </span>
                      )}
                      {row.isBenchmark && (
                        <span className="font-mono text-[10px] uppercase text-fg-muted">bench</span>
                      )}
                    </div>
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                    {row.cvMae !== null ? row.cvMae.toFixed(3) : '—'}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                    {row.ho26Mae !== null ? row.ho26Mae.toFixed(3) : '—'}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                    {row.oos27Mae !== null ? row.oos27Mae.toFixed(3) : '—'}
                  </td>
                  <td
                    className={cn(
                      'px-2.5 py-2 text-right tabular-mono text-[12px]',
                      isBest ? 'font-semibold text-accent' : 'text-fg',
                    )}
                  >
                    {row.pooledMae !== null ? row.pooledMae.toFixed(3) : '—'}
                  </td>
                  <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary md:table-cell">
                    {row.pooledRmse !== null ? row.pooledRmse.toFixed(3) : '—'}
                  </td>
                  <td
                    className={cn(
                      'px-2.5 py-2 text-right tabular-mono text-[12px] font-medium',
                      row.deltaVsVegas === null
                        ? 'text-fg-muted'
                        : row.deltaVsVegas < 0
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : 'text-fg-secondary',
                    )}
                  >
                    {row.deltaVsVegas !== null ? fmtSigned(row.deltaVsVegas, 3) : 'ref'}
                  </td>
                  <td className="hidden px-3.5 py-2 text-right font-mono text-[10.5px] text-fg-muted lg:table-cell">
                    {row.ouNote}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export function PropsOracleSummaryCard({
  data,
}: {
  data?: Record<string, unknown> | null
}) {
  const root = asObj(data)
  const gamesCount = asNum(root?.games_count ?? root?.slate_games) ?? 10
  const propsCount = asNum(root?.total_deduped_props ?? root?.props_count) ?? 633
  const athletesCount = asNum(root?.total_athletes_with_props ?? root?.athletes_count) ?? 147
  const scratchCount = asNum(root?.soft_scratches_count ?? root?.soft_scratches) ?? 5
  const capCount = asNum(root?.minutes_restrictions_count ?? root?.minutes_restrictions) ?? 6
  const bumpCount = asNum(root?.usage_bumps_count ?? root?.usage_bumps) ?? 24
  const dateLabel = asStr(root?.date) ?? asStr(root?.as_of_date)
  const sourceLabel = asStr(root?.source) ?? 'espn_draftkings_propbets_oracle'

  const sampleAlerts: Array<{ kind: 'scratch' | 'cap'; text: string }> = []
  if (root && Array.isArray(root.soft_scratches)) {
    for (const item of root.soft_scratches.slice(0, 2)) {
      const o = asObj(item)
      const name = asStr(o?.name)
      if (!name) continue
      const team = asStr(o?.team_id)?.toUpperCase()
      const tm = asNum(o?.team_posted_pts_props)
      sampleAlerts.push({
        kind: 'scratch',
        text: `${name}${team ? ` (${team})` : ''} · 0 props${tm !== null ? ` vs ${tm} teammates` : ''}`,
      })
    }
  }
  if (root && Array.isArray(root.minutes_restrictions)) {
    for (const item of root.minutes_restrictions.slice(0, 2)) {
      const o = asObj(item)
      const name = asStr(o?.name)
      if (!name) continue
      const imp = asNum(o?.implied_minutes)
      const mpg = asNum(o?.season_mpg)
      sampleAlerts.push({
        kind: 'cap',
        text: `${name}${imp !== null && mpg !== null ? ` · ${imp.toFixed(1)}m implied vs ${mpg.toFixed(1)}m` : ''}`,
      })
    }
  }

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <StatusDot tone={scratchCount > 0 ? 'amber' : 'emerald'} />
          <h2 className="text-[13px] font-semibold text-fg">
            Live DraftKings Player-Props Minutes &amp; Soft-Scratch Oracle (v10d)
          </h2>
          {dateLabel && (
            <span className="font-mono text-[11px] text-fg-muted">· {dateLabel}</span>
          )}
        </div>
        <span className="font-mono text-[10.5px] text-fg-muted">
          {sourceLabel} · Zero-leakage pre-tip signal
        </span>
      </div>

      <div className="grid grid-cols-2 divide-y divide-hairline sm:grid-cols-4 sm:divide-x sm:divide-y-0">
        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Live Props Coverage
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-fg">
            {Math.round(propsCount).toLocaleString()} props
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            {Math.round(athletesCount)} athletes · {Math.round(gamesCount)} slate games
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Soft Scratches
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-rose-600 dark:text-rose-400">
            {Math.round(scratchCount)} flagged
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            Active rotation players pulled from props
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Minutes Restrictions
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-amber-700 dark:text-amber-400">
            {Math.round(capCount)} caps
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            Implied minutes &lt; 75% of season MPG
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Usage Bumps
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-accent">
            {Math.round(bumpCount)} bumps
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            Elevated prop workload vs season role
          </div>
        </div>
      </div>

      {sampleAlerts.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 border-t border-hairline bg-elevated/30 px-3.5 py-2 font-mono text-[10.5px] tabular-nums">
          <span className="text-[10px] uppercase tracking-wider text-fg-muted">Latest Signals</span>
          {sampleAlerts.map((a, idx) => (
            <span
              key={idx}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-sm border px-1.5 py-0.5',
                a.kind === 'scratch'
                  ? 'border-rose-500/30 bg-rose-500/10 text-rose-600 dark:text-rose-400'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-800 dark:text-amber-300',
              )}
            >
              <span className="font-semibold uppercase">
                {a.kind === 'scratch' ? 'SOFT SCRATCH' : 'MIN CAP'}
              </span>
              <span className="text-fg">{a.text}</span>
            </span>
          ))}
        </div>
      )}
    </section>
  )
}
