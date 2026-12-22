import { useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import type {
  ArenaLayer1Row,
  ArenaLiveRow,
  ArenaPlayoffsRow,
  ArenaRegSeasonRow,
} from '@/lib/types'
import { cn, fmtLogLoss, fmtSigned } from '@/lib/utils'
import { SkeletonTableRows } from '@/components/ui'

function fmtAccPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  const pct = val > 0 && val <= 1 ? val * 100 : val
  return `${pct.toFixed(digits)}%`
}

function fmtDeltaVsBench(delta: number | null | undefined): string {
  if (delta === null || delta === undefined || Number.isNaN(delta)) return 'ref'
  if (Math.abs(delta) >= 1) {
    return `${fmtSigned(delta, 1)} bps`
  }
  return fmtSigned(delta, 4)
}

function minMetric(values: Array<number | null | undefined>): number | null {
  const valid = values.filter((v): v is number => typeof v === 'number' && !Number.isNaN(v))
  return valid.length > 0 ? Math.min(...valid) : null
}

function isChampionKey(rowKey: string, ...champKeys: Array<string | undefined>): boolean {
  const norm = rowKey.toLowerCase().replace(/^nba_/, '')
  return champKeys.some((ck) => {
    if (!ck) return false
    const normChamp = ck.toLowerCase().replace(/^nba_/, '')
    return norm === normChamp || normChamp.endsWith(`_${norm}`) || norm.endsWith(`_${normChamp}`)
  })
}

function fmtMarginErr(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return val.toFixed(2)
}

function getRowMae(row: {
  margin_mae?: number | null
  pooled_mae?: number | null
  cv_mae?: number | null
  ho26_mae?: number | null
}): number | null {
  const v = row.margin_mae ?? row.pooled_mae ?? row.cv_mae ?? row.ho26_mae
  return typeof v === 'number' && !Number.isNaN(v) ? v : null
}

function getRowRmse(row: {
  margin_rmse?: number | null
  pooled_rmse?: number | null
  cv_rmse?: number | null
}): number | null {
  const v = row.margin_rmse ?? row.pooled_rmse ?? row.cv_rmse
  return typeof v === 'number' && !Number.isNaN(v) ? v : null
}

export function RegSeasonLadderTable({
  rows,
  layer1,
  activeRegSeason,
  activeMarket,
  isLoading,
}: {
  rows: ArenaRegSeasonRow[]
  layer1: ArenaLayer1Row[]
  activeRegSeason?: string
  activeMarket?: string
  isLoading: boolean
}) {
  const [showLayer1, setShowLayer1] = useState(false)
  const bestCv = minMetric(rows.map((r) => r.cv_ll))
  const bestOos = minMetric(rows.map((r) => r.oos27_ll))
  const bestPooled = minMetric(rows.map((r) => r.pooled_ll))
  const bestMae = minMetric(rows.map((r) => getRowMae(r)))

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            Regular Season Progression Ladder (v1 → v10 + Shock Market)
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            Strict rolling OOT CV (2021–25) · Frozen 2026 holdout · Unseen 2027 OOS · Margin MAE &amp; RMSE vs Vegas / NetRtg / Elo
          </p>
        </div>
        <span className="font-mono text-[11px] text-fg-muted">Lower LL / MAE is better</span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">CV LL</th>
              <th className="px-2.5 py-2 text-right font-medium">CV Acc</th>
              <th className="px-2.5 py-2 text-right font-medium">HO26 LL</th>
              <th className="px-2.5 py-2 text-right font-medium">OOS27 LL</th>
              <th className="px-2.5 py-2 text-right font-medium">Pooled LL</th>
              <th className="px-2.5 py-2 text-right font-medium">Margin MAE</th>
              <th className="hidden px-2.5 py-2 text-right font-medium lg:table-cell">RMSE</th>
              <th className="px-3.5 py-2 text-right font-medium">Δ vs v1</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {isLoading ? (
              <SkeletonTableRows rows={6} cols={9} />
            ) : rows.length === 0 ? (
              <tr>
                <td colSpan={9} className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted">
                  No regular-season progression rows available.
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const isChamp = isChampionKey(row.key, activeRegSeason, activeMarket)
                const isBestCv =
                  bestCv !== null &&
                  row.cv_ll !== null &&
                  row.cv_ll !== undefined &&
                  Math.abs(row.cv_ll - bestCv) < 1e-6
                const isBestOos =
                  bestOos !== null &&
                  row.oos27_ll !== null &&
                  row.oos27_ll !== undefined &&
                  Math.abs(row.oos27_ll - bestOos) < 1e-6
                const isBestPooled =
                  bestPooled !== null &&
                  row.pooled_ll !== null &&
                  row.pooled_ll !== undefined &&
                  Math.abs(row.pooled_ll - bestPooled) < 1e-6
                const mae = getRowMae(row)
                const rmse = getRowRmse(row)
                const isBestMae = bestMae !== null && mae !== null && Math.abs(mae - bestMae) < 1e-4
                const delta = row.delta_vs_v1

                return (
                  <tr
                    key={row.key}
                    className={cn(
                      'transition-colors duration-150 hover:bg-hover',
                      isChamp && 'bg-accent-soft/25',
                    )}
                  >
                    <td className="px-3.5 py-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={cn(
                            'font-medium',
                            row.is_benchmark ? 'text-fg-secondary' : 'text-fg',
                          )}
                        >
                          {row.label}
                        </span>
                        {isChamp && (
                          <span className="font-mono text-[10px] font-medium uppercase text-accent">
                            active
                          </span>
                        )}
                        {row.is_benchmark && (
                          <span className="font-mono text-[10px] uppercase text-fg-muted">
                            bench
                          </span>
                        )}
                      </div>
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestCv ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtLogLoss(row.cv_ll)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtAccPct(row.cv_acc, 1)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                      <span>{fmtLogLoss(row.ho26_ll)}</span>
                      {row.ho26_acc !== null && row.ho26_acc !== undefined && (
                        <span className="ml-1 hidden text-[10px] text-fg-muted xl:inline">
                          ({fmtAccPct(row.ho26_acc, 1)})
                        </span>
                      )}
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestOos ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      <span>{fmtLogLoss(row.oos27_ll)}</span>
                      {row.oos27_acc !== null && row.oos27_acc !== undefined && (
                        <span className="ml-1 hidden text-[10px] text-fg-muted xl:inline">
                          ({fmtAccPct(row.oos27_acc, 1)})
                        </span>
                      )}
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestPooled ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      <span>{fmtLogLoss(row.pooled_ll)}</span>
                      {row.pooled_record ? (
                        <span className="ml-1 hidden text-[10px] text-fg-muted xl:inline">
                          ({row.pooled_record})
                        </span>
                      ) : row.pooled_correct != null && row.pooled_total != null ? (
                        <span className="ml-1 hidden text-[10px] text-fg-muted xl:inline">
                          ({row.pooled_correct.toLocaleString()}/{row.pooled_total.toLocaleString()})
                        </span>
                      ) : null}
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestMae ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtMarginErr(mae)}
                    </td>
                    <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary lg:table-cell">
                      {fmtMarginErr(rmse)}
                    </td>
                    <td
                      className={cn(
                        'px-3.5 py-2 text-right tabular-mono text-[12px] font-medium',
                        delta === null || delta === undefined
                          ? 'text-fg-muted'
                          : delta < -0.0001
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : delta > 0.0001
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-fg-muted',
                      )}
                    >
                      {fmtDeltaVsBench(delta)}
                    </td>
                  </tr>
                )
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Collapsible Layer-1 Diverse Families Drawer */}
      {layer1.length > 0 && (
        <div className="border-t border-hairline">
          <button
            type="button"
            onClick={() => setShowLayer1((v) => !v)}
            className="flex w-full items-center justify-between bg-elevated/35 px-3.5 py-2 text-left transition-colors duration-150 hover:bg-hover"
          >
            <div className="flex items-center gap-2">
              {showLayer1 ? (
                <ChevronUp className="h-3.5 w-3.5 text-fg-muted" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-fg-muted" />
              )}
              <span className="text-[12px] font-medium text-fg">
                Layer-1 Diverse Families ({layer1.length})
              </span>
              <span className="hidden font-mono text-[11px] text-fg-muted sm:inline">
                Ridge · Huber · LogReg · LightGBM · XGBoost · MLP · ExtraTrees
              </span>
            </div>
            <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              {showLayer1 ? 'Hide' : 'Inspect'}
            </span>
          </button>

          {showLayer1 && (
            <div className="overflow-x-auto border-t border-hairline">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-hairline bg-elevated/40 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                    <th className="px-3.5 py-1.5 font-medium">Expert Family</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">CV LL</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">CV Acc</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">CV AUC</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">HO26 LL</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">HO26 Acc</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">OOS27 LL</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">OOS27 Acc</th>
                    <th className="px-3.5 py-1.5 text-right font-medium">Pooled LL</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline text-[12px]">
                  {layer1.map((fam) => (
                    <tr key={fam.key} className="transition-colors duration-150 hover:bg-hover">
                      <td className="px-3.5 py-1.5 font-medium text-fg">{fam.label}</td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg">
                        {fmtLogLoss(fam.cv_ll)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg-secondary">
                        {fmtAccPct(fam.cv_acc, 1)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg-secondary">
                        {fam.cv_auc !== null && fam.cv_auc !== undefined
                          ? fam.cv_auc.toFixed(4)
                          : '—'}
                      </td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg">
                        {fmtLogLoss(fam.ho26_ll)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg-secondary">
                        {fmtAccPct(fam.ho26_acc, 1)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg">
                        {fmtLogLoss(fam.oos27_ll)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right tabular-mono text-fg-secondary">
                        {fmtAccPct(fam.oos27_acc, 1)}
                      </td>
                      <td className="px-3.5 py-1.5 text-right tabular-mono text-fg">
                        {fmtLogLoss(fam.pooled_ll)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </section>
  )
}

export function PlayoffsLadderTable({
  rows,
  activePlayoffs,
  isLoading,
}: {
  rows: ArenaPlayoffsRow[]
  activePlayoffs?: string
  isLoading: boolean
}) {
  const bestPooled = minMetric(rows.map((r) => r.pooled_ll))
  const bestSeries = minMetric(rows.map((r) => r.series_ll))
  const bestMae = minMetric(rows.map((r) => getRowMae(r)))
  const hasMae = rows.some((r) => getRowMae(r) !== null)

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            Playoffs &amp; Best-of-7 Series Ladder (v1 → v5)
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            2-2-1-1-1 exact DP · 28f Trade-Churn Net + 2nd-Gen qSQ Transition + Multi-Season Top-7 O-RAPM vs Vegas G1
          </p>
        </div>
        <span className="font-mono text-[11px] tabular-nums text-emerald-600 dark:text-emerald-400">
          v5: 0.5255 Bo7 (-470 bps vs Vegas G1) · 88.1% Elite90
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">CV LL</th>
              <th className="px-2.5 py-2 text-right font-medium">CV Acc</th>
              <th className="px-2.5 py-2 text-right font-medium">HO26 LL</th>
              <th className="px-2.5 py-2 text-right font-medium">Pooled LL</th>
              <th className="px-2.5 py-2 text-right font-medium">Pooled Acc</th>
              {hasMae && (
                <th className="hidden px-2.5 py-2 text-right font-medium lg:table-cell">MAE</th>
              )}
              <th className="px-2.5 py-2 text-right font-medium">Series LL</th>
              <th className="px-2.5 py-2 text-right font-medium">Series Acc</th>
              <th className="hidden px-3.5 py-2 text-right font-medium md:table-cell">Len NLL</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {isLoading ? (
              <SkeletonTableRows rows={5} cols={hasMae ? 10 : 9} />
            ) : rows.length === 0 ? (
              <tr>
                <td colSpan={hasMae ? 10 : 9} className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted">
                  No playoff ladder rows available.
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const isChamp = isChampionKey(row.key, activePlayoffs)
                const isBestPooled =
                  bestPooled !== null &&
                  row.pooled_ll !== null &&
                  row.pooled_ll !== undefined &&
                  Math.abs(row.pooled_ll - bestPooled) < 1e-6
                const isBestSeries =
                  bestSeries !== null &&
                  row.series_ll !== null &&
                  row.series_ll !== undefined &&
                  Math.abs(row.series_ll - bestSeries) < 1e-6
                const mae = getRowMae(row)
                const isBestMae = bestMae !== null && mae !== null && Math.abs(mae - bestMae) < 1e-4

                return (
                  <tr
                    key={row.key}
                    className={cn(
                      'transition-colors duration-150 hover:bg-hover',
                      isChamp && 'bg-accent-soft/25',
                    )}
                  >
                    <td className="px-3.5 py-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={cn(
                            'font-medium',
                            row.is_benchmark ? 'text-fg-secondary' : 'text-fg',
                          )}
                        >
                          {row.label}
                        </span>
                        {isChamp && (
                          <span className="font-mono text-[10px] font-medium uppercase text-accent">
                            active
                          </span>
                        )}
                        {row.is_benchmark && (
                          <span className="font-mono text-[10px] uppercase text-fg-muted">
                            bench
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                      {fmtLogLoss(row.cv_ll)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtAccPct(row.cv_acc, 1)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                      {fmtLogLoss(row.ho26_ll)}
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestPooled ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtLogLoss(row.pooled_ll)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtAccPct(row.pooled_acc, 1)}
                    </td>
                    {hasMae && (
                      <td
                        className={cn(
                          'hidden px-2.5 py-2 text-right tabular-mono text-[12px] lg:table-cell',
                          isBestMae ? 'font-semibold text-accent' : 'text-fg-secondary',
                        )}
                      >
                        {fmtMarginErr(mae)}
                      </td>
                    )}
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestSeries ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtLogLoss(row.series_ll)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                      {fmtAccPct(row.series_acc, 1)}
                    </td>
                    <td className="hidden px-3.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary md:table-cell">
                      {fmtLogLoss(row.series_len_nll)}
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

export function Live48mLadderTable({
  rows,
  activeLive,
  holdNote,
  isLoading,
}: {
  rows: ArenaLiveRow[]
  activeLive?: string
  holdNote?: string | null
  isLoading: boolean
}) {
  const bestHo26 = minMetric(rows.filter((r) => !r.is_held && r.status !== 'held').map((r) => r.ho26_std5))
  const bestOos = minMetric(rows.filter((r) => !r.is_held && r.status !== 'held').map((r) => r.oos27_std5))
  const v4Row = rows.find((r) => r.key.includes('v4') || r.is_held || r.status === 'held')
  const effectiveHoldNote =
    holdNote ||
    v4Row?.note ||
    'Live 48m v4 candidate (Stint-RAPM + 3PA-rate heteroscedastic diffusion) beat v3 on 2025 Val (-5.0 bps) & 2027 OOS (-7.4 bps) but missed on 2026 Holdout (+9.2 bps thin-tail low-3PA comeback) — honestly held under strict zero-peeking discipline; v3 remains active champion.'

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            Live 48-Minute In-Game Ladder (v1 → v3 Active · v4 Honestly Held)
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            PowOU + Spatial xEFG + 4m Clutch Run · Standard 5-checkpoint &amp; Dense-23 2-min grids vs Brownian
          </p>
        </div>
        <span className="font-mono text-[11px] text-fg-muted">v3 Champion</span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">Val25 Std5 LL</th>
              <th className="px-2.5 py-2 text-right font-medium">HO26 Std5 LL</th>
              <th className="px-2.5 py-2 text-right font-medium">HO26 Acc</th>
              <th className="px-2.5 py-2 text-right font-medium">HO26 Dense23</th>
              <th className="px-2.5 py-2 text-right font-medium">OOS27 Std5 LL</th>
              <th className="px-3.5 py-2 text-right font-medium">OOS27 Acc</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {isLoading ? (
              <SkeletonTableRows rows={5} cols={7} />
            ) : rows.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted">
                  No Live 48m benchmark rows available.
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const isHeld = Boolean(row.is_held || row.status === 'held')
                const isChamp = !isHeld && isChampionKey(row.key, activeLive)
                const isBestHo =
                  !isHeld &&
                  bestHo26 !== null &&
                  row.ho26_std5 !== null &&
                  row.ho26_std5 !== undefined &&
                  Math.abs(row.ho26_std5 - bestHo26) < 1e-6
                const isBestOos =
                  !isHeld &&
                  bestOos !== null &&
                  row.oos27_std5 !== null &&
                  row.oos27_std5 !== undefined &&
                  Math.abs(row.oos27_std5 - bestOos) < 1e-6

                return (
                  <tr
                    key={row.key}
                    className={cn(
                      'transition-colors duration-150 hover:bg-hover',
                      isChamp && 'bg-accent-soft/25',
                      isHeld && 'opacity-75',
                    )}
                  >
                    <td className="px-3.5 py-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={cn(
                            'font-medium',
                            row.is_benchmark || isHeld ? 'text-fg-secondary' : 'text-fg',
                          )}
                        >
                          {row.label}
                        </span>
                        {isChamp && (
                          <span className="font-mono text-[10px] font-medium uppercase text-accent">
                            active
                          </span>
                        )}
                        {isHeld && (
                          <span className="font-mono text-[10px] font-medium uppercase text-amber-700 dark:text-amber-400">
                            held
                          </span>
                        )}
                        {row.is_benchmark && (
                          <span className="font-mono text-[10px] uppercase text-fg-muted">
                            bench
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtLogLoss(row.val25_std5)}
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestHo ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtLogLoss(row.ho26_std5)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtAccPct(row.ho26_acc, 1)}
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtLogLoss(row.ho26_d23)}
                    </td>
                    <td
                      className={cn(
                        'px-2.5 py-2 text-right tabular-mono text-[12px]',
                        isBestOos ? 'font-semibold text-accent' : 'text-fg',
                      )}
                    >
                      {fmtLogLoss(row.oos27_std5)}
                    </td>
                    <td className="px-3.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {fmtAccPct(row.oos27_acc, 1)}
                    </td>
                  </tr>
                )
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Honest v4 Hold Note */}
      <div className="border-t border-hairline bg-elevated/30 px-3.5 py-2 font-mono text-[11px] text-fg-secondary">
        <span className="mr-1.5 font-medium uppercase text-amber-700 dark:text-amber-400">
          v4 Hold Note:
        </span>
        <span>{effectiveHoldNote}</span>
      </div>
    </section>
  )
}
