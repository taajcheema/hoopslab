import type { BacktestSummaryPayload, GradedBetRecord } from '@/lib/bet-types'
import { cn } from '@/lib/utils'

function fmtRoi(val?: number | null): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${val >= 0 ? '+' : ''}${val.toFixed(1)}%`
}

function fmtUsd(val?: number | null): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `$${Math.round(val).toLocaleString()}`
}

export function BetHistoryAndBacktestPanel({
  backtest,
  gradedBets,
}: {
  backtest?: BacktestSummaryPayload | null
  gradedBets?: GradedBetRecord[]
}) {
  const flatP = backtest?.portfolios?.combined_2025_2027_flat1u
  const k15 = backtest?.portfolios?.combined_2025_2027_kelly_015x
  const k25 = backtest?.portfolios?.combined_2025_2027_kelly_025x
  const graded = gradedBets ?? []

  return (
    <div className="space-y-5">
      {/* Multi-Season OOT Portfolio Backtest ($1,000 Starting Bankroll) */}
      {backtest && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
            <div className="flex items-center gap-2">
              <h2 className="text-[13px] font-semibold text-fg">
                Multi-Season OOT Betting Backtest (2021–2027)
              </h2>
              <span className="font-mono text-[10.5px] text-fg-muted">
                Real Vig · Nested OOT · 10k Monte Carlo
              </span>
            </div>
            <span className="font-mono text-[10px] text-fg-muted">
              Totals Open (-110) + Healthy ML Dogs (Kalshi 1%)
            </span>
          </div>

          {(flatP || k15 || k25) && (
            <div className="grid grid-cols-1 divide-y divide-hairline border-b border-hairline sm:grid-cols-3 sm:divide-x sm:divide-y-0">
              {[
                { label: '2025–27 Flat 1u ($10)', p: flatP },
                { label: '2025–27 0.15x Kelly (5%/day cap)', p: k15 },
                { label: '2025–27 0.25x Kelly (6%/day cap)', p: k25 },
              ]
                .filter((item) => Boolean(item.p))
                .map(({ label, p }) => (
                  <div key={label} className="px-4 py-3">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                      {label}
                    </div>
                    <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
                      <span className="text-[17px] font-semibold text-emerald-600 dark:text-emerald-400">
                        $1k → {fmtUsd(p!.terminal_bankroll)}
                      </span>
                      <span className="text-[11px] text-fg-secondary">
                        CAGR {fmtRoi(p!.cagr_pct)}
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-[10.5px] tabular-nums text-fg-muted">
                      Sharpe {p!.sharpe_ann.toFixed(2)} · MaxDD {p!.max_dd_pct.toFixed(1)}% ·{' '}
                      {p!.n_bets} bets ({p!.flat_roi_pct >= 0 ? '+' : ''}
                      {p!.flat_roi_pct.toFixed(1)}% ROI)
                    </div>
                    {p!.monte_carlo && (
                      <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
                        MC p5 {fmtUsd(p!.monte_carlo.p5_terminal)} · p50{' '}
                        {fmtUsd(p!.monte_carlo.p50_terminal)} · p95 DD{' '}
                        {p!.monte_carlo.p95_max_dd_pct.toFixed(1)}%
                      </div>
                    )}
                  </div>
                ))}
            </div>
          )}

          {/* Verified Pocket Table */}
          {backtest.headline_pockets.length > 0 && (
            <div className="overflow-x-auto border-b border-hairline">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                    <th className="px-3 py-2">Verified Pocket</th>
                    <th className="px-3 py-2">Scope</th>
                    <th className="px-3 py-2">Best Execution</th>
                    <th className="px-3 py-2 text-right">Record</th>
                    <th className="px-3 py-2 text-right">Flat 1u</th>
                    <th className="px-3 py-2 text-right">ROI / Edge</th>
                    <th className="px-3 py-2 text-right">CLV</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline text-[12px]">
                  {backtest.headline_pockets.map((row) => {
                    const pos = (row.roi_pct ?? 0) >= 0
                    return (
                      <tr key={row.key} className="hover:bg-hover">
                        <td className="px-3 py-2 font-medium text-fg">
                          <span>{row.label}</span>
                          {row.status !== 'ACTIVE_BET' && (
                            <span className="ml-1.5 rounded-sm border border-amber-500/35 bg-amber-500/10 px-1 py-0.5 font-mono text-[9px] uppercase text-amber-600 dark:text-amber-400">
                              LEAN
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] text-fg-secondary">
                          {row.scope}
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] text-fg-muted">
                          {row.venue}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-fg-secondary">
                          {row.record} ({row.hit_rate_pct?.toFixed(1) ?? '—'}%)
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-fg-secondary">
                          {row.flat_units !== null && row.flat_units !== undefined
                            ? `${row.flat_units >= 0 ? '+' : ''}${row.flat_units.toFixed(1)}u`
                            : '—'}
                        </td>
                        <td
                          className={cn(
                            'px-3 py-2 text-right font-mono font-medium tabular-nums',
                            pos
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : 'text-rose-600 dark:text-rose-400',
                          )}
                        >
                          {fmtRoi(row.roi_pct)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-fg-muted">
                          {row.avg_clv_pts !== null && row.avg_clv_pts !== undefined
                            ? `+${row.avg_clv_pts.toFixed(2)}pt`
                            : '—'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Year-by-Year Stability Strip */}
          {backtest.year_by_year.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-hairline bg-elevated/40 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                    <th className="px-3 py-1.5">Season</th>
                    <th className="px-3 py-1.5 text-right">Totals Open ≥4pt</th>
                    <th className="px-3 py-1.5 text-right">Open CLV</th>
                    <th className="px-3 py-1.5 text-right">ML Kalshi 1%</th>
                    <th className="px-3 py-1.5 text-right">ML Book 4.5%</th>
                    <th className="px-3 py-1.5 text-right">ATS ≥3pt</th>
                    <th className="px-3 py-1.5 text-right">Totals Close ≥5pt</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline font-mono text-[11px] tabular-nums">
                  {backtest.year_by_year.map((yr) => (
                    <tr key={yr.season} className="hover:bg-hover">
                      <td className="px-3 py-1.5 font-semibold text-fg">{yr.season}</td>
                      <td className="px-3 py-1.5 text-right text-fg-secondary">
                        {yr.totals_open_ge4.bets > 0
                          ? `${fmtRoi(yr.totals_open_ge4.roi_pct)} (${yr.totals_open_ge4.bets})`
                          : '—'}
                      </td>
                      <td className="px-3 py-1.5 text-right text-emerald-600 dark:text-emerald-400">
                        {yr.totals_open_ge4.avg_clv_pts !== null &&
                        yr.totals_open_ge4.avg_clv_pts !== undefined
                          ? `+${yr.totals_open_ge4.avg_clv_pts.toFixed(2)}pt`
                          : '—'}
                      </td>
                      <td
                        className={cn(
                          'px-3 py-1.5 text-right',
                          (yr.ml_kalshi_1pct.roi_pct ?? 0) >= 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : 'text-rose-600 dark:text-rose-400',
                        )}
                      >
                        {fmtRoi(yr.ml_kalshi_1pct.roi_pct)} ({yr.ml_kalshi_1pct.bets})
                      </td>
                      <td className="px-3 py-1.5 text-right text-fg-secondary">
                        {fmtRoi(yr.ml_book_45pct.roi_pct)} ({yr.ml_book_45pct.bets})
                      </td>
                      <td
                        className={cn(
                          'px-3 py-1.5 text-right',
                          (yr.ats_v10m_ge3.roi_pct ?? 0) >= 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : 'text-rose-600 dark:text-rose-400',
                        )}
                      >
                        {fmtRoi(yr.ats_v10m_ge3.roi_pct)} ({yr.ats_v10m_ge3.bets})
                      </td>
                      <td className="px-3 py-1.5 text-right text-fg-muted">
                        {fmtRoi(yr.totals_close_ge5.roi_pct)} ({yr.totals_close_ge5.bets})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Live Graded Pre-Tip Bets Ledger */}
      <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
        <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
          <div className="flex items-center gap-2">
            <h2 className="text-[13px] font-semibold text-fg">Live Graded Pre-Tip Bet Ledger</h2>
            <span className="font-mono text-[11px] tabular-nums text-fg-muted">
              {graded.length} graded
            </span>
          </div>
          <span className="font-mono text-[10px] text-fg-muted">
            Auto-frozen pre-tip · Graded 9:30 AM ET
          </span>
        </div>

        {graded.length === 0 ? (
          <div className="px-4 py-4 text-[12px] text-fg-secondary">
            Automated nightly pre-tip grading is active — v10 pocket bets locked before tip-off will appear here with exact CLV and 1u real-vig P&amp;L after each completed slate.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                  <th className="px-3 py-2">Date</th>
                  <th className="px-3 py-2">Matchup</th>
                  <th className="px-3 py-2">Pocket</th>
                  <th className="px-3 py-2">Pick</th>
                  <th className="px-3 py-2 text-right">CLV</th>
                  <th className="px-3 py-2 text-right">Result</th>
                  <th className="px-3 py-2 text-right">1u P&amp;L</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline font-mono text-[11.5px] tabular-nums">
                {graded.map((row, idx) => (
                  <tr key={`${row.event_id}-${row.pocket}-${idx}`} className="hover:bg-hover">
                    <td className="px-3 py-2 text-fg-muted">{row.game_date ?? '—'}</td>
                    <td className="px-3 py-2 text-fg">
                      {(row.away_team ?? '').toUpperCase()} {row.away_score ?? ''} @{' '}
                      {(row.home_team ?? '').toUpperCase()} {row.home_score ?? ''}
                    </td>
                    <td className="px-3 py-2 text-fg-secondary">{row.pocket}</td>
                    <td className="px-3 py-2 uppercase text-fg">{row.pick ?? '—'}</td>
                    <td className="px-3 py-2 text-right text-fg-muted">
                      {row.clv_pts !== null && row.clv_pts !== undefined
                        ? `${row.clv_pts >= 0 ? '+' : ''}${row.clv_pts.toFixed(1)}pt`
                        : '—'}
                    </td>
                    <td
                      className={cn(
                        'px-3 py-2 text-right font-semibold uppercase',
                        row.result === 'win'
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : row.result === 'loss'
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-fg-muted',
                      )}
                    >
                      {row.result ?? '—'}
                    </td>
                    <td className="px-3 py-2 text-right text-fg">
                      {row.profit_1u !== null && row.profit_1u !== undefined
                        ? `${row.profit_1u >= 0 ? '+' : ''}${row.profit_1u.toFixed(2)}u`
                        : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
