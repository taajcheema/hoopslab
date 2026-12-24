import { Link } from 'react-router'
import { ArrowRight, ShieldCheck, ShieldOff } from 'lucide-react'
import type { BetCardResponse, BetSignal, PassedBetGame } from '@/lib/types'
import { cn, fmtPct, fmtSpread } from '@/lib/utils'
import { TeamDot } from '@/components/ui'

const MARKET_LABELS: Record<string, string> = {
  TOTALS_OU: 'Totals O/U',
  MONEYLINE: 'Healthy +EV ML',
  SPREAD_ATS: 'Spread ATS',
  LIVE_48M: 'Live 48m Arb',
  SECOND_HALF: '2H Halftime',
}

export function marketLabel(market: string): string {
  return MARKET_LABELS[market] ?? market
}

export function HomeBetHighlightStrip({ card }: { card?: BetCardResponse }) {
  if (!card) return null
  const primary = card.bets.length > 0 ? card.bets : card.leans.slice(0, 3)
  const showingLeans = card.bets.length === 0 && primary.length > 0
  if (card.slate_games_count === 0) return null

  return (
    <section
      aria-label="Matches to bet on"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-fg">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
            <span>Matches to Bet On</span>
          </span>
          <span className="rounded-sm border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium tabular-nums text-emerald-600 dark:text-emerald-400">
            {card.bets_count} {card.bets_count === 1 ? 'BET' : 'BETS'}
          </span>
          {card.leans_count > 0 && (
            <span className="font-mono text-[11px] tabular-nums text-fg-muted">
              · {card.leans_count} {card.leans_count === 1 ? 'lean' : 'leans'}
            </span>
          )}
          <span className="hidden font-mono text-[11px] tabular-nums text-fg-muted sm:inline">
            · {card.passed_count} passed (vig/injury guards)
          </span>
        </div>

        <Link
          to="/bets"
          className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-accent transition-opacity duration-150 hover:opacity-85"
        >
          <span>Full Bet Card</span>
          <ArrowRight className="h-3 w-3" />
        </Link>
      </div>

      {primary.length === 0 ? (
        <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-[12px] text-fg-secondary">
          <span>
            No games clear strict positive-EV &amp; injury-chaos guardrails right now ({card.slate_games_count} games evaluated).
          </span>
          <Link to="/bets" className="font-mono text-[11px] text-fg underline-offset-2 hover:underline">
            Inspect pass reasons →
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-px bg-hairline sm:grid-cols-2 lg:grid-cols-4">
          {primary.slice(0, 4).map((sig) => {
            const isLive = sig.market === 'LIVE_48M' || sig.market === 'SECOND_HALF'
            const href = isLive
              ? '/live'
              : `/predict?away=${encodeURIComponent(sig.away_team)}&home=${encodeURIComponent(sig.home_team)}&version=v10_market`
            return (
              <Link
                key={sig.signal_id}
                to={href}
                className="group flex flex-col justify-between gap-1.5 bg-surface px-3.5 py-2.5 transition-colors duration-150 hover:bg-hover"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-[12px] font-medium text-fg">
                    <TeamDot color={sig.away_color} size="xs" />
                    <span>{sig.away_abbr}</span>
                    <span className="font-mono text-[10px] text-fg-muted">@</span>
                    <TeamDot color={sig.home_color} size="xs" />
                    <span>{sig.home_abbr}</span>
                  </div>
                  <span
                    className={cn(
                      'rounded-sm border px-1.5 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wider',
                      !showingLeans && sig.action === 'BET'
                        ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
                        : 'border-amber-500/35 bg-amber-500/10 text-amber-600 dark:text-amber-400',
                    )}
                  >
                    {sig.action}
                  </span>
                </div>

                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-mono text-[13px] font-semibold tabular-nums text-fg">
                    {sig.pick_label}
                  </span>
                  <span className="font-mono text-[11px] font-medium tabular-nums text-emerald-600 dark:text-emerald-400">
                    +{sig.ev_pct.toFixed(1)}% EV
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums text-fg-muted">
                  <span className="truncate">{marketLabel(sig.market)} · {sig.edge_display}</span>
                  <span className="shrink-0 text-fg-secondary">{sig.kelly_units.toFixed(2)}u</span>
                </div>
              </Link>
            )
          })}
        </div>
      )}
    </section>
  )
}

export function BetSignalCard({ sig }: { sig: BetSignal }) {
  const isBet = sig.action === 'BET'
  const isLive = sig.market === 'LIVE_48M' || sig.market === 'SECOND_HALF'
  const dest = isLive
    ? '/live'
    : `/predict?away=${encodeURIComponent(sig.away_team)}&home=${encodeURIComponent(sig.home_team)}&version=v10_market`

  return (
    <div className="flex flex-col justify-between gap-3 bg-surface p-4">
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[13px] font-semibold text-fg">
            <TeamDot color={sig.away_color} size="xs" />
            <span>{sig.away_abbr}</span>
            <span className="font-mono text-[11px] font-normal text-fg-muted">@</span>
            <TeamDot color={sig.home_color} size="xs" />
            <span>{sig.home_abbr}</span>
            <span className="font-mono text-[10px] font-normal text-fg-muted">
              · {sig.status_detail}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="rounded-sm border border-hairline bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-fg-secondary">
              {marketLabel(sig.market)}
            </span>
            <span
              className={cn(
                'rounded-sm border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider',
                isBet
                  ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
                  : 'border-amber-500/35 bg-amber-500/10 text-amber-600 dark:text-amber-400',
              )}
            >
              {sig.action}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-baseline justify-between gap-2 border-y border-hairline/70 py-2">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              Recommended Play
            </div>
            <div className="font-mono text-[16px] font-semibold tabular-nums text-fg">
              {sig.pick_label}
            </div>
          </div>

          <div className="text-right">
            <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              Vig-Adj EV · 0.25x Kelly
            </div>
            <div className="flex items-baseline justify-end gap-2 font-mono tabular-nums">
              <span className="text-[14px] font-semibold text-emerald-600 dark:text-emerald-400">
                +{sig.ev_pct.toFixed(1)}% EV
              </span>
              <span className="text-[12px] text-fg">
                {sig.kelly_units.toFixed(2)}u (${sig.stake_dollars.toFixed(0)})
              </span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums">
          <div>
            <div className="text-[10px] text-fg-muted">Model Fair</div>
            <div className="text-fg">{sig.model_line}</div>
          </div>
          <div>
            <div className="text-[10px] text-fg-muted">Market Line</div>
            <div className="text-fg-secondary">{sig.market_line}</div>
          </div>
          <div>
            <div className="text-[10px] text-fg-muted">Edge · Timing</div>
            <div className="text-fg">
              {sig.edge_display} <span className="text-fg-muted">· {sig.timing}</span>
            </div>
          </div>
          <div>
            <div className="text-[10px] text-fg-muted">Execution · PAR Out</div>
            <div className="text-fg-secondary">
              {sig.venue_hint} · {sig.combined_missing_par.toFixed(1)}
            </div>
          </div>
        </div>

        <p className="text-[12px] leading-relaxed text-fg-secondary">{sig.rationale}</p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline/60 pt-2 font-mono text-[10px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-fg-muted">{sig.oot_proof}</span>
          {sig.props_auto_applied && (
            <span className="rounded-sm border border-accent/35 bg-accent-soft px-1.5 py-0.5 text-[9.5px] text-accent">
              Props Auto-Adj
            </span>
          )}
        </div>
        <Link
          to={dest}
          className="inline-flex items-center gap-1 font-medium text-fg transition-colors duration-150 hover:text-accent"
        >
          <span>{isLive ? 'Open Live' : 'Inspect'}</span>
          <ArrowRight className="h-3 w-3" />
        </Link>
      </div>
    </div>
  )
}

export function PassedSlateTable({ rows }: { rows: PassedBetGame[] }) {
  if (rows.length === 0) return null

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <ShieldOff className="h-3.5 w-3.5 text-fg-muted" />
          <h2 className="text-[13px] font-semibold text-fg">Filtered Out / Pass Games</h2>
          <span className="font-mono text-[11px] tabular-nums text-fg-muted">
            {rows.length} {rows.length === 1 ? 'game' : 'games'}
          </span>
        </div>
        <span className="hidden font-mono text-[10px] text-fg-muted sm:inline">
          Strict vig, edge &amp; injury-chaos discipline
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3 py-2">Matchup</th>
              <th className="px-3 py-2 text-right">v10 Prob</th>
              <th className="px-3 py-2 text-right">v10m vs DK</th>
              <th className="px-3 py-2 text-right">Total vs O/U</th>
              <th className="px-3 py-2 text-right">PAR Out</th>
              <th className="px-3 py-2">Why Passed</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[12px]">
            {rows.map((g) => {
              const favHome = g.v10_prob_home >= 0.5
              const favAbbr = favHome ? g.home_abbr : g.away_abbr
              const favProb = favHome ? g.v10_prob_home : 1 - g.v10_prob_home
              return (
                <tr key={g.event_id} className="transition-colors duration-150 hover:bg-hover">
                  <td className="px-3 py-2">
                    <Link
                      to={`/predict?away=${encodeURIComponent(g.away_team)}&home=${encodeURIComponent(g.home_team)}&version=v10_market`}
                      className="inline-flex items-center gap-1.5 font-medium text-fg hover:text-accent"
                    >
                      <TeamDot color={g.away_color} size="xs" />
                      <span>{g.away_abbr}</span>
                      <span className="font-mono text-[10px] text-fg-muted">@</span>
                      <TeamDot color={g.home_color} size="xs" />
                      <span>{g.home_abbr}</span>
                      <span className="font-mono text-[10px] text-fg-muted">({g.status_detail})</span>
                    </Link>
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-fg-secondary">
                    {favAbbr} {fmtPct(favProb, 1)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-fg-secondary">
                    {fmtSpread(g.v10m_spread_home, g.home_abbr, g.away_abbr)}
                    {g.dk_close_spread !== null && g.dk_close_spread !== undefined && (
                      <span className="text-fg-muted">
                        {' '}/ {fmtSpread(g.dk_close_spread, g.home_abbr, g.away_abbr)}
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-fg-secondary">
                    {g.predicted_total !== null && g.predicted_total !== undefined
                      ? g.predicted_total.toFixed(1)
                      : '—'}
                    {g.dk_over_under !== null && g.dk_over_under !== undefined && (
                      <span className="text-fg-muted"> / {g.dk_over_under.toFixed(1)}</span>
                    )}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-2 text-right font-mono tabular-nums',
                      g.combined_missing_par >= 8
                        ? 'text-rose-600 dark:text-rose-400'
                        : 'text-fg-secondary',
                    )}
                  >
                    {g.combined_missing_par.toFixed(1)}
                  </td>
                  <td className="px-3 py-2 font-mono text-[11px] text-fg-muted">
                    {g.skip_reasons.join(' · ')}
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
