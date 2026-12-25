import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { RefreshCw } from 'lucide-react'
import { getBetCard, postGradePaperBets } from '@/lib/api'
import {
  loadPaperLedger,
  savePaperLedger,
  type PaperBetEntry,
  type PaperLedgerState,
} from '@/lib/paper-ledger'
import { cn } from '@/lib/utils'
import { InlineError, SegmentedControl, StatusDot } from '@/components/ui'
import { BetSignalCard, PassedSlateTable } from '@/components/bet-card-panels'
import { BetHistoryAndBacktestPanel } from '@/components/bet-history-panel'
import { PaperTraderPanel } from '@/components/paper-trader-panel'

type MarketFilter = 'ALL' | 'TOTALS_OU' | 'MONEYLINE' | 'SPREAD_ATS' | 'LIVE'

export function BetsPage() {
  const [marketFilter, setMarketFilter] = useState<MarketFilter>('ALL')
  const [bankroll, setBankroll] = useState<number>(1000)
  const [kellyFraction, setKellyFraction] = useState<number>(0.25)
  const [applyPropsOracle, setApplyPropsOracle] = useState<boolean>(true)
  const [paperLedger, setPaperLedger] = useState<PaperLedgerState>(() => loadPaperLedger())
  const didAutoGradeRef = useRef(false)

  const updateLedger = useCallback((updater: (prev: PaperLedgerState) => PaperLedgerState) => {
    setPaperLedger((prev) => {
      const next = updater(prev)
      savePaperLedger(next)
      return next
    })
  }, [])

  const gradePaperMutation = useMutation({
    mutationFn: (pending: PaperBetEntry[]) =>
      postGradePaperBets(
        pending.map((b) => ({
          id: b.id,
          event_id: b.event_id,
          game_date: b.game_date,
          home_abbr: b.home_abbr,
          away_abbr: b.away_abbr,
          market: b.market,
          pick_team: b.pick_team,
          line: b.line,
          odds_format: b.odds_format,
          fill_price: b.fill_price,
          stake_dollars: b.stake_dollars,
        })),
      ),
    onSuccess: (data) => {
      if (!data?.results?.length) return
      const byId = new Map(data.results.map((r) => [r.id, r]))
      updateLedger((prev) => ({
        ...prev,
        bets: prev.bets.map((b) => {
          const hit = byId.get(b.id)
          if (!hit || hit.status === 'pending') return b
          return {
            ...b,
            status: hit.status,
            pnl_dollars: hit.pnl_dollars ?? 0,
            clv_value: hit.clv_value ?? null,
            clv_unit: hit.clv_unit ?? null,
            final_score_label: hit.final_score_label ?? b.final_score_label,
          }
        }),
      }))
    },
  })

  const handleGradePending = useCallback(() => {
    const pending = paperLedger.bets.filter((b) => b.status === 'pending')
    if (pending.length > 0 && !gradePaperMutation.isPending) {
      gradePaperMutation.mutate(pending)
    }
  }, [paperLedger.bets, gradePaperMutation])

  useEffect(() => {
    if (didAutoGradeRef.current) return
    const pending = paperLedger.bets.filter((b) => b.status === 'pending')
    if (pending.length > 0) {
      didAutoGradeRef.current = true
      gradePaperMutation.mutate(pending)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleAddPaperBet = useCallback(
    (entry: PaperBetEntry) => {
      updateLedger((prev) => ({ ...prev, bets: [entry, ...prev.bets] }))
    },
    [updateLedger],
  )

  const handleDeletePaperBet = useCallback(
    (id: string) => {
      updateLedger((prev) => ({ ...prev, bets: prev.bets.filter((b) => b.id !== id) }))
    },
    [updateLedger],
  )

  const handleResetPaperBankroll = useCallback(
    (startAmount: number) => {
      updateLedger(() => ({ start_bankroll: startAmount, bets: [] }))
    },
    [updateLedger],
  )

  const cardQuery = useQuery({
    queryKey: ['bet-card', applyPropsOracle, bankroll, kellyFraction],
    queryFn: () => getBetCard({ applyPropsOracle, bankroll, kellyFraction }),
    refetchInterval: 45_000,
  })

  const card = cardQuery.data

  const filteredBets = useMemo(() => {
    const list = card?.bets ?? []
    if (marketFilter === 'ALL') return list
    if (marketFilter === 'LIVE') {
      return list.filter((s) => s.market === 'LIVE_48M' || s.market === 'SECOND_HALF')
    }
    return list.filter((s) => s.market === marketFilter)
  }, [card, marketFilter])

  const filteredLeans = useMemo(() => {
    const list = card?.leans ?? []
    if (marketFilter === 'ALL') return list
    if (marketFilter === 'LIVE') {
      return list.filter((s) => s.market === 'LIVE_48M' || s.market === 'SECOND_HALF')
    }
    return list.filter((s) => s.market === marketFilter)
  }, [card, marketFilter])

  const combinedLedger = card?.ledger_summary?.combined

  return (
    <div className="space-y-5">
      {/* Compact Operational Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-[18px] font-semibold tracking-tight text-fg">Daily Bet Card</h1>
          <div className="inline-flex items-center gap-2 font-mono text-[11px] text-fg-secondary">
            <StatusDot tone="emerald" />
            <span>v10 + Totals + Live Arb</span>
            {card?.date && (
              <>
                <span className="text-fg-muted">·</span>
                <span>{card.date}</span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-1.5 rounded-md border border-hairline bg-surface px-2.5 py-1 font-mono text-[11px] text-fg-secondary">
            <span>Bankroll $</span>
            <input
              type="number"
              min={10}
              step={100}
              value={bankroll}
              onChange={(e) => {
                const v = Number(e.target.value)
                if (Number.isFinite(v) && v >= 10) setBankroll(v)
              }}
              aria-label="Bankroll in USD"
              className="w-16 bg-transparent text-right font-mono text-[11px] tabular-nums text-fg focus:outline-none"
            />
          </label>

          <SegmentedControl<string>
            value={String(kellyFraction)}
            onChange={(v) => setKellyFraction(Number(v))}
            size="xs"
            options={[
              { value: '0.15', label: '0.15x K' },
              { value: '0.25', label: '0.25x K' },
              { value: '0.5', label: '0.50x K' },
            ]}
          />

          <button
            type="button"
            onClick={() => setApplyPropsOracle((prev) => !prev)}
            className={cn(
              'inline-flex h-7 items-center rounded-md border px-2.5 font-mono text-[11px] font-medium transition-colors duration-150',
              applyPropsOracle
                ? 'border-accent/40 bg-accent-soft text-accent'
                : 'border-hairline bg-surface text-fg-secondary hover:text-fg',
            )}
          >
            Props Auto-Adj: {applyPropsOracle ? 'ON' : 'OFF'}
          </button>

          <button
            type="button"
            onClick={() => cardQuery.refetch()}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-surface px-2.5 font-mono text-[11px] text-fg-secondary transition-colors duration-150 hover:border-strong hover:text-fg"
          >
            <RefreshCw className={cn('h-3 w-3', cardQuery.isFetching && 'animate-spin')} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* 4-Cell Hairline-Divided Stat Strip */}
      <section className="grid grid-cols-2 divide-y divide-hairline overflow-hidden rounded-lg border border-hairline bg-surface surface-inset lg:grid-cols-4 lg:divide-x lg:divide-y-0">
        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Actionable Bets
          </div>
          <div className="mt-1 font-mono text-[18px] font-semibold tabular-nums text-fg">
            {card ? card.bets_count : '—'}
          </div>
          <div className="font-mono text-[11px] tabular-nums text-fg-secondary">
            {card ? `${card.leans_count} leans · ${card.passed_count} passed` : 'Scanning slate'}
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Avg Bet EV%
          </div>
          <div className="mt-1 font-mono text-[18px] font-semibold tabular-nums text-emerald-600 dark:text-emerald-400">
            {card && card.bets_count > 0 ? `+${card.avg_bet_ev_pct.toFixed(1)}%` : '0.0%'}
          </div>
          <div className="font-mono text-[11px] text-fg-secondary">
            Vig-adjusted expected value
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Total Kelly Stake
          </div>
          <div className="mt-1 font-mono text-[18px] font-semibold tabular-nums text-fg">
            {card ? `${card.total_recommended_units.toFixed(2)}u` : '—'}
          </div>
          <div className="font-mono text-[11px] tabular-nums text-fg-secondary">
            {card ? `$${card.total_recommended_dollars.toFixed(0)} of $${card.bankroll.toFixed(0)} (max 2u/play)` : '—'}
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Graded Pre-Tip Ledger
          </div>
          <div className="mt-1 font-mono text-[18px] font-semibold tabular-nums text-fg">
            {combinedLedger && combinedLedger.decided_bets > 0
              ? `${combinedLedger.profit_units_1u >= 0 ? '+' : ''}${combinedLedger.profit_units_1u.toFixed(2)}u`
              : 'Awaiting Grades'}
          </div>
          <div className="font-mono text-[11px] tabular-nums text-fg-secondary">
            {combinedLedger && combinedLedger.decided_bets > 0
              ? `${combinedLedger.decided_bets} bets · CLV ${combinedLedger.avg_clv_pts !== null && combinedLedger.avg_clv_pts !== undefined ? `${combinedLedger.avg_clv_pts >= 0 ? '+' : ''}${combinedLedger.avg_clv_pts.toFixed(2)}pt` : '—'}`
              : 'Auto-graded 9:30 AM ET'}
          </div>
        </div>
      </section>

      {/* $1,000 Paper-Trading Bankroll Tracker */}
      <PaperTraderPanel
        ledger={paperLedger}
        autoLedger={card?.auto_paper_ledger}
        defaultDate={card?.date ?? new Date().toISOString().slice(0, 10)}
        isGrading={gradePaperMutation.isPending}
        onGradePending={handleGradePending}
        onAddManualBet={handleAddPaperBet}
        onDeleteBet={handleDeletePaperBet}
        onResetBankroll={handleResetPaperBankroll}
      />

      {/* Market Filter Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <SegmentedControl<MarketFilter>
          value={marketFilter}
          onChange={setMarketFilter}
          size="xs"
          options={[
            { value: 'ALL', label: 'All Markets' },
            { value: 'TOTALS_OU', label: 'Totals O/U' },
            { value: 'MONEYLINE', label: 'Healthy ML' },
            { value: 'SPREAD_ATS', label: 'Spread ATS' },
            { value: 'LIVE', label: 'Live & 2H' },
          ]}
        />
        <span className="font-mono text-[10.5px] text-fg-muted">
          Strike Totals at Open · Sides at T-15m · ML favors Kalshi limit on -220+
        </span>
      </div>

      {cardQuery.isError ? (
        <InlineError
          title="Failed to load Daily Bet Card"
          message={cardQuery.error instanceof Error ? cardQuery.error.message : undefined}
          onRetry={() => cardQuery.refetch()}
        />
      ) : (
        <>
          {/* Primary Actionable BET Grid */}
          <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
            <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
              <div className="flex items-center gap-2">
                <h2 className="text-[13px] font-semibold text-fg">Qualifying Matches to Bet On</h2>
                <span className="font-mono text-[11px] tabular-nums text-emerald-600 dark:text-emerald-400">
                  {filteredBets.length} strong {filteredBets.length === 1 ? 'play' : 'plays'}
                </span>
              </div>
              <span className="font-mono text-[10px] text-fg-muted">Sorted by EV%</span>
            </div>

            {filteredBets.length === 0 ? (
              <div className="px-4 py-6 text-center text-[13px] text-fg-secondary">
                No strong <span className="font-mono text-fg">BET</span> signals in this market filter right now. Passing negative-EV games preserves bankroll.
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-px bg-hairline lg:grid-cols-2">
                {filteredBets.map((sig) => (
                  <BetSignalCard
                    key={sig.signal_id}
                    sig={sig}
                    slateDate={card?.date}
                    onLogPaperBet={handleAddPaperBet}
                  />
                ))}
              </div>
            )}
          </section>

          {/* Secondary LEAN Plays */}
          {filteredLeans.length > 0 && (
            <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
              <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
                <div className="flex items-center gap-2">
                  <h2 className="text-[13px] font-semibold text-fg">Watchlist / Lean Edges</h2>
                  <span className="font-mono text-[11px] tabular-nums text-amber-600 dark:text-amber-400">
                    {filteredLeans.length} {filteredLeans.length === 1 ? 'lean' : 'leans'}
                  </span>
                </div>
                <span className="font-mono text-[10px] text-fg-muted">Wait for better line or T-15m starters</span>
              </div>
              <div className="grid grid-cols-1 gap-px bg-hairline lg:grid-cols-2">
                {filteredLeans.map((sig) => (
                  <BetSignalCard
                    key={sig.signal_id}
                    sig={sig}
                    slateDate={card?.date}
                    onLogPaperBet={handleAddPaperBet}
                  />
                ))}
              </div>
            </section>
          )}

          {/* Filtered Out / Pass Games Table */}
          <PassedSlateTable rows={card?.passed_games ?? []} />

          {/* Multi-Season OOT Backtest & Live Graded Bet History */}
          <BetHistoryAndBacktestPanel
            backtest={card?.backtest_summary}
            gradedBets={card?.recent_graded_bets}
          />

          {/* Concise Guardrails Strip */}
          <section className="rounded-lg border border-hairline bg-surface px-4 py-3 font-mono text-[11px] text-fg-secondary">
            <span className="font-semibold text-fg">Active Nested-OOT Guardrails: </span>
            Near-Open Totals O/U ≥ 4.0pt (59.8% / +14.1% ROI) · Healthy ML Underdogs PAR &lt; 8.0 &amp; edge ≥ 6pp (+20.9% ROI on Kalshi 1%) ·
            Shock ATS ≥ 3.0pt &amp; PAR &lt; 10.0 (56.0% / +7.0% ROI in 2025–27) · Steamed Totals &amp; Favorites ML downgraded to LEAN ·
            Live Q1–Q3 REGRESSION_BUY (+12.6pp / +17.2pp in 2027) &amp; 2H TRUST_80 (82.6%).
          </section>
        </>
      )}
    </div>
  )
}
