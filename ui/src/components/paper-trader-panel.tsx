import { useState } from 'react'
import { CheckCircle2, Download, Plus, RefreshCw, RotateCcw, Trash2 } from 'lucide-react'
import type { AutoPaperLedgerPayload } from '@/lib/bet-types'
import {
  computePaperStats,
  DEFAULT_PAPER_BANKROLL,
  type PaperBetEntry,
  type PaperLedgerState,
  type PaperOddsFormat,
} from '@/lib/paper-ledger'
import { SegmentedControl } from '@/components/ui'
import { cn } from '@/lib/utils'

type PaperViewMode = 'auto' | 'manual'

export function PaperTraderPanel({
  ledger,
  autoLedger,
  defaultDate,
  isGrading,
  onGradePending,
  onAddManualBet,
  onDeleteBet,
  onResetBankroll,
}: {
  ledger: PaperLedgerState
  autoLedger?: AutoPaperLedgerPayload | null
  defaultDate: string
  isGrading: boolean
  onGradePending: () => void
  onAddManualBet: (entry: PaperBetEntry) => void
  onDeleteBet: (id: string) => void
  onResetBankroll: (startAmount: number) => void
}) {
  const [viewMode, setViewMode] = useState<PaperViewMode>(
    autoLedger ? 'auto' : 'manual',
  )
  const manualStats = computePaperStats(ledger)
  const isAuto = viewMode === 'auto' && Boolean(autoLedger)
  const s = isAuto && autoLedger
    ? {
        currentBankroll: autoLedger.summary.current_bankroll,
        pendingExposure: autoLedger.summary.pending_exposure,
        availableCash: autoLedger.summary.available_cash,
        realizedPnl: autoLedger.summary.realized_pnl,
        roiPct: autoLedger.summary.roi_pct,
        wins: autoLedger.summary.wins,
        losses: autoLedger.summary.losses,
        pushes: autoLedger.summary.pushes,
        pendingCount: autoLedger.summary.pending_count,
        settledCount: autoLedger.summary.settled_count,
        avgClvPts: autoLedger.summary.avg_clv_pts,
        avgClvPp: autoLedger.summary.avg_clv_pp,
        maxDdPct: autoLedger.summary.max_dd_pct,
        circuitBreakerTripped: autoLedger.summary.circuit_breaker_tripped,
        graduationPct: autoLedger.summary.graduation_pct,
        graduationPassed: autoLedger.summary.graduation_passed,
      }
    : manualStats
  const stats = s
  const [showManual, setShowManual] = useState(false)
  const [awayAbbr, setAwayAbbr] = useState('DEN')
  const [homeAbbr, setHomeAbbr] = useState('GSW')
  const [market, setMarket] = useState('MONEYLINE')
  const [pickTeam, setPickTeam] = useState('GSW')
  const [lineStr, setLineStr] = useState('')
  const [oddsFormat, setOddsFormat] = useState<PaperOddsFormat>('kalshi_cents')
  const [fillPrice, setFillPrice] = useState('35')
  const [stake, setStake] = useState('10')

  function handleExportJson() {
    const blob = new Blob([JSON.stringify(ledger, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `hoopslab-paper-ledger-${defaultDate}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  function handleManualSubmit(e: React.FormEvent) {
    e.preventDefault()
    const fill = Number(fillPrice)
    const stk = Number(stake)
    if (!Number.isFinite(fill) || !Number.isFinite(stk) || stk <= 0) return
    const parsedLine = lineStr.trim() !== '' ? Number(lineStr) : null
    const pickUp = pickTeam.trim().toUpperCase()
    const pickLabel =
      market === 'TOTALS_OU' && parsedLine !== null
        ? `${pickUp} ${parsedLine}`
        : market === 'SPREAD_ATS' && parsedLine !== null
          ? `${pickUp} ${parsedLine > 0 ? `+${parsedLine}` : parsedLine}`
          : oddsFormat === 'kalshi_cents'
            ? `${pickUp} YES (${fill}c)`
            : `${pickUp} ML (${fill > 0 ? `+${fill}` : fill})`

    onAddManualBet({
      id: `paper_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      created_at: new Date().toISOString(),
      event_id: '',
      game_date: defaultDate,
      home_abbr: homeAbbr.trim().toUpperCase(),
      away_abbr: awayAbbr.trim().toUpperCase(),
      market,
      pick_team: pickUp,
      pick_label: pickLabel,
      line: parsedLine,
      odds_format: oddsFormat,
      fill_price: fill,
      stake_dollars: Math.round(stk * 100) / 100,
      model_ev_pct: 0,
      venue: oddsFormat === 'kalshi_cents' ? 'Kalshi Limit' : 'Sportsbook',
      status: 'pending',
      pnl_dollars: null,
      clv_value: null,
      clv_unit: null,
      final_score_label: null,
    })
    setShowManual(false)
  }

  return (
    <section
      aria-label="Paper Trading Bankroll Tracker"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-[13px] font-semibold text-fg">
            $1,000 Paper-Trading Bankroll Tracker
          </h2>
          <span className="rounded-sm border border-accent/35 bg-accent-soft px-1.5 py-0.5 font-mono text-[10px] font-medium text-accent">
            Phase 1 Audit
          </span>
          {stats.circuitBreakerTripped && (
            <span className="rounded-sm border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-rose-600 dark:text-rose-400">
              -20% STOP-LOSS PAUSE
            </span>
          )}
          {stats.graduationPassed && (
            <span className="inline-flex items-center gap-1 rounded-sm border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-600 dark:text-emerald-400">
              <CheckCircle2 className="h-3 w-3" />
              <span>50-Bet Gate Passed</span>
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {autoLedger && (
            <SegmentedControl<PaperViewMode>
              value={viewMode}
              onChange={setViewMode}
              size="xs"
              options={[
                { value: 'auto', label: 'Auto-Bot ($1k)' },
                { value: 'manual', label: `My Fills (${ledger.bets.length})` },
              ]}
            />
          )}
          {!isAuto && (
            <>
              <button
                type="button"
                onClick={() => setShowManual((v) => !v)}
                className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-elevated px-2 font-mono text-[11px] text-fg transition-colors duration-150 hover:border-strong"
              >
                <Plus className="h-3 w-3" />
                <span>Manual Fill</span>
              </button>
              <button
                type="button"
                onClick={onGradePending}
                disabled={isGrading || manualStats.pendingCount === 0}
                className="inline-flex h-7 items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 font-mono text-[11px] font-medium text-emerald-700 transition-opacity duration-150 hover:opacity-90 disabled:opacity-45 dark:text-emerald-400"
              >
                <RefreshCw className={cn('h-3 w-3', isGrading && 'animate-spin')} />
                <span>Auto-Grade ({manualStats.pendingCount})</span>
              </button>
              <button
                type="button"
                onClick={handleExportJson}
                title="Export paper ledger JSON backup"
                className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-surface px-2 font-mono text-[11px] text-fg-secondary hover:text-fg"
              >
                <Download className="h-3 w-3" />
                <span className="hidden sm:inline">Export</span>
              </button>
              <button
                type="button"
                onClick={() => onResetBankroll(DEFAULT_PAPER_BANKROLL)}
                title="Reset virtual bankroll to $1,000"
                className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-surface px-2 font-mono text-[11px] text-fg-muted hover:text-rose-500"
              >
                <RotateCcw className="h-3 w-3" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* 4-Metric Bankroll & Graduation Strip */}
      <div className="grid grid-cols-2 divide-y divide-hairline border-b border-hairline lg:grid-cols-4 lg:divide-x lg:divide-y-0">
        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Paper Bankroll
          </div>
          <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-[18px] font-semibold text-fg">
              ${stats.currentBankroll.toFixed(2)}
            </span>
            <span
              className={cn(
                'text-[11px] font-medium',
                stats.realizedPnl > 0
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : stats.realizedPnl < 0
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-fg-muted',
              )}
            >
              {stats.realizedPnl >= 0 ? '+' : ''}${stats.realizedPnl.toFixed(2)}
            </span>
          </div>
          <div className="font-mono text-[10.5px] tabular-nums text-fg-muted">
            Avail ${stats.availableCash.toFixed(0)} · Open ${stats.pendingExposure.toFixed(0)}
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Record &amp; ROI
          </div>
          <div className="mt-1 font-mono text-[18px] font-semibold tabular-nums text-fg">
            {stats.wins}-{stats.losses}
            {stats.pushes > 0 ? `-${stats.pushes}` : ''}
          </div>
          <div className="font-mono text-[10.5px] tabular-nums text-fg-secondary">
            ROI:{' '}
            {stats.roiPct !== null
              ? `${stats.roiPct >= 0 ? '+' : ''}${stats.roiPct.toFixed(1)}%`
              : '—'}{' '}
            · MaxDD {stats.maxDdPct.toFixed(1)}%
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Real-Fill CLV
          </div>
          <div className="mt-1 font-mono text-[16px] font-semibold tabular-nums text-fg">
            {stats.avgClvPp !== null
              ? `${stats.avgClvPp >= 0 ? '+' : ''}${stats.avgClvPp.toFixed(1)} pp`
              : stats.avgClvPts !== null
                ? `${stats.avgClvPts >= 0 ? '+' : ''}${stats.avgClvPts.toFixed(2)} pt`
                : '—'}
          </div>
          <div className="font-mono text-[10.5px] text-fg-muted">
            Target: &gt;+1.5pp ML or &gt;+0.5pt O/U
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            <span>50-Bet Graduation</span>
            <span className="tabular-nums text-fg">{stats.settledCount}/50</span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-elevated">
            <div
              className="h-full bg-accent transition-all duration-300"
              style={{ width: `${stats.graduationPct}%` }}
            />
          </div>
          <div className="mt-1.5 font-mono text-[10px] text-fg-muted">
            Pass: 50+ bets · CLV &gt; 0 · ROI &gt; 0
          </div>
        </div>
      </div>

      {/* Optional Manual Paper Fill Bar */}
      {!isAuto && showManual && (
        <form
          onSubmit={handleManualSubmit}
          className="flex flex-wrap items-end gap-2 border-b border-hairline bg-elevated/40 px-3.5 py-3 font-mono text-[11px]"
        >
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Away</span>
            <input
              value={awayAbbr}
              onChange={(e) => setAwayAbbr(e.target.value)}
              className="h-7 w-14 rounded-sm border border-hairline bg-surface px-2 uppercase text-fg"
              required
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Home</span>
            <input
              value={homeAbbr}
              onChange={(e) => setHomeAbbr(e.target.value)}
              className="h-7 w-14 rounded-sm border border-hairline bg-surface px-2 uppercase text-fg"
              required
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Market</span>
            <select
              value={market}
              onChange={(e) => setMarket(e.target.value)}
              className="h-7 rounded-sm border border-hairline bg-surface px-2 text-fg"
            >
              <option value="MONEYLINE">ML / Kalshi</option>
              <option value="TOTALS_OU">Totals O/U</option>
              <option value="SPREAD_ATS">Spread ATS</option>
              <option value="LIVE_48M">Live 48m</option>
              <option value="SECOND_HALF">2H Halftime</option>
            </select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Pick (Team/OVER/UNDER)</span>
            <input
              value={pickTeam}
              onChange={(e) => setPickTeam(e.target.value)}
              className="h-7 w-20 rounded-sm border border-hairline bg-surface px-2 uppercase text-fg"
              required
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Line (opt)</span>
            <input
              value={lineStr}
              onChange={(e) => setLineStr(e.target.value)}
              placeholder="235.5"
              className="h-7 w-16 rounded-sm border border-hairline bg-surface px-2 text-fg"
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Format</span>
            <select
              value={oddsFormat}
              onChange={(e) => setOddsFormat(e.target.value as PaperOddsFormat)}
              className="h-7 rounded-sm border border-hairline bg-surface px-2 text-fg"
            >
              <option value="kalshi_cents">Kalshi ¢</option>
              <option value="american">American</option>
            </select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Fill Price</span>
            <input
              type="number"
              step="0.5"
              value={fillPrice}
              onChange={(e) => setFillPrice(e.target.value)}
              className="h-7 w-16 rounded-sm border border-hairline bg-surface px-2 text-fg"
              required
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] text-fg-muted">Stake $</span>
            <input
              type="number"
              min="1"
              step="1"
              value={stake}
              onChange={(e) => setStake(e.target.value)}
              className="h-7 w-16 rounded-sm border border-hairline bg-surface px-2 text-fg"
              required
            />
          </label>
          <button
            type="submit"
            className="h-7 rounded-md bg-accent px-3 text-[11px] font-medium text-white hover:opacity-90"
          >
            Log Fill
          </button>
        </form>
      )}

      {/* Paper Bets Table */}
      {(isAuto ? (autoLedger?.trades.length ?? 0) : ledger.bets.length) === 0 ? (
        <div className="px-4 py-4 text-[12px] text-fg-secondary">
          {isAuto
            ? 'Auto-Bot is armed (Flat 1% = $10/bet · max 5%/day · Kalshi bid+1¢ limit fills). It automatically logs qualifying BETs 4x/day via GitHub Actions and live REGRESSION_BUY triggers, then grades every morning at 6:30 AM PT.'
            : 'No manual paper fills logged yet. Click Paper Bet on any signal card below (or Manual Fill above) with the live Kalshi ¢ or sportsbook price you see — scores & CLV auto-grade once games finish.'}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                <th className="px-3 py-2">Date</th>
                <th className="px-3 py-2">Matchup</th>
                <th className="px-3 py-2">Play &amp; Real Fill</th>
                <th className="px-3 py-2 text-right">Stake</th>
                <th className="px-3 py-2 text-right">CLV</th>
                <th className="px-3 py-2 text-right">Result</th>
                <th className="px-3 py-2 text-right">P&amp;L</th>
                {!isAuto && <th className="w-8 px-2 py-2" />}
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline font-mono text-[11.5px] tabular-nums">
              {(isAuto ? autoLedger?.trades ?? [] : ledger.bets).map((b) => (
                <tr key={b.id} className="hover:bg-hover">
                  <td className="px-3 py-2 text-fg-muted">{b.game_date}</td>
                  <td className="px-3 py-2 text-fg">
                    {b.final_score_label ?? `${b.away_abbr} @ ${b.home_abbr}`}
                  </td>
                  <td className="px-3 py-2">
                    <span className="font-medium text-fg">{b.pick_label}</span>
                    <span className="ml-1.5 text-[10px] text-fg-muted">
                      @{' '}
                      {b.odds_format === 'kalshi_cents'
                        ? `${b.fill_price}¢`
                        : b.fill_price > 0
                          ? `+${b.fill_price}`
                          : b.fill_price}{' '}
                      ({b.venue})
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right text-fg-secondary">
                    ${b.stake_dollars.toFixed(0)}
                  </td>
                  <td className="px-3 py-2 text-right text-fg-muted">
                    {b.clv_value !== null
                      ? `${b.clv_value >= 0 ? '+' : ''}${b.clv_value.toFixed(1)}${b.clv_unit ?? ''}`
                      : '—'}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-2 text-right font-semibold uppercase',
                      b.status === 'win'
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : b.status === 'loss'
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-fg-muted',
                    )}
                  >
                    {b.status}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-2 text-right font-medium',
                      (b.pnl_dollars ?? 0) > 0
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : (b.pnl_dollars ?? 0) < 0
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-fg-muted',
                    )}
                  >
                    {b.pnl_dollars !== null
                      ? `${b.pnl_dollars >= 0 ? '+' : ''}$${b.pnl_dollars.toFixed(2)}`
                      : '—'}
                  </td>
                  {!isAuto && (
                    <td className="px-2 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => onDeleteBet(b.id)}
                        aria-label="Delete paper bet"
                        className="text-fg-muted hover:text-rose-500"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
