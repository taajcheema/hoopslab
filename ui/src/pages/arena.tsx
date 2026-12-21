import { useMemo, useState } from 'react'
import { Link } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { ArrowRight } from 'lucide-react'
import { fetchArena } from '@/lib/api'
import { fmtLogLoss, fmtSigned } from '@/lib/utils'
import { InlineError, SegmentedControl, StatusDot } from '@/components/ui'
import {
  Live48mLadderTable,
  PlayoffsLadderTable,
  RegSeasonLadderTable,
} from '@/components/arena-ladders'
import {
  DecisionTiersPanel,
  EspnBpiCheckTable,
  fmtArenaChampionShort,
} from '@/components/arena-panels'
import {
  BacktestMatrixSection,
  DecisionTreeLeafAuditTable,
} from '@/components/arena/backtest-matrix'
import {
  LiveRegressionArbCard,
  PeriodModelsLadderCard,
} from '@/components/arena/period-and-arb-panels'
import { MarketEvAndNonlinearSection } from '@/components/arena/v8-audit-panels'

type ArenaView = 'all' | 'locks' | 'backtest' | 'regseason' | 'v8_edges' | 'postseason' | 'bpi'

function fmtAccShort(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  const pct = val > 0 && val <= 1 ? val * 100 : val
  return `${pct.toFixed(1)}%`
}

export function ArenaPage() {
  const [view, setView] = useState<ArenaView>('all')

  const arenaQuery = useQuery({
    queryKey: ['arena'],
    queryFn: () => fetchArena(),
  })

  const data = arenaQuery.data

  const regChampRow = useMemo(() => {
    const rows = data?.regseason_ladder ?? []
    return (
      rows.find(
        (r) =>
          r.key === data?.active_champions?.regseason ||
          r.key === 'v8' ||
          r.key === 'regseason_v8' ||
          r.key === 'v7' ||
          r.key === 'regseason_v7',
      ) ?? rows[0]
    )
  }, [data])

  const marketChampRow = useMemo(() => {
    const rows = data?.regseason_ladder ?? []
    return rows.find(
      (r) =>
        r.key === data?.active_champions?.regseason_market ||
        r.key === 'v8_market' ||
        r.key === 'regseason_v8_market' ||
        r.key === 'v7_market' ||
        r.key === 'regseason_v7_market',
    )
  }, [data])

  const poChampRow = useMemo(() => {
    const rows = data?.playoffs_ladder ?? []
    return (
      rows.find(
        (r) =>
          r.key === data?.active_champions?.playoffs ||
          r.key === 'playoffs_v4' ||
          r.key === 'v4' ||
          r.key === 'playoffs_v3',
      ) ?? rows[0]
    )
  }, [data])

  const liveChampRow = useMemo(() => {
    const rows = data?.live_48m_ladder ?? []
    return (
      rows.find(
        (r) => r.key === data?.active_champions?.live_48m || r.key === 'live_48m_v3',
      ) ?? rows[0]
    )
  }, [data])

  const showLocks = view === 'all' || view === 'locks'
  const showBacktest = view === 'all' || view === 'backtest'
  const showReg = view === 'all' || view === 'regseason'
  const showV8Edges = view === 'all' || view === 'v8_edges'
  const showPost = view === 'all' || view === 'postseason'
  const showBpi = view === 'all' || view === 'bpi'

  return (
    <div className="space-y-5">
      {/* Compact Operational Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-[18px] font-semibold tracking-tight text-fg">
              Model Arena
            </h1>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-fg-secondary">
              <StatusDot tone="emerald" />
              <span>v8 Frontier Live</span>
            </span>
          </div>
          <p className="font-mono text-[11px] text-fg-muted">
            Zero Leakage · Pure-JSON Weights · Walk-Forward OOT Benchmarks
            {data?.as_of_date ? ` · as of ${data.as_of_date}` : ''}
          </p>
        </div>

        <SegmentedControl<ArenaView>
          value={view}
          onChange={setView}
          size="xs"
          options={[
            { value: 'all', label: 'All' },
            { value: 'locks', label: 'ULTRA / Locks' },
            { value: 'backtest', label: '25–27 Matrix' },
            { value: 'regseason', label: 'Reg Season' },
            { value: 'v8_edges', label: '1H/1Q & +EV' },
            { value: 'postseason', label: 'Playoffs & Live' },
            { value: 'bpi', label: 'BPI Check' },
          ]}
        />
      </div>

      {arenaQuery.isError && (
        <InlineError
          title="Unable to load Model Arena leaderboard"
          message={arenaQuery.error instanceof Error ? arenaQuery.error.message : undefined}
          onRetry={() => arenaQuery.refetch()}
        />
      )}

      {/* Flat Hairline-Divided Active Champions Strip */}
      <section
        aria-label="Active champion models"
        className="grid grid-cols-2 divide-y divide-hairline overflow-hidden rounded-lg border border-hairline bg-surface surface-inset lg:grid-cols-4 lg:divide-x lg:divide-y-0"
      >
        <ChampionCell
          kicker="RegSeason Champion"
          name={fmtArenaChampionShort(data?.active_champions?.regseason, 'RegSeason v8')}
          metric={
            regChampRow?.pooled_ll !== undefined
              ? `LL ${fmtLogLoss(regChampRow.pooled_ll)}`
              : 'LL 0.6006'
          }
          sub={
            regChampRow?.pooled_record
              ? `${regChampRow.pooled_record} · Pure Fundamental`
              : regChampRow?.oos27_acc !== undefined && regChampRow?.oos27_acc !== null
                ? `5,175/7,644 · 27 OOS ${fmtAccShort(regChampRow.oos27_acc)}`
                : '5,175/7,644 · 39f Zero Odds'
          }
          delta={regChampRow?.delta_vs_v1}
          to="/predict?version=v8"
        />
        <ChampionCell
          kicker="Shock Market Hybrid"
          name={fmtArenaChampionShort(data?.active_champions?.regseason_market, 'v8 Shock Market')}
          metric={
            marketChampRow?.pooled_ll !== undefined
              ? `LL ${fmtLogLoss(marketChampRow.pooled_ll)}`
              : 'LL 0.5938'
          }
          sub="-30.2 bps vs Vegas · Wins 6/6 GC"
          delta={marketChampRow?.delta_vs_v1}
          to="/predict?version=v8_market"
        />
        <ChampionCell
          kicker="Playoffs & Series"
          name={fmtArenaChampionShort(data?.active_champions?.playoffs, 'Playoffs v4')}
          metric={
            poChampRow?.series_acc !== undefined
              ? `${fmtAccShort(poChampRow.series_acc)} Series`
              : '75.0% Bo7'
          }
          sub={
            poChampRow?.pooled_ll !== undefined && poChampRow?.pooled_ll !== null
              ? `Pooled LL ${fmtLogLoss(poChampRow.pooled_ll)} · -424 bps vs G1`
              : '26f Exact DP · 90/120 Bo7'
          }
          to="/series?version=playoffs_v4"
        />
        <ChampionCell
          kicker="Live 48m & Regress"
          name={fmtArenaChampionShort(data?.active_champions?.live_48m, 'Live 48m v3')}
          metric={
            liveChampRow?.ho26_std5 !== undefined
              ? `LL ${fmtLogLoss(liveChampRow.ho26_std5)}`
              : '14p PowOU'
          }
          sub={
            liveChampRow?.ho26_acc !== undefined && liveChampRow?.ho26_acc !== null
              ? `HO26 ${fmtAccShort(liveChampRow.ho26_acc)} · BUY +12.6pp`
              : 'REGRESSION_BUY +12.6pp (v4 Held)'
          }
          to="/live"
        />
      </section>

      {/* Decision-Tree v2 Lock Engine */}
      {showLocks && (
        <div className="space-y-5">
          <DecisionTiersPanel
            fundamental={data?.decision_tiers?.fundamental_rs ?? []}
            marketAware={data?.decision_tiers?.market_aware_rs ?? []}
            playoffSeries={data?.decision_tiers?.playoff_series ?? []}
            isLoading={arenaQuery.isLoading}
          />
          {data?.backtest_2025_2027 && (
            <DecisionTreeLeafAuditTable backtest={data.backtest_2025_2027} />
          )}
        </div>
      )}

      {/* 2025-2027 Every-Game Walk-Forward Backtest Matrix */}
      {showBacktest && data?.backtest_2025_2027 && (
        <BacktestMatrixSection backtest={data.backtest_2025_2027} />
      )}

      {/* Regular Season Progression + Collapsible Layer-1 Families */}
      {showReg && (
        <RegSeasonLadderTable
          rows={data?.regseason_ladder ?? []}
          layer1={data?.layer1_families ?? []}
          activeRegSeason={data?.active_champions?.regseason}
          activeMarket={data?.active_champions?.regseason_market}
          isLoading={arenaQuery.isLoading}
        />
      )}

      {/* 1H/1Q Period Models + Live REGRESSION_BUY Arb + Nov–Jan +EV Pockets + Honest Nonlinear Audit */}
      {showV8Edges && (
        <div className="space-y-5">
          <PeriodModelsLadderCard data={data?.period_models_ladder} />
          <LiveRegressionArbCard data={data?.live_regression_arb} />
          <MarketEvAndNonlinearSection
            evPockets={data?.market_ev_pockets}
            nonlinearAudit={data?.nonlinear_reject_audit}
          />
        </div>
      )}

      {/* Playoffs & Best-of-7 Series Ladder + Live 48m Ladder */}
      {showPost && (
        <div className="space-y-5">
          <PlayoffsLadderTable
            rows={data?.playoffs_ladder ?? []}
            activePlayoffs={data?.active_champions?.playoffs}
            isLoading={arenaQuery.isLoading}
          />
          <Live48mLadderTable
            rows={data?.live_48m_ladder ?? []}
            activeLive={data?.active_champions?.live_48m}
            holdNote={data?.live_48m_hold_note}
            isLoading={arenaQuery.isLoading}
          />
        </div>
      )}

      {/* Live 2027 External Consensus Check */}
      {showBpi && (
        <EspnBpiCheckTable
          rows={data?.espn_bpi_top10 ?? []}
          isLoading={arenaQuery.isLoading}
        />
      )}
    </div>
  )
}

function ChampionCell({
  kicker,
  name,
  metric,
  sub,
  delta,
  to,
}: {
  kicker: string
  name: string
  metric: string
  sub: string
  delta?: number | null
  to: string
}) {
  const hasDelta = delta !== null && delta !== undefined && !Number.isNaN(delta)
  return (
    <Link
      to={to}
      className="group flex flex-col justify-between gap-1 px-4 py-3 transition-colors duration-150 hover:bg-hover"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
          {kicker}
        </span>
        <ArrowRight className="h-3 w-3 text-fg-muted opacity-0 transition-opacity duration-150 group-hover:opacity-100" />
      </div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="truncate text-[15px] font-semibold tracking-tight text-fg">{name}</span>
        <span className="shrink-0 tabular-mono text-[12px] font-medium text-accent">{metric}</span>
      </div>
      <div className="flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-fg-secondary">
        <span className="truncate">{sub}</span>
        {hasDelta && (
          <span
            className={
              delta < 0
                ? 'shrink-0 text-emerald-600 dark:text-emerald-400'
                : 'shrink-0 text-fg-muted'
            }
          >
            {Math.abs(delta) >= 1 ? `${fmtSigned(delta, 1)} bps` : fmtSigned(delta, 4)}
          </span>
        )}
      </div>
    </Link>
  )
}
