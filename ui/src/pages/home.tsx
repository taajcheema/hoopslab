import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { ArrowRight, ArrowUpDown, Lock, Search } from 'lucide-react'
import { getBetCard, getRankings, getScorecard, getSlate } from '@/lib/api'
import type { ConferenceType, ScorecardRow, TeamRankingRow } from '@/lib/types'
import {
  cn,
  fmtDkLineMove,
  fmtLogLoss,
  fmtNum,
  fmtPct,
  fmtRestTag,
  fmtSigned,
  fmtSpread,
} from '@/lib/utils'
import {
  InlineError,
  SegmentedControl,
  SegmentedPowerBar,
  SkeletonTableRows,
  StatusDot,
  SteamBadge,
  TeamDot,
} from '@/components/ui'
import { DecisionTierBadge, isHighConvictionTier } from '@/components/decision-tier-badge'
import { SlateV10Pills } from '@/components/predict-v10-panels'
import { HomeBetHighlightStrip } from '@/components/bet-card-panels'

type ConfFilter = 'All' | ConferenceType
type SlateModelVersion = 'v10' | 'v10_market' | 'v8' | 'v7'
type SortKey =
  | 'rank'
  | 'wins'
  | 'adj_ortg'
  | 'adj_drtg'
  | 'adj_net'
  | 'playoff_top8_net'
  | 'champ_pct'

function pickPrimaryRow(rows?: ScorecardRow[]): ScorecardRow | undefined {
  if (!rows || rows.length === 0) return undefined
  return rows.find((r) => !r.is_benchmark) ?? rows[0]
}

export function HomePage() {
  const navigate = useNavigate()
  const [confFilter, setConfFilter] = useState<ConfFilter>('All')
  const [slateVersion, setSlateVersion] = useState<SlateModelVersion>('v10')
  const [search, setSearch] = useState('')
  const [sortKey, setSortKey] = useState<SortKey>('rank')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc')

  const rankingsQuery = useQuery({
    queryKey: ['rankings'],
    queryFn: () => getRankings(),
  })

  const slateQuery = useQuery({
    queryKey: ['slate', slateVersion],
    queryFn: () => getSlate(slateVersion),
    retry: false,
  })

  const scorecardQuery = useQuery({
    queryKey: ['scorecard'],
    queryFn: () => getScorecard(),
    retry: false,
  })

  const betCardQuery = useQuery({
    queryKey: ['bet-card-home'],
    queryFn: () => getBetCard({ applyPropsOracle: true, bankroll: 1000, kellyFraction: 0.25 }),
    retry: false,
  })

  const teamsMap = useMemo(() => {
    const map = new Map<string, TeamRankingRow>()
    for (const row of rankingsQuery.data?.rankings ?? []) {
      map.set(row.team_id, row)
    }
    return map
  }, [rankingsQuery.data])

  const filteredRankings = useMemo(() => {
    const rows = rankingsQuery.data?.rankings ?? []
    const q = search.trim().toLowerCase()
    const filtered = rows.filter((t) => {
      if (confFilter !== 'All' && t.conf !== confFilter) return false
      if (!q) return true
      return (
        t.name.toLowerCase().includes(q) ||
        t.abbr.toLowerCase().includes(q) ||
        t.short.toLowerCase().includes(q)
      )
    })

    const sorted = [...filtered].sort((a, b) => {
      const mul = sortDir === 'asc' ? 1 : -1
      switch (sortKey) {
        case 'rank':
          return (a.rank - b.rank) * mul
        case 'wins':
          return (a.wins / Math.max(1, a.wins + a.losses) - b.wins / Math.max(1, b.wins + b.losses)) * mul
        case 'adj_ortg':
          return (a.adj_ortg - b.adj_ortg) * mul
        case 'adj_drtg':
          return (a.adj_drtg - b.adj_drtg) * mul
        case 'adj_net':
          return (a.adj_net - b.adj_net) * mul
        case 'playoff_top8_net':
          return (a.playoff_top8_net - b.playoff_top8_net) * mul
        case 'champ_pct':
          return ((a.champ_pct ?? -1) - (b.champ_pct ?? -1)) * mul
      }
    })
    return sorted
  }, [rankingsQuery.data, confFilter, search, sortKey, sortDir])

  function handleSort(key: SortKey) {
    if (sortKey === key) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'))
    } else {
      setSortKey(key)
      setSortDir(key === 'rank' || key === 'adj_drtg' ? 'asc' : 'desc')
    }
  }

  const sc = scorecardQuery.data
  const regPrimary = pickPrimaryRow(sc?.regseason_holdout_2026)
  const poPrimary =
    pickPrimaryRow(sc?.playoffs_holdout_2026) ?? pickPrimaryRow(sc?.playoffs_pooled)
  const livePrimary = pickPrimaryRow(sc?.live_48m_holdout_2026)
  const fwdPrimary = pickPrimaryRow(sc?.forward_2027_oos)

  const slateGames = slateQuery.data?.games ?? []

  return (
    <div className="space-y-5">
      {/* Compact ~52px Operational Command Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-[18px] font-semibold tracking-tight text-fg">
            NBA Command Center
          </h1>
          <div className="inline-flex items-center gap-2 font-mono text-[11px] text-fg-secondary">
            <StatusDot tone="emerald" />
            <span>2026–27 LIVE</span>
            <span className="text-fg-muted">·</span>
            <span>RegSeason v10 + Playoffs v5</span>
            {rankingsQuery.data?.as_of_date && (
              <>
                <span className="hidden text-fg-muted sm:inline">·</span>
                <span className="hidden text-fg-muted sm:inline">
                  as of {rankingsQuery.data.as_of_date}
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Link
            to="/bets"
            className="inline-flex h-8 items-center rounded-md border border-emerald-500/35 bg-emerald-500/10 px-3 text-[12px] font-medium text-emerald-700 transition-colors duration-150 hover:bg-emerald-500/15 dark:text-emerald-400"
          >
            Bet Card{betCardQuery.data && betCardQuery.data.bets_count > 0 ? ` (${betCardQuery.data.bets_count})` : ''}
          </Link>
          <Link
            to="/playoffs"
            className="inline-flex h-8 items-center rounded-md border border-hairline bg-surface px-3 text-[12px] font-medium text-fg transition-[background-color,border-color] duration-150 hover:border-strong hover:bg-hover"
          >
            Playoffs 10k
          </Link>
          <Link
            to="/predict"
            className="inline-flex h-8 items-center gap-1.5 rounded-md bg-accent px-3 text-[12px] font-medium text-white transition-opacity duration-150 hover:opacity-90"
          >
            <span>Predict Matchup</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {/* Single Flat Hairline-Divided 4-Metric Stat Strip */}
      <section
        aria-label="Model validation metrics"
        className="grid grid-cols-2 divide-y divide-hairline overflow-hidden rounded-lg border border-hairline bg-surface surface-inset lg:grid-cols-4 lg:divide-x lg:divide-y-0"
      >
        <StatStripCell
          label="RegSeason OOT LL"
          value={regPrimary ? fmtLogLoss(regPrimary.log_loss) : '—'}
          delta={regPrimary?.delta_ll_vs_bench}
          meta={
            regPrimary
              ? `${regPrimary.accuracy_pct.toFixed(1)}% acc · ${regPrimary.n_games}g`
              : '2026 holdout'
          }
          to="/scorecard"
        />
        <StatStripCell
          label="Playoffs OOT LL"
          value={poPrimary ? fmtLogLoss(poPrimary.log_loss) : '—'}
          delta={poPrimary?.delta_ll_vs_bench}
          meta={
            poPrimary
              ? `${poPrimary.accuracy_pct.toFixed(1)}% acc · ${poPrimary.n_games}g`
              : '2026 playoff holdout'
          }
          to="/scorecard"
        />
        <StatStripCell
          label="Live 48m Lock"
          value={livePrimary ? fmtLogLoss(livePrimary.log_loss) : '—'}
          delta={livePrimary?.delta_ll_vs_bench}
          meta={
            livePrimary
              ? `${livePrimary.accuracy_pct.toFixed(1)}% acc · 3PT+Foul`
              : '48m in-game holdout'
          }
          to="/live"
        />
        <StatStripCell
          label="2026–27 Unseen OOS"
          value={fwdPrimary ? fmtLogLoss(fwdPrimary.log_loss) : '—'}
          delta={fwdPrimary?.delta_ll_vs_bench}
          meta={
            fwdPrimary
              ? `${fwdPrimary.accuracy_pct.toFixed(1)}% acc · ${fwdPrimary.n_games}g live`
              : 'Forward season log'
          }
          to="/scorecard"
        />
      </section>

      {/* Top Positive-EV Matches to Bet On */}
      <HomeBetHighlightStrip card={betCardQuery.data} />

      {/* Tonight's Slate Strip (gracefully hides when off-day / no games) */}
      {slateGames.length > 0 && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2">
            <div className="flex items-center gap-2">
              <h2 className="text-[13px] font-semibold text-fg">Tonight&apos;s Slate</h2>
              <span className="font-mono text-[11px] tabular-nums text-fg-muted">
                {slateGames.length} {slateGames.length === 1 ? 'game' : 'games'}
                {slateQuery.data?.as_of_date ? ` · ${slateQuery.data.as_of_date}` : ''}
              </span>
            </div>
            <div className="flex items-center gap-2.5">
              <SegmentedControl<SlateModelVersion>
                value={slateVersion}
                onChange={setSlateVersion}
                size="xs"
                options={[
                  { value: 'v10', label: 'v10' },
                  { value: 'v10_market', label: 'v10 Mkt' },
                  { value: 'v8', label: 'v8' },
                  { value: 'v7', label: 'v7' },
                ]}
              />
              <Link
                to="/live"
                className="inline-flex items-center gap-1 font-mono text-[11px] text-fg-secondary transition-colors duration-150 hover:text-fg"
              >
                <span>Live 48m</span>
                <ArrowRight className="h-3 w-3" />
              </Link>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-px bg-hairline sm:grid-cols-2 lg:grid-cols-3">
            {slateGames.slice(0, 12).map((g, idx) => {
              const homeTeam = teamsMap.get(g.home_team)
              const awayTeam = teamsMap.get(g.away_team)
              const homeAbbr = g.home_abbr ?? homeTeam?.abbr ?? g.home_team.toUpperCase()
              const awayAbbr = g.away_abbr ?? awayTeam?.abbr ?? g.away_team.toUpperCase()
              const favoredHome = g.win_prob_home >= 0.5
              const totalOut = (g.home_out_count ?? 0) + (g.away_out_count ?? 0)
              const kalshiDelta =
                g.steam?.market_home_prob !== null && g.steam?.market_home_prob !== undefined
                  ? (g.win_prob_home - g.steam.market_home_prob) * 100
                  : null
              const dkMove = fmtDkLineMove(
                g.dk_open_spread,
                g.dk_close_spread,
                homeAbbr,
                awayAbbr,
              )
              const awayRest = fmtRestTag(g.away_rest_days, g.away_b2b)
              const homeRest = fmtRestTag(g.home_rest_days, g.home_b2b)
              const awayStarters = g.confirmed_starters_away ?? []
              const homeStarters = g.confirmed_starters_home ?? []
              const hasStarters = awayStarters.length > 0 || homeStarters.length > 0
              const startersTooltip = hasStarters
                ? [
                    awayStarters.length > 0 ? `${awayAbbr}: ${awayStarters.join(', ')}` : null,
                    homeStarters.length > 0 ? `${homeAbbr}: ${homeStarters.join(', ')}` : null,
                    g.officials && g.officials.length > 0
                      ? `Refs: ${g.officials.join(', ')}`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(' | ')
                : undefined

              const fhProbHome = g.first_half_prob_home ?? g.first_half?.win_prob_home ?? null
              const fhMarginHome = g.first_half_margin_home ?? g.first_half?.fair_margin_home ?? null
              const fhTier = g.first_half_tier ?? g.first_half?.tier ?? null
              const hasFirstHalf =
                (typeof fhProbHome === 'number' && !Number.isNaN(fhProbHome)) ||
                (typeof fhMarginHome === 'number' && !Number.isNaN(fhMarginHome))
              const fhFavHome =
                typeof fhProbHome === 'number'
                  ? fhProbHome >= 0.5
                  : typeof fhMarginHome === 'number'
                    ? fhMarginHome >= 0
                    : favoredHome
              const fhPickAbbr = fhFavHome ? homeAbbr : awayAbbr
              const fhPickProb =
                typeof fhProbHome === 'number' ? (fhFavHome ? fhProbHome : 1 - fhProbHome) : null
              const fhPickLine =
                typeof fhMarginHome === 'number'
                  ? Math.abs(fhMarginHome) < 0.05
                    ? 'PK'
                    : `-${Math.abs(fhMarginHome).toFixed(1)}`
                  : null
              const isFhTrust = typeof fhTier === 'string' && fhTier.toUpperCase().includes('TRUST')
              const versionQs =
                slateVersion !== 'v10' ? `&version=${encodeURIComponent(slateVersion)}` : ''

              return (
                <Link
                  key={g.game_id ?? `${g.away_team}-${g.home_team}-${idx}`}
                  to={`/predict?away=${encodeURIComponent(g.away_team)}&home=${encodeURIComponent(g.home_team)}${versionQs}`}
                  className="group flex flex-col justify-between gap-2 bg-surface px-3.5 py-2.5 transition-colors duration-150 hover:bg-hover"
                >
                  {/* Top Row: Matchup + Conviction Tier / Pre-Tip Lock */}
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5 text-[13px] font-medium text-fg">
                      <TeamDot color={g.away_color ?? awayTeam?.color} size="xs" />
                      <span className={cn(!favoredHome ? 'text-fg' : 'text-fg-secondary')}>
                        {awayAbbr}
                      </span>
                      <span className="font-mono text-[11px] text-fg-muted">@</span>
                      <TeamDot color={g.home_color ?? homeTeam?.color} size="xs" />
                      <span className={cn(favoredHome ? 'text-fg' : 'text-fg-secondary')}>
                        {homeAbbr}
                      </span>
                      {g.is_national_tv && (
                        <span className="rounded-sm border border-hairline bg-elevated px-1 py-0.5 font-mono text-[9px] font-medium uppercase tracking-wider text-fg-secondary">
                          NAT TV
                        </span>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      {g.bet_action === 'BET' && g.bet_pick_label && (
                        <span
                          title={`Positive-EV play (${g.bet_ev_pct !== null && g.bet_ev_pct !== undefined ? `+${g.bet_ev_pct.toFixed(1)}% EV` : 'BET'})`}
                          className="inline-flex items-center gap-1 rounded-sm border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-400"
                        >
                          BET {g.bet_pick_label}
                        </span>
                      )}
                      {g.pretip_locked && (
                        <span
                          title="Frozen immutable pre-tip snapshot locked"
                          className="inline-flex items-center gap-1 rounded-sm border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] font-medium uppercase tracking-wider text-emerald-700 dark:text-emerald-400"
                        >
                          <Lock className="h-2.5 w-2.5" />
                          <span>Locked</span>
                        </span>
                      )}
                      {isHighConvictionTier(g.decision_tier) && (
                        <DecisionTierBadge decisionTier={g.decision_tier} variant="compact" />
                      )}
                      <SteamBadge steam={g.steam} />
                    </div>
                  </div>

                  {/* Middle Row: Win% + Fair Margin ± σ_i */}
                  <div className="flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
                    <div className="flex items-center gap-2">
                      <span className="font-medium text-fg">
                        {favoredHome ? homeAbbr : awayAbbr}{' '}
                        {fmtPct(favoredHome ? g.win_prob_home : g.win_prob_away, 1)}
                      </span>
                      {kalshiDelta !== null && (
                        <span
                          className={cn(
                            Math.abs(kalshiDelta) >= 4
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : 'text-fg-muted',
                          )}
                        >
                          vs Mkt {fmtSigned(kalshiDelta, 1, 'pp')}
                        </span>
                      )}
                    </div>

                    <span className="text-fg-secondary">
                      {fmtSpread(g.fair_spread_home, homeAbbr, awayAbbr)}
                      {typeof g.sigma_margin === 'number' && !Number.isNaN(g.sigma_margin) && (
                        <span className="ml-1 text-[10px] text-fg-muted">
                          ±{g.sigma_margin.toFixed(1)}
                        </span>
                      )}
                    </span>
                  </div>

                  {/* v10 O/U Total & Live Props Oracle Pills */}
                  <SlateV10Pills game={g} />

                  {/* Bottom Row: 1H Pill, DK Open->Close Move, Rest (1d vs B2B), Starters, Injuries */}
                  <div className="flex items-center justify-between gap-2 border-t border-hairline/60 pt-1.5 font-mono text-[10px] tabular-nums text-fg-muted">
                    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5">
                      {hasFirstHalf && (
                        <span
                          title={
                            fhTier
                              ? `1H Starter-Dominance projection (${fhTier})`
                              : '1H Starter-Dominance projection'
                          }
                          className={cn(
                            'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[9.5px] font-medium',
                            isFhTrust
                              ? 'border-accent/35 bg-accent-soft text-accent'
                              : 'border-hairline bg-elevated text-fg-secondary',
                          )}
                        >
                          <span>1H</span>
                          <span className="text-fg">{fhPickAbbr}</span>
                          {fhPickProb !== null && <span>{fmtPct(fhPickProb, 0)}</span>}
                          {fhPickLine && <span className="opacity-80">({fhPickLine})</span>}
                        </span>
                      )}
                      {dkMove && (
                        <span
                          className={cn(
                            'truncate',
                            dkMove.moved && Math.abs(dkMove.deltaPts ?? 0) >= 1.5
                              ? 'font-medium text-accent'
                              : 'text-fg-secondary',
                          )}
                          title={dkMove.moved ? 'DraftKings Open → Close line move' : 'DraftKings closing spread'}
                        >
                          DK {dkMove.text}
                        </span>
                      )}
                      {(awayRest || homeRest) && (
                        <span>
                          <span className={cn(awayRest === 'B2B' && 'font-medium text-amber-600 dark:text-amber-400')}>
                            {awayRest ?? '—'}
                          </span>
                          <span className="mx-0.5 opacity-60">vs</span>
                          <span className={cn(homeRest === 'B2B' && 'font-medium text-amber-600 dark:text-amber-400')}>
                            {homeRest ?? '—'}
                          </span>
                        </span>
                      )}
                      {hasStarters && (
                        <span title={startersTooltip} className="text-fg-secondary">
                          {awayStarters.length}/{homeStarters.length} ST
                        </span>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      {!awayRest && !homeRest && (g.away_b2b || g.home_b2b) && (
                        <span className="text-amber-600 dark:text-amber-400">B2B</span>
                      )}
                      {totalOut > 0 && (
                        <span className="text-rose-600 dark:text-rose-400">{totalOut} OUT</span>
                      )}
                      <ArrowRight className="h-3 w-3 opacity-0 transition-opacity duration-150 group-hover:opacity-100" />
                    </div>
                  </div>
                </Link>
              )
            })}
          </div>
        </section>
      )}

      {/* Unified 30-Team Power Ratings Table */}
      <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
        <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-hairline px-3.5 py-2.5">
          <div className="flex items-center gap-2.5">
            <h2 className="text-[13px] font-semibold text-fg">30-Team Power Ratings</h2>
            <span className="font-mono text-[11px] tabular-nums text-fg-muted">
              {filteredRankings.length} teams
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-fg-muted" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter team..."
                aria-label="Filter team"
                className="h-7 w-36 rounded-md border border-hairline bg-elevated pr-2.5 pl-7 text-[12px] text-fg placeholder:text-fg-muted transition-[border-color] duration-150 focus:border-accent focus:outline-none sm:w-44"
              />
            </div>

            <SegmentedControl<ConfFilter>
              value={confFilter}
              onChange={setConfFilter}
              size="xs"
              options={[
                { value: 'All', label: 'All' },
                { value: 'East', label: 'East' },
                { value: 'West', label: 'West' },
              ]}
            />
          </div>
        </div>

        {rankingsQuery.isError ? (
          <div className="p-3.5">
            <InlineError
              title="Failed to load NBA rankings"
              message={rankingsQuery.error instanceof Error ? rankingsQuery.error.message : undefined}
              onRetry={() => rankingsQuery.refetch()}
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                  <SortTh
                    label="Rk"
                    active={sortKey === 'rank'}
                    onClick={() => handleSort('rank')}
                    align="right"
                    className="w-11"
                  />
                  <th className="px-3 py-2 font-medium">Team</th>
                  <SortTh
                    label="Rec"
                    active={sortKey === 'wins'}
                    onClick={() => handleSort('wins')}
                    align="right"
                  />
                  <SortTh
                    label="AdjORtg"
                    active={sortKey === 'adj_ortg'}
                    onClick={() => handleSort('adj_ortg')}
                    align="right"
                  />
                  <SortTh
                    label="AdjDRtg"
                    active={sortKey === 'adj_drtg'}
                    onClick={() => handleSort('adj_drtg')}
                    align="right"
                  />
                  <SortTh
                    label="NetRtg"
                    active={sortKey === 'adj_net'}
                    onClick={() => handleSort('adj_net')}
                    align="right"
                  />
                  <SortTh
                    label="Playoff Top-8"
                    active={sortKey === 'playoff_top8_net'}
                    onClick={() => handleSort('playoff_top8_net')}
                    align="right"
                    className="hidden md:table-cell"
                  />
                  <th className="hidden px-3 py-2 text-right font-medium sm:table-cell">
                    Power
                  </th>
                  <SortTh
                    label="Champ%"
                    active={sortKey === 'champ_pct'}
                    onClick={() => handleSort('champ_pct')}
                    align="right"
                  />
                  <th className="w-7 px-2 py-2" aria-hidden="true" />
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline text-[13px]">
                {rankingsQuery.isLoading ? (
                  <SkeletonTableRows rows={10} cols={10} />
                ) : (
                  filteredRankings.map((team) => {
                    const isTop4Seed = team.conf_rank > 0 ? team.conf_rank <= 4 : team.rank <= 8
                    const netPositive = team.adj_net >= 0
                    const top8Positive = team.playoff_top8_net >= 0

                    return (
                      <tr
                        key={team.team_id}
                        onClick={() => navigate(`/teams/${team.team_id}`)}
                        className="group cursor-pointer transition-colors duration-150 hover:bg-hover"
                      >
                        <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg-muted">
                          {team.rank}
                        </td>
                        <td className="px-3 py-2">
                          <div className="flex items-center gap-2">
                            <TeamDot color={team.color} size="sm" />
                            <span className="font-medium text-fg">{team.name}</span>
                            <span className="font-mono text-[11px] text-fg-muted">
                              {team.conf}
                              {team.conf_rank > 0 ? ` #${team.conf_rank}` : ''}
                            </span>
                            {team.missing_par <= -1.5 && (
                              <span
                                className="hidden font-mono text-[10px] tabular-nums text-rose-600 dark:text-rose-400 lg:inline"
                                title="Missing Player-Above-Replacement points due to injuries"
                              >
                                {team.missing_par.toFixed(1)} PAR
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {team.wins}-{team.losses}
                        </td>
                        <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {fmtNum(team.adj_ortg, 1)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {fmtNum(team.adj_drtg, 1)}
                        </td>
                        <td
                          className={cn(
                            'px-3 py-2 text-right tabular-mono text-[12px] font-medium',
                            netPositive
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : 'text-rose-600 dark:text-rose-400',
                          )}
                        >
                          {fmtSigned(team.adj_net, 1)}
                        </td>
                        <td
                          className={cn(
                            'hidden px-3 py-2 text-right tabular-mono text-[12px] md:table-cell',
                            top8Positive ? 'text-fg' : 'text-fg-secondary',
                          )}
                        >
                          {fmtSigned(team.playoff_top8_net, 1)}
                        </td>
                        <td className="hidden px-3 py-2 text-right sm:table-cell">
                          <SegmentedPowerBar
                            netRating={team.adj_net}
                            isTopTier={isTop4Seed}
                          />
                        </td>
                        <td className="px-3 py-2 text-right tabular-mono text-[12px] font-medium text-fg">
                          {team.champ_pct !== null && team.champ_pct !== undefined
                            ? fmtPct(team.champ_pct, 1, true)
                            : '—'}
                        </td>
                        <td className="px-2 py-2 text-right text-fg-muted">
                          <ArrowRight className="ml-auto h-3.5 w-3.5 opacity-0 transition-opacity duration-150 group-hover:opacity-100" />
                        </td>
                      </tr>
                    )
                  })
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}

function StatStripCell({
  label,
  value,
  delta,
  meta,
  to,
}: {
  label: string
  value: string
  delta?: number | null
  meta: string
  to: string
}) {
  const hasDelta = delta !== null && delta !== undefined && !Number.isNaN(delta)
  return (
    <Link
      to={to}
      className="flex flex-col justify-between gap-1 px-4 py-3 transition-colors duration-150 hover:bg-hover"
    >
      <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
        {label}
      </span>
      <div className="flex items-baseline gap-2">
        <span className="tabular-mono text-[18px] font-semibold tracking-tight text-fg">
          {value}
        </span>
        {hasDelta && (
          <span
            className={cn(
              'tabular-mono text-[11px] font-medium',
              delta < 0
                ? 'text-emerald-600 dark:text-emerald-400'
                : delta > 0
                  ? 'text-rose-600 dark:text-rose-400'
                  : 'text-fg-muted',
            )}
          >
            {fmtSigned(delta, 4)}
          </span>
        )}
      </div>
      <span className="font-mono text-[11px] tabular-nums text-fg-secondary">{meta}</span>
    </Link>
  )
}

function SortTh({
  label,
  active,
  onClick,
  align = 'left',
  className,
}: {
  label: string
  active: boolean
  onClick: () => void
  align?: 'left' | 'right'
  className?: string
}) {
  return (
    <th className={cn('px-3 py-2 font-medium', align === 'right' && 'text-right', className)}>
      <button
        type="button"
        onClick={onClick}
        className={cn(
          'inline-flex items-center gap-1 uppercase tracking-wider transition-colors duration-150 hover:text-fg',
          active && 'text-fg',
          align === 'right' && 'flex-row-reverse',
        )}
      >
        <span>{label}</span>
        <ArrowUpDown className={cn('h-2.5 w-2.5', active ? 'text-accent' : 'opacity-45')} />
      </button>
    </th>
  )
}
