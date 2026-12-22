import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { RefreshCw, SlidersHorizontal } from 'lucide-react'
import { getLiveGames, getRankings, postLiveCalculate } from '@/lib/api'
import type { LiveCalculateRequest, LiveGameRow } from '@/lib/types'
import {
  cn,
  fmtClockFromSeconds,
  fmtPct,
  fmtPeriodLabel,
  fmtSigned,
  fmtSpread,
} from '@/lib/utils'
import {
  EmptyState,
  InlineError,
  ProbSplitBar,
  SegmentedControl,
  StatusDot,
} from '@/components/ui'
import { LiveGameCard } from '@/components/live-game-card'
import {
  LiveRegressionBadge,
  isActiveRegressionAlert,
} from '@/components/live-regression-badge'
import {
  SecondHalfCalculatorPanel,
  type SecondHalfSeed,
} from '@/components/second-half-panel'
import type { WinProbSample } from '@/components/win-prob-sparkline'

type GameFilter = 'all' | 'in' | 'pre' | 'post'
type LiveVersionId = 'live_48m_v3' | 'live_48m_v2' | 'live_48m_v1'

const TRAJ_STORAGE_KEY = 'hoopslab_live_wp_traj_v1'
const MAX_TRAJ_POINTS = 96

function loadSessionTrajectories(): Record<string, WinProbSample[]> {
  try {
    const raw = sessionStorage.getItem(TRAJ_STORAGE_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw)
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, WinProbSample[]>) : {}
  } catch {
    return {}
  }
}

function saveSessionTrajectories(map: Record<string, WinProbSample[]>) {
  try {
    sessionStorage.setItem(TRAJ_STORAGE_KEY, JSON.stringify(map))
  } catch {
    // ignore storage quota / private browsing errors
  }
}

const DEFAULT_CALC: LiveCalculateRequest = {
  pregame_spread_home: 3.5,
  score_diff_home: -4,
  period: 3,
  seconds_left_in_period: 320,
  pace_sum: 198,
  live_3p_pct_home: 0.28,
  live_3pa_home: 22,
  pre_3p_pct_home: 0.365,
  live_3p_pct_away: 0.46,
  live_3pa_away: 24,
  pre_3p_pct_away: 0.365,
  live_orb_diff: 3,
  live_tov_diff: -2,
  live_fta_diff: 2,
  home_foul_trouble_par: 0,
  away_foul_trouble_par: 3.2,
  home_in_bonus: false,
  away_in_bonus: true,
  model_version: 'live_48m_v3',
}

export function LivePage() {
  const [filter, setFilter] = useState<GameFilter>('all')
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const [liveVersion, setLiveVersion] = useState<LiveVersionId>('live_48m_v3')
  const [calcInput, setCalcInput] = useState<LiveCalculateRequest>(DEFAULT_CALC)
  const [secondHalfSeed, setSecondHalfSeed] = useState<SecondHalfSeed | null>(null)
  const [trajectories, setTrajectories] = useState<Record<string, WinProbSample[]>>(() =>
    loadSessionTrajectories(),
  )

  const rankingsQuery = useQuery({
    queryKey: ['rankings'],
    queryFn: () => getRankings(),
  })

  const liveQuery = useQuery({
    queryKey: ['live-games'],
    queryFn: () => getLiveGames(),
    refetchInterval: 25_000,
  })

  const calcMutation = useMutation({
    mutationFn: (req: LiveCalculateRequest) => postLiveCalculate(req),
  })

  useEffect(() => {
    calcMutation.mutate({ ...calcInput, model_version: liveVersion })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [calcInput, liveVersion])

  // Record live polled win-% samples in session state for trajectory sparklines
  useEffect(() => {
    const polledGames = liveQuery.data?.games
    if (!polledGames || polledGames.length === 0) return

    setTrajectories((prev) => {
      let changed = false
      const next: Record<string, WinProbSample[]> = { ...prev }
      const now = Date.now()

      for (const g of polledGames) {
        const prob = g.live?.win_prob_home
        if (typeof prob !== 'number' || Number.isNaN(prob)) continue
        const existing = next[g.event_id] ?? []
        const last = existing[existing.length - 1]
        const sample: WinProbSample = {
          probHome: prob,
          clock: g.display_clock || '',
          period: g.period || 0,
          ts: now,
        }
        const shouldAppend =
          !last ||
          Math.abs(last.probHome - sample.probHome) >= 0.0015 ||
          (g.state === 'in' && (last.clock !== sample.clock || last.period !== sample.period))

        if (shouldAppend) {
          const updated = [...existing, sample].slice(-MAX_TRAJ_POINTS)
          next[g.event_id] = updated
          changed = true
        }
      }

      if (changed) {
        saveSessionTrajectories(next)
        return next
      }
      return prev
    })
  }, [liveQuery.data])

  const games = liveQuery.data?.games ?? []
  const liveCount = useMemo(() => games.filter((g) => g.state === 'in').length, [games])

  const filteredGames = useMemo(() => {
    if (filter === 'all') return games
    return games.filter((g) => g.state === filter)
  }, [games, filter])

  function loadGameIntoCalculator(g: LiveGameRow) {
    const homeScore = Number(g.home.score ?? 0)
    const awayScore = Number(g.away.score ?? 0)
    const clockParts = (g.display_clock || '6:00').split(':')
    const parsedSec =
      clockParts.length === 2
        ? Number(clockParts[0]) * 60 + Number(clockParts[1])
        : 360

    setCalcInput({
      pregame_spread_home: Number(g.pregame_spread_home.toFixed(1)),
      score_diff_home: homeScore - awayScore,
      period: Math.max(1, Math.min(10, g.period || 1)),
      seconds_left_in_period: Number.isFinite(parsedSec) ? Math.min(720, Math.max(0, parsedSec)) : 360,
      pace_sum: 198,
      live_3p_pct_home:
        typeof g.home.fg3_pct === 'number'
          ? g.home.fg3_pct > 1
            ? g.home.fg3_pct / 100
            : g.home.fg3_pct
          : typeof g.home.fg3m === 'number' && typeof g.home.fg3a === 'number' && g.home.fg3a > 0
            ? g.home.fg3m / g.home.fg3a
            : 0.36,
      live_3pa_home: typeof g.home.fg3a === 'number' ? g.home.fg3a : 0,
      pre_3p_pct_home: 0.365,
      live_3p_pct_away:
        typeof g.away.fg3_pct === 'number'
          ? g.away.fg3_pct > 1
            ? g.away.fg3_pct / 100
            : g.away.fg3_pct
          : typeof g.away.fg3m === 'number' && typeof g.away.fg3a === 'number' && g.away.fg3a > 0
            ? g.away.fg3m / g.away.fg3a
            : 0.36,
      live_3pa_away: typeof g.away.fg3a === 'number' ? g.away.fg3a : 0,
      pre_3p_pct_away: 0.365,
      live_orb_diff:
        typeof g.home.orb === 'number' && typeof g.away.orb === 'number'
          ? g.home.orb - g.away.orb
          : 0,
      live_tov_diff:
        typeof g.home.tov === 'number' && typeof g.away.tov === 'number'
          ? g.home.tov - g.away.tov
          : 0,
      live_fta_diff:
        typeof g.home.fta === 'number' && typeof g.away.fta === 'number'
          ? g.home.fta - g.away.fta
          : 0,
      home_foul_trouble_par:
        typeof g.home.foul_trouble_par === 'number' ? g.home.foul_trouble_par : 0,
      away_foul_trouble_par:
        typeof g.away.foul_trouble_par === 'number' ? g.away.foul_trouble_par : 0,
      home_in_bonus: Boolean(g.home.in_bonus),
      away_in_bonus: Boolean(g.away.in_bonus),
      live_fga_home: typeof g.home.fga === 'number' ? g.home.fga : 0,
      live_fga_away: typeof g.away.fga === 'number' ? g.away.fga : 0,
      home_abbr: typeof g.home.abbr === 'string' ? g.home.abbr : undefined,
      away_abbr: typeof g.away.abbr === 'string' ? g.away.abbr : undefined,
    })

    const home3m = typeof g.home.fg3m === 'number' ? g.home.fg3m : 0
    const home3a = typeof g.home.fg3a === 'number' ? g.home.fg3a : 0
    const away3m = typeof g.away.fg3m === 'number' ? g.away.fg3m : 0
    const away3a = typeof g.away.fg3a === 'number' ? g.away.fg3a : 0
    const ht3pLuck = Number(((home3m - home3a * 0.365) - (away3m - away3a * 0.365)).toFixed(2))
    const htFoulDiff = Number(
      (
        (typeof g.home.foul_trouble_par === 'number' ? g.home.foul_trouble_par : 0) -
        (typeof g.away.foul_trouble_par === 'number' ? g.away.foul_trouble_par : 0)
      ).toFixed(2),
    )

    setSecondHalfSeed({
      home_team: typeof g.home.team_id === 'string' ? g.home.team_id : undefined,
      away_team: typeof g.away.team_id === 'string' ? g.away.team_id : undefined,
      margin_1h: homeScore - awayScore,
      ht_3p_luck_diff: ht3pLuck,
      ht_foul_trouble_diff: htFoulDiff,
      ht_orb_diff:
        typeof g.home.orb === 'number' && typeof g.away.orb === 'number'
          ? g.home.orb - g.away.orb
          : 0,
      regressionAlert: g.live?.regression_alert ?? g.regression_alert ?? null,
      nonce: Date.now(),
    })

    const el = document.getElementById('live-48m-calculator')
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const calc = calcMutation.data

  return (
    <div className="space-y-6">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-[18px] font-semibold tracking-tight text-fg">
            Live 48m Scoreboard &amp; Calculator
          </h1>
          <div className="inline-flex items-center gap-2 font-mono text-[11px] text-fg-secondary">
            <StatusDot tone={liveCount > 0 ? 'emerald' : 'muted'} />
            <span>{liveCount} live</span>
            <span className="text-fg-muted">·</span>
            <span>{games.length} slate games</span>
            <span className="hidden text-fg-muted sm:inline">· 25s poll</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl<GameFilter>
            value={filter}
            onChange={setFilter}
            size="xs"
            options={[
              { value: 'all', label: 'All' },
              { value: 'in', label: 'Live' },
              { value: 'pre', label: 'Upcoming' },
              { value: 'post', label: 'Final' },
            ]}
          />
          <button
            type="button"
            onClick={() => liveQuery.refetch()}
            disabled={liveQuery.isFetching}
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-hairline bg-surface px-2.5 text-[12px] text-fg-secondary transition-[color,background-color] duration-150 hover:bg-hover hover:text-fg disabled:opacity-50"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Live Games Grid */}
      {liveQuery.isError ? (
        <InlineError
          title="Unable to fetch live scoreboard"
          message={liveQuery.error instanceof Error ? liveQuery.error.message : undefined}
          onRetry={() => liveQuery.refetch()}
        />
      ) : liveQuery.isLoading ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {Array.from({ length: 4 }, (_, i) => (
            <div
              key={i}
              className="h-44 rounded-lg border border-hairline bg-surface p-4 surface-inset"
            >
              <div className="h-4 w-28 rounded-sm bg-elevated" />
              <div className="mt-4 space-y-2">
                <div className="h-6 w-full rounded-sm bg-elevated" />
                <div className="h-6 w-full rounded-sm bg-elevated" />
              </div>
              <div className="mt-4 h-2 w-full rounded-sm bg-elevated" />
            </div>
          ))}
        </div>
      ) : filteredGames.length === 0 ? (
        <EmptyState
          title={
            filter === 'all'
              ? 'No NBA games on the live board right now'
              : `No ${filter === 'in' ? 'live' : filter === 'pre' ? 'upcoming' : 'final'} games right now`
          }
          description="Use the interactive 48-minute win probability calculator below to model any live game state with 3PT regression, foul trouble, and repeatable box-score signals."
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {filteredGames.map((g) => (
            <LiveGameCard
              key={g.event_id}
              game={g}
              trajectory={trajectories[g.event_id]}
              expanded={expandedId === g.event_id}
              onToggleExpand={() =>
                setExpandedId((prev) => (prev === g.event_id ? null : g.event_id))
              }
              onLoadCalc={() => loadGameIntoCalculator(g)}
            />
          ))}
        </div>
      )}

      {/* Interactive 48-Minute Live Win Prob Calculator */}
      <section
        id="live-48m-calculator"
        className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-2.5">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-3.5 w-3.5 text-fg-muted" />
            <h2 className="text-[13px] font-semibold text-fg">
              48-Minute Live Win Probability Calculator
            </h2>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="hidden font-mono text-[11px] text-fg-muted sm:inline">
              {calc?.model_tag ?? liveVersion} · PowOU + xEFG + 4m Run
            </span>
            <SegmentedControl<LiveVersionId>
              value={liveVersion}
              onChange={setLiveVersion}
              size="xs"
              options={[
                { value: 'live_48m_v3', label: 'v3' },
                { value: 'live_48m_v2', label: 'v2' },
                { value: 'live_48m_v1', label: 'v1' },
              ]}
            />
          </div>
        </div>

        <div className="grid grid-cols-1 divide-y divide-hairline lg:grid-cols-[1.25fr_1fr] lg:divide-x lg:divide-y-0">
          {/* Calculator Inputs */}
          <div className="space-y-4 p-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <NumberField
                label="Pre-Game Spread (Home)"
                value={calcInput.pregame_spread_home}
                step={0.5}
                onChange={(v) => setCalcInput((p) => ({ ...p, pregame_spread_home: v }))}
                hint={fmtSpread(calcInput.pregame_spread_home, 'HOME', 'AWAY')}
              />
              <NumberField
                label="Score Diff (Home)"
                value={calcInput.score_diff_home}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, score_diff_home: v }))}
                hint={calcInput.score_diff_home >= 0 ? `Home +${calcInput.score_diff_home}` : `Away +${Math.abs(calcInput.score_diff_home)}`}
              />
              <div className="flex flex-col gap-1">
                <label className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                  Period
                </label>
                <select
                  value={calcInput.period}
                  onChange={(e) => {
                    const nextP = Number(e.target.value)
                    const maxSec = nextP <= 4 ? 720 : 300
                    setCalcInput((p) => ({
                      ...p,
                      period: nextP,
                      seconds_left_in_period: Math.min(p.seconds_left_in_period, maxSec),
                    }))
                  }}
                  className="h-8 rounded-md border border-hairline bg-elevated px-2 font-mono text-[12px] text-fg focus:border-accent focus:outline-none"
                >
                  {[1, 2, 3, 4, 5, 6].map((p) => (
                    <option key={p} value={p}>
                      {fmtPeriodLabel(p)}
                    </option>
                  ))}
                </select>
              </div>
              <NumberField
                label="Sec Left in Period"
                value={calcInput.seconds_left_in_period}
                min={0}
                max={calcInput.period <= 4 ? 720 : 300}
                step={10}
                onChange={(v) =>
                  setCalcInput((p) => ({
                    ...p,
                    seconds_left_in_period: Math.max(0, Math.min(p.period <= 4 ? 720 : 300, v)),
                  }))
                }
                hint={fmtClockFromSeconds(calcInput.seconds_left_in_period)}
              />
            </div>

            <div className="grid grid-cols-2 gap-3 border-t border-hairline pt-3 sm:grid-cols-4">
              <NumberField
                label="Home Live 3P%"
                value={Math.round((calcInput.live_3p_pct_home ?? 0.365) * 100)}
                min={0}
                max={100}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_3p_pct_home: v / 100 }))}
                hint="%"
              />
              <NumberField
                label="Home 3PA"
                value={calcInput.live_3pa_home ?? 0}
                min={0}
                max={80}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_3pa_home: Math.max(0, Math.round(v)) }))}
              />
              <NumberField
                label="Away Live 3P%"
                value={Math.round((calcInput.live_3p_pct_away ?? 0.365) * 100)}
                min={0}
                max={100}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_3p_pct_away: v / 100 }))}
                hint="%"
              />
              <NumberField
                label="Away 3PA"
                value={calcInput.live_3pa_away ?? 0}
                min={0}
                max={80}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_3pa_away: Math.max(0, Math.round(v)) }))}
              />
            </div>

            <div className="grid grid-cols-2 gap-3 border-t border-hairline pt-3 sm:grid-cols-5">
              <NumberField
                label="ORB Diff (H-A)"
                value={calcInput.live_orb_diff ?? 0}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_orb_diff: v }))}
              />
              <NumberField
                label="TOV Diff (H-A)"
                value={calcInput.live_tov_diff ?? 0}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_tov_diff: v }))}
              />
              <NumberField
                label="FTA Diff (H-A)"
                value={calcInput.live_fta_diff ?? 0}
                step={1}
                onChange={(v) => setCalcInput((p) => ({ ...p, live_fta_diff: v }))}
              />
              <NumberField
                label="Home Foul PAR"
                value={calcInput.home_foul_trouble_par ?? 0}
                min={0}
                step={0.5}
                onChange={(v) => setCalcInput((p) => ({ ...p, home_foul_trouble_par: Math.max(0, v) }))}
              />
              <NumberField
                label="Away Foul PAR"
                value={calcInput.away_foul_trouble_par ?? 0}
                min={0}
                step={0.5}
                onChange={(v) => setCalcInput((p) => ({ ...p, away_foul_trouble_par: Math.max(0, v) }))}
              />
            </div>

            <div className="flex flex-wrap items-center gap-5 border-t border-hairline pt-3 text-[12px]">
              <label className="inline-flex cursor-pointer items-center gap-2 text-fg-secondary">
                <input
                  type="checkbox"
                  checked={Boolean(calcInput.home_in_bonus)}
                  onChange={(e) => setCalcInput((p) => ({ ...p, home_in_bonus: e.target.checked }))}
                  className="accent-accent"
                />
                <span>Home in Bonus</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-2 text-fg-secondary">
                <input
                  type="checkbox"
                  checked={Boolean(calcInput.away_in_bonus)}
                  onChange={(e) => setCalcInput((p) => ({ ...p, away_in_bonus: e.target.checked }))}
                  className="accent-accent"
                />
                <span>Away in Bonus</span>
              </label>
              <div className="ml-auto flex items-center gap-2">
                <span className="font-mono text-[10px] uppercase text-fg-muted">Pace Sum</span>
                <input
                  type="number"
                  value={calcInput.pace_sum ?? 198}
                  onChange={(e) => setCalcInput((p) => ({ ...p, pace_sum: Number(e.target.value) || 198 }))}
                  className="h-7 w-16 rounded-sm border border-hairline bg-elevated px-2 text-right font-mono text-[11px] tabular-nums text-fg focus:border-accent focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* Calculator Output */}
          <div className="flex flex-col justify-between gap-4 bg-elevated/30 p-4">
            {calcMutation.isError ? (
              <InlineError
                title="Live calculation error"
                message={calcMutation.error instanceof Error ? calcMutation.error.message : undefined}
              />
            ) : calc ? (
              <>
                <div>
                  <div className="flex items-center justify-between font-mono text-[11px] text-fg-muted">
                    <span>
                      {fmtPeriodLabel(calcInput.period)} · {fmtClockFromSeconds(calcInput.seconds_left_in_period)} left
                    </span>
                    <span className="tabular-nums">
                      {Math.round(calc.seconds_remaining / 60)}m {(Math.round(calc.seconds_remaining) % 60).toString().padStart(2, '0')}s rem
                    </span>
                  </div>

                  <div className="mt-3 flex items-baseline justify-between">
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                        Away Win%
                      </div>
                      <div className="tabular-mono text-[26px] font-semibold text-fg">
                        {fmtPct(calc.win_prob_away, 1)}
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                        Home Win%
                      </div>
                      <div className="tabular-mono text-[26px] font-semibold text-accent">
                        {fmtPct(calc.win_prob_home, 1)}
                      </div>
                    </div>
                  </div>

                  <ProbSplitBar
                    leftProb={calc.win_prob_away}
                    leftColor="var(--border-strong)"
                    rightColor="var(--accent-blue)"
                    markerProb={1 - calc.brownian_win_prob}
                    height="lg"
                    className="mt-2.5"
                  />

                  <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] tabular-nums text-fg-muted">
                    <span>Marker = Pure Brownian ({fmtPct(calc.brownian_win_prob, 1)} Home)</span>
                    <span>Edge {fmtSigned((calc.win_prob_home - calc.brownian_win_prob) * 100, 1, 'pp')}</span>
                  </div>
                </div>

                {isActiveRegressionAlert(calc.regression_alert) && (
                  <LiveRegressionBadge alert={calc.regression_alert} variant="panel" />
                )}

                <div className="divide-y divide-hairline rounded-md border border-hairline bg-surface font-mono text-[12px] tabular-nums">
                  <CalcMetricRow
                    label="Expected Final Margin (Home)"
                    value={fmtSigned(calc.expected_final_margin, 2, ' pts')}
                  />
                  <CalcMetricRow
                    label="Remaining Uncertainty (σ_rem)"
                    value={`${calc.sigma_remaining.toFixed(2)} pts`}
                  />
                  <CalcMetricRow
                    label="3PT Shooting Regression"
                    value={fmtSigned(calc.shooting_regression_pts, 2, ' pts')}
                    signed={calc.shooting_regression_pts}
                  />
                  <CalcMetricRow
                    label="Repeatable Box Edge"
                    value={fmtSigned(calc.repeatable_edge_pts, 2, ' pts')}
                    signed={calc.repeatable_edge_pts}
                  />
                  <CalcMetricRow
                    label="6-Foul Trouble PAR"
                    value={fmtSigned(calc.foul_trouble_pts, 2, ' pts')}
                    signed={calc.foul_trouble_pts}
                  />
                  <CalcMetricRow
                    label="Live Signal"
                    value={calc.live_signal || 'Balanced'}
                  />
                </div>
              </>
            ) : (
              <div className="py-10 text-center font-mono text-[12px] text-fg-muted">
                Computing 48-minute live projection...
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Halftime 2H Model & Full-Game Calibration Calculator */}
      <SecondHalfCalculatorPanel
        teams={rankingsQuery.data?.rankings ?? []}
        seed={secondHalfSeed}
      />
    </div>
  )
}

function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  hint,
}: {
  label: string
  value: number
  onChange: (next: number) => void
  min?: number
  max?: number
  step?: number
  hint?: string
}) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-1">
        <label className="truncate font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
          {label}
        </label>
        {hint && <span className="font-mono text-[10px] tabular-nums text-fg-secondary">{hint}</span>}
      </div>
      <input
        type="number"
        value={Number.isFinite(value) ? value : 0}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          const parsed = Number(e.target.value)
          onChange(Number.isFinite(parsed) ? parsed : 0)
        }}
        className="h-8 w-full rounded-md border border-hairline bg-elevated px-2.5 text-right font-mono text-[12px] tabular-nums text-fg transition-[border-color] duration-150 focus:border-accent focus:outline-none"
      />
    </div>
  )
}

function CalcMetricRow({
  label,
  value,
  signed,
}: {
  label: string
  value: string
  signed?: number
}) {
  return (
    <div className="flex items-center justify-between px-3 py-2">
      <span className="font-sans text-[12px] text-fg-secondary">{label}</span>
      <span
        className={cn(
          'font-medium',
          signed !== undefined
            ? signed > 0.1
              ? 'text-emerald-600 dark:text-emerald-400'
              : signed < -0.1
                ? 'text-rose-600 dark:text-rose-400'
                : 'text-fg'
            : 'text-fg',
        )}
      >
        {value}
      </span>
    </div>
  )
}
