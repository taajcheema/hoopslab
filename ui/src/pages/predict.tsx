import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router'
import { useMutation, useQuery } from '@tanstack/react-query'
import { ArrowLeftRight, RotateCcw } from 'lucide-react'
import { getRankings, getTeamDetail, postPrediction } from '@/lib/api'
import type { ModeType, PlayerImpactRow, PredictionRequest } from '@/lib/types'
import {
  cn,
  fmtFeatureLabel,
  fmtPct,
  fmtSigned,
  fmtSpread,
} from '@/lib/utils'
import {
  InlineError,
  ProbSplitBar,
  SegmentedControl,
  StatusDot,
  SteamBadge,
  TeamDot,
  TeamSelect,
} from '@/components/ui'
import { InjuryChecklistPanel } from '@/components/injury-checklist'
import { DecisionTierBadge } from '@/components/decision-tier-badge'

type SiteType = 'home' | 'neutral'

const REGSEASON_VERSION_OPTIONS = [
  { id: 'v6', label: 'v6 Frontier' },
  { id: 'v6_market', label: 'v6 Market' },
  { id: 'v5', label: 'v5 Inj' },
  { id: 'v4', label: 'v4 RAPM' },
  { id: 'v3', label: 'v3 xEFG' },
  { id: 'v2', label: 'v2' },
  { id: 'v1', label: 'v1' },
] as const

const PLAYOFF_VERSION_OPTIONS = [
  { id: 'playoffs_v3', label: 'Playoffs v3' },
  { id: 'playoffs_v2', label: 'Playoffs v2' },
  { id: 'playoffs_v1', label: 'Playoffs v1' },
] as const

function defaultVersionForMode(m: ModeType): string {
  return m === 'playoffs' ? 'playoffs_v3' : 'v6'
}

function resolveInitialVersion(raw: string | null, m: ModeType): string {
  const valid =
    m === 'playoffs'
      ? PLAYOFF_VERSION_OPTIONS.map((o) => o.id as string)
      : REGSEASON_VERSION_OPTIONS.map((o) => o.id as string)
  if (raw && valid.includes(raw)) return raw
  return defaultVersionForMode(m)
}

export function PredictPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const initialAway = searchParams.get('away') || 'bos'
  const initialHome = searchParams.get('home') || 'okc'
  const initialMode = (searchParams.get('mode') === 'playoffs' ? 'playoffs' : 'regseason') as ModeType
  const initialVersion = resolveInitialVersion(searchParams.get('version'), initialMode)

  const [awayTeam, setAwayTeam] = useState(initialAway)
  const [homeTeam, setHomeTeam] = useState(initialHome === initialAway ? 'okc' : initialHome)
  const [mode, setMode] = useState<ModeType>(initialMode)
  const [modelVersion, setModelVersion] = useState<string>(initialVersion)
  const [site, setSite] = useState<SiteType>('home')
  const [isNationalTv, setIsNationalTv] = useState(false)
  const [awayRestDays, setAwayRestDays] = useState<string>('')
  const [homeRestDays, setHomeRestDays] = useState<string>('')
  const [awayB2b, setAwayB2b] = useState(false)
  const [homeB2b, setHomeB2b] = useState(false)

  // Map of player_id -> boolean (true = forced Out, false = forced Active)
  const [awayOverrides, setAwayOverrides] = useState<Record<string, boolean>>({})
  const [homeOverrides, setHomeOverrides] = useState<Record<string, boolean>>({})

  const rankingsQuery = useQuery({
    queryKey: ['rankings'],
    queryFn: () => getRankings(),
  })

  const awayDetailQuery = useQuery({
    queryKey: ['team-detail', awayTeam],
    queryFn: () => getTeamDetail(awayTeam),
    enabled: Boolean(awayTeam),
  })

  const homeDetailQuery = useQuery({
    queryKey: ['team-detail', homeTeam],
    queryFn: () => getTeamDetail(homeTeam),
    enabled: Boolean(homeTeam),
  })

  const teams = rankingsQuery.data?.rankings ?? []
  const awayMeta = useMemo(() => teams.find((t) => t.team_id === awayTeam), [teams, awayTeam])
  const homeMeta = useMemo(() => teams.find((t) => t.team_id === homeTeam), [teams, homeTeam])

  const awayRoster = useMemo(() => {
    const base = awayDetailQuery.data?.roster ?? []
    const inj = awayDetailQuery.data?.injuries ?? []
    return mergeRosterAndInjuries(base, inj)
  }, [awayDetailQuery.data])

  const homeRoster = useMemo(() => {
    const base = homeDetailQuery.data?.roster ?? []
    const inj = homeDetailQuery.data?.injuries ?? []
    return mergeRosterAndInjuries(base, inj)
  }, [homeDetailQuery.data])

  // Compute effective Out player lists (respecting live status + user toggles)
  const awayOutPlayers = useMemo(() => {
    const out: string[] = []
    for (const p of awayRoster) {
      const defaultOut = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
      const isOut = awayOverrides[p.player_id] ?? defaultOut
      if (isOut) out.push(p.name)
    }
    return out
  }, [awayRoster, awayOverrides])

  const homeOutPlayers = useMemo(() => {
    const out: string[] = []
    for (const p of homeRoster) {
      const defaultOut = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
      const isOut = homeOverrides[p.player_id] ?? defaultOut
      if (isOut) out.push(p.name)
    }
    return out
  }, [homeRoster, homeOverrides])

  const predictionMutation = useMutation({
    mutationFn: (req: PredictionRequest) => postPrediction(req),
  })

  function buildRequest(): PredictionRequest {
    const hasAwayOverride = Object.keys(awayOverrides).length > 0
    const hasHomeOverride = Object.keys(homeOverrides).length > 0
    return {
      home_team: homeTeam,
      away_team: awayTeam,
      mode,
      model_version: modelVersion,
      neutral: site === 'neutral',
      is_national_tv: isNationalTv,
      away_rest_days: awayRestDays !== '' ? Number(awayRestDays) : null,
      home_rest_days: homeRestDays !== '' ? Number(homeRestDays) : null,
      away_b2b: awayB2b ? true : null,
      home_b2b: homeB2b ? true : null,
      away_out_players: hasAwayOverride ? awayOutPlayers : [],
      home_out_players: hasHomeOverride ? homeOutPlayers : [],
    }
  }

  function handleModeChange(nextMode: ModeType) {
    setMode(nextMode)
    setModelVersion(defaultVersionForMode(nextMode))
  }

  // Trigger live re-scoring whenever matchup inputs or injury toggles change
  useEffect(() => {
    if (!homeTeam || !awayTeam || homeTeam === awayTeam) return
    const nextParams = new URLSearchParams()
    nextParams.set('away', awayTeam)
    nextParams.set('home', homeTeam)
    if (mode !== 'regseason') nextParams.set('mode', mode)
    if (modelVersion !== defaultVersionForMode(mode)) nextParams.set('version', modelVersion)
    setSearchParams(nextParams, { replace: true })

    predictionMutation.mutate(buildRequest())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    homeTeam,
    awayTeam,
    mode,
    modelVersion,
    site,
    isNationalTv,
    awayRestDays,
    homeRestDays,
    awayB2b,
    homeB2b,
    awayOutPlayers,
    homeOutPlayers,
  ])

  function handleSwap() {
    setAwayTeam(homeTeam)
    setHomeTeam(awayTeam)
    setAwayOverrides(homeOverrides)
    setHomeOverrides(awayOverrides)
    setAwayRestDays(homeRestDays)
    setHomeRestDays(awayRestDays)
    setAwayB2b(homeB2b)
    setHomeB2b(awayB2b)
  }

  function handleAwayChange(next: string) {
    setAwayTeam(next)
    setAwayOverrides({})
  }

  function handleHomeChange(next: string) {
    setHomeTeam(next)
    setHomeOverrides({})
  }

  function togglePlayer(side: 'away' | 'home', player: PlayerImpactRow) {
    const defaultOut = player.injury_status === 'Out' || player.injury_status === 'Doubtful'
    const setter = side === 'away' ? setAwayOverrides : setHomeOverrides
    setter((prev) => {
      const currentOut = prev[player.player_id] ?? defaultOut
      const nextOut = !currentOut
      const updated = { ...prev }
      if (nextOut === defaultOut) {
        delete updated[player.player_id]
      } else {
        updated[player.player_id] = nextOut
      }
      return updated
    })
  }

  const pred = predictionMutation.data

  // Combine roster with any injuries returned directly from /api/predictions
  const displayAwayRoster = useMemo(
    () => mergeRosterAndInjuries(awayRoster, pred?.away_injuries ?? []),
    [awayRoster, pred?.away_injuries],
  )
  const displayHomeRoster = useMemo(
    () => mergeRosterAndInjuries(homeRoster, pred?.home_injuries ?? []),
    [homeRoster, pred?.home_injuries],
  )

  const featureEntries = useMemo(() => {
    const contribs = pred?.feature_contributions ?? {}
    return Object.entries(contribs)
      .filter(([, v]) => typeof v === 'number' && !Number.isNaN(v))
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
  }, [pred])

  const maxFeatureAbs = useMemo(() => {
    return Math.max(0.25, ...featureEntries.map(([, v]) => Math.abs(v)))
  }, [featureEntries])

  const hasAnyOverride =
    Object.keys(awayOverrides).length > 0 ||
    Object.keys(homeOverrides).length > 0 ||
    awayRestDays !== '' ||
    homeRestDays !== '' ||
    awayB2b ||
    homeB2b ||
    isNationalTv

  const versionOptions = mode === 'playoffs' ? PLAYOFF_VERSION_OPTIONS : REGSEASON_VERSION_OPTIONS

  const awayAbbr = awayMeta?.abbr ?? awayTeam.toUpperCase()
  const homeAbbr = homeMeta?.abbr ?? homeTeam.toUpperCase()

  return (
    <div className="space-y-5">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-[18px] font-semibold tracking-tight text-fg">
            Matchup &amp; Injury Lab
          </h1>
          <span className="font-mono text-[11px] text-fg-muted">
            {pred?.model_version ?? `${mode === 'playoffs' ? 'nba_playoffs_v3' : 'nba_regseason_v6'}`}
            {' · '}Dynamic PAR Overrides
          </span>
        </div>

        {hasAnyOverride && (
          <button
            type="button"
            onClick={() => {
              setAwayOverrides({})
              setHomeOverrides({})
              setAwayRestDays('')
              setHomeRestDays('')
              setAwayB2b(false)
              setHomeB2b(false)
              setIsNationalTv(false)
            }}
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-hairline bg-surface px-2.5 text-[12px] text-fg-secondary transition-[color,background-color] duration-150 hover:bg-hover hover:text-fg"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset Overrides</span>
          </button>
        )}
      </div>

      {/* Horizontal Matchup Bar */}
      <section className="rounded-lg border border-hairline bg-surface p-3.5 surface-inset">
        <div className="grid grid-cols-1 items-end gap-3 lg:grid-cols-[1fr_auto_1fr_auto_auto_auto]">
          <TeamSelect
            label="Away Team"
            value={awayTeam}
            onChange={handleAwayChange}
            teams={teams}
            excludeTeamId={homeTeam}
          />

          <button
            type="button"
            onClick={handleSwap}
            title="Swap Away and Home teams"
            aria-label="Swap teams"
            className="inline-flex h-9 w-9 items-center justify-center justify-self-center rounded-md border border-hairline bg-elevated text-fg-secondary transition-[color,background-color,border-color] duration-150 hover:border-strong hover:bg-hover hover:text-fg"
          >
            <ArrowLeftRight className="h-4 w-4" />
          </button>

          <TeamSelect
            label="Home Team"
            value={homeTeam}
            onChange={handleHomeChange}
            teams={teams}
            excludeTeamId={awayTeam}
          />

          <div className="flex flex-col gap-1">
            <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Model Mode
            </span>
            <SegmentedControl<ModeType>
              value={mode}
              onChange={handleModeChange}
              options={[
                { value: 'regseason', label: 'Reg Season' },
                { value: 'playoffs', label: 'Playoffs' },
              ]}
            />
          </div>

          <div className="flex flex-col gap-1">
            <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Site
            </span>
            <SegmentedControl<SiteType>
              value={site}
              onChange={setSite}
              options={[
                { value: 'home', label: 'Home/Away' },
                { value: 'neutral', label: 'Neutral' },
              ]}
            />
          </div>

          <button
            type="button"
            onClick={() => predictionMutation.mutate(buildRequest())}
            disabled={predictionMutation.isPending}
            className="h-9 rounded-md bg-accent px-4 text-[13px] font-medium text-white transition-opacity duration-150 hover:opacity-90 disabled:opacity-60"
          >
            {predictionMutation.isPending ? 'Scoring...' : 'Predict'}
          </button>
        </div>

        {/* Folded Engine Version + Rest / B2B / Nat'l TV Strip */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-hairline pt-3 text-[12px]">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Engine
            </span>
            <div
              className="inline-flex flex-wrap items-center rounded-md border border-hairline bg-elevated p-0.5"
              role="tablist"
              aria-label="Model version"
            >
              {versionOptions.map((opt) => {
                const active = opt.id === modelVersion
                return (
                  <button
                    key={opt.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setModelVersion(opt.id)}
                    className={cn(
                      'rounded-sm px-2 py-0.5 font-mono text-[11px] font-medium transition-[color,background-color] duration-150',
                      active
                        ? 'bg-surface text-fg ring-1 ring-hairline dark:bg-hover'
                        : 'text-fg-secondary hover:text-fg',
                    )}
                  >
                    {opt.label}
                  </button>
                )
              })}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              {awayAbbr} Rest
            </span>
            <select
              value={awayRestDays}
              onChange={(e) => setAwayRestDays(e.target.value)}
              aria-label="Away rest days"
              className="h-7 rounded-sm border border-hairline bg-elevated px-2 font-mono text-[11px] text-fg focus:border-accent focus:outline-none"
            >
              <option value="">Auto</option>
              <option value="0">0d (B2B)</option>
              <option value="1">1d</option>
              <option value="2">2d</option>
              <option value="3">3d+</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-fg-secondary">
              <input
                type="checkbox"
                checked={awayB2b}
                onChange={(e) => setAwayB2b(e.target.checked)}
                className="accent-accent"
              />
              <span className="font-mono text-[11px]">B2B</span>
            </label>

            <span className="text-hairline">|</span>

            <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              {homeAbbr} Rest
            </span>
            <select
              value={homeRestDays}
              onChange={(e) => setHomeRestDays(e.target.value)}
              aria-label="Home rest days"
              className="h-7 rounded-sm border border-hairline bg-elevated px-2 font-mono text-[11px] text-fg focus:border-accent focus:outline-none"
            >
              <option value="">Auto</option>
              <option value="0">0d (B2B)</option>
              <option value="1">1d</option>
              <option value="2">2d</option>
              <option value="3">3d+</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-fg-secondary">
              <input
                type="checkbox"
                checked={homeB2b}
                onChange={(e) => setHomeB2b(e.target.checked)}
                className="accent-accent"
              />
              <span className="font-mono text-[11px]">B2B</span>
            </label>

            {mode === 'regseason' && (
              <>
                <span className="text-hairline">|</span>
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-fg-secondary">
                  <input
                    type="checkbox"
                    checked={isNationalTv}
                    onChange={(e) => setIsNationalTv(e.target.checked)}
                    className="accent-accent"
                  />
                  <span className="font-mono text-[11px]">Nat&apos;l TV</span>
                </label>
              </>
            )}
          </div>
        </div>
      </section>

      {predictionMutation.isError && (
        <InlineError
          title="Prediction failed"
          message={
            predictionMutation.error instanceof Error
              ? predictionMutation.error.message
              : undefined
          }
          onRetry={() => predictionMutation.mutate(buildRequest())}
        />
      )}

      {/* Win Probability Split + Fair Spread + Adjustments */}
      {pred && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="p-4 sm:p-5">
            <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-4">
              <div>
                <div className="flex items-center gap-2">
                  <TeamDot color={awayMeta?.color} size="md" />
                  <span className="text-[14px] font-semibold text-fg">
                    {awayMeta?.name ?? awayAbbr}
                  </span>
                  <span className="font-mono text-[11px] text-fg-muted">AWAY</span>
                </div>
                <div className="mt-1 tabular-mono text-[28px] font-semibold tracking-tight text-fg sm:text-[32px]">
                  {fmtPct(pred.win_prob_away, 1)}
                </div>
              </div>

              <div className="text-center">
                <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                  Fair Spread
                </div>
                <div className="mt-0.5 tabular-mono text-[16px] font-semibold text-fg">
                  {fmtSpread(pred.fair_spread_home, homeAbbr, awayAbbr)}
                </div>
                <div className="mt-0.5 font-mono text-[11px] tabular-nums text-fg-muted">
                  σ = {pred.sigma_margin.toFixed(1)} pts
                </div>
              </div>

              <div className="text-right">
                <div className="flex items-center justify-end gap-2">
                  <span className="font-mono text-[11px] text-fg-muted">
                    {pred.neutral ? 'NEUTRAL' : 'HOME'}
                  </span>
                  <span className="text-[14px] font-semibold text-fg">
                    {homeMeta?.name ?? homeAbbr}
                  </span>
                  <TeamDot color={homeMeta?.color} size="md" />
                </div>
                <div className="mt-1 tabular-mono text-[28px] font-semibold tracking-tight text-fg sm:text-[32px]">
                  {fmtPct(pred.win_prob_home, 1)}
                </div>
              </div>
            </div>

            <ProbSplitBar
              leftProb={pred.win_prob_away}
              leftColor={pred.win_prob_away >= pred.win_prob_home ? 'var(--accent-blue)' : 'var(--border-strong)'}
              rightColor={pred.win_prob_home > pred.win_prob_away ? 'var(--accent-blue)' : 'var(--border-strong)'}
              height="lg"
              className="mt-4"
            />
          </div>

          {/* Flat Hairline-Divided Adjustment Strip */}
          <div className="grid grid-cols-2 divide-y divide-hairline border-t border-hairline sm:grid-cols-4 sm:divide-x sm:divide-y-0">
            <div className="px-4 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                Injury PAR Adj ({homeAbbr})
              </div>
              <div
                className={cn(
                  'mt-0.5 tabular-mono text-[14px] font-medium',
                  pred.injury_adj_pts > 0.05
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : pred.injury_adj_pts < -0.05
                      ? 'text-rose-600 dark:text-rose-400'
                      : 'text-fg',
                )}
              >
                {fmtSigned(pred.injury_adj_pts, 2, ' pts')}
              </div>
            </div>
            <div className="px-4 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                Rest &amp; Travel ({homeAbbr})
              </div>
              <div className="mt-0.5 tabular-mono text-[14px] font-medium text-fg">
                {fmtSigned(pred.rest_travel_adj_pts, 2, ' pts')}
              </div>
            </div>
            <div className="px-4 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                Home Court
              </div>
              <div className="mt-0.5 tabular-mono text-[14px] font-medium text-fg">
                {pred.neutral ? '0.00 pts (Neutral)' : fmtSigned(pred.hca_pts, 2, ' pts')}
              </div>
            </div>
            <div className="px-4 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                Kalshi KXNBAGAME
              </div>
              <div className="mt-0.5 flex items-center gap-2">
                {pred.steam && pred.steam.market_home_prob !== null && pred.steam.market_home_prob !== undefined ? (
                  <>
                    <span className="tabular-mono text-[14px] font-medium text-fg">
                      {homeAbbr} {fmtPct(pred.steam.market_home_prob, 1)}
                    </span>
                    <SteamBadge steam={pred.steam} />
                  </>
                ) : (
                  <span className="font-mono text-[12px] text-fg-muted">No live market</span>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Decision-Tree Conviction Tier Card */}
      {pred?.decision_tier && (
        <DecisionTierBadge decisionTier={pred.decision_tier} variant="panel" />
      )}

      {/* Kalshi Steam Alert Panel (when market data or genuine alert exists) */}
      {pred?.steam &&
        (pred.steam.has_alert ||
          (pred.steam.market_home_prob !== null && pred.steam.market_home_prob !== undefined)) && (
          <section className="rounded-lg border border-hairline bg-surface px-4 py-3 surface-inset">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <StatusDot
                  tone={
                    pred.steam.severity === 'critical'
                      ? 'rose'
                      : pred.steam.severity === 'high'
                        ? 'amber'
                        : 'muted'
                  }
                />
                <span className="text-[13px] font-semibold text-fg">
                  Kalshi Pre-Tip Steam Monitor
                </span>
                {pred.steam.ticker && (
                  <span className="font-mono text-[11px] text-fg-muted">
                    {pred.steam.ticker}
                  </span>
                )}
              </div>
              <SteamBadge steam={pred.steam} />
            </div>

            <div className="mt-2.5 grid grid-cols-2 gap-3 font-mono text-[12px] tabular-nums sm:grid-cols-4">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">Open ({homeAbbr})</div>
                <div className="mt-0.5 text-fg">
                  {pred.steam.opening_home_prob !== null && pred.steam.opening_home_prob !== undefined
                    ? fmtPct(pred.steam.opening_home_prob, 1)
                    : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">Current ({homeAbbr})</div>
                <div className="mt-0.5 text-fg">
                  {pred.steam.market_home_prob !== null && pred.steam.market_home_prob !== undefined
                    ? fmtPct(pred.steam.market_home_prob, 1)
                    : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">Model Edge</div>
                <div
                  className={cn(
                    'mt-0.5 font-medium',
                    pred.steam.market_home_prob !== null &&
                      pred.steam.market_home_prob !== undefined &&
                      Math.abs(pred.win_prob_home - pred.steam.market_home_prob) >= 0.04
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-fg',
                  )}
                >
                  {pred.steam.market_home_prob !== null && pred.steam.market_home_prob !== undefined
                    ? fmtSigned((pred.win_prob_home - pred.steam.market_home_prob) * 100, 1, ' pp')
                    : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">Snapshots</div>
                <div className="mt-0.5 text-fg-secondary">{pred.steam.snapshots_count}</div>
              </div>
            </div>
          </section>
        )}

      {/* Interactive Injury Checklists + Feature Contributions */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <InjuryChecklistPanel
          title={`${awayMeta?.name ?? awayAbbr} Roster & Injuries`}
          color={awayMeta?.color}
          players={displayAwayRoster}
          overrides={awayOverrides}
          onToggle={(p) => togglePlayer('away', p)}
          isLoading={awayDetailQuery.isLoading}
        />

        <InjuryChecklistPanel
          title={`${homeMeta?.name ?? homeAbbr} Roster & Injuries`}
          color={homeMeta?.color}
          players={displayHomeRoster}
          overrides={homeOverrides}
          onToggle={(p) => togglePlayer('home', p)}
          isLoading={homeDetailQuery.isLoading}
        />
      </div>

      {/* Feature Contribution Breakdown */}
      {featureEntries.length > 0 && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
            <h2 className="text-[13px] font-semibold text-fg">Feature Contribution Breakdown</h2>
            <span className="font-mono text-[11px] text-fg-muted">
              + favors {homeAbbr} · − favors {awayAbbr}
            </span>
          </div>

          <div className="divide-y divide-hairline">
            {featureEntries.map(([key, value]) => {
              const widthPct = Math.min(100, (Math.abs(value) / maxFeatureAbs) * 100)
              const favorsHome = value >= 0
              return (
                <div
                  key={key}
                  className="grid grid-cols-[160px_1fr_76px] items-center gap-3 px-3.5 py-2 text-[12px] sm:grid-cols-[200px_1fr_84px]"
                >
                  <span className="truncate text-fg-secondary">{fmtFeatureLabel(key)}</span>
                  <div className="grid grid-cols-2 items-center gap-1">
                    <div className="flex justify-end">
                      {!favorsHome && (
                        <div
                          className="h-2 rounded-sm bg-fg/45 transition-[width] duration-200"
                          style={{ width: `${widthPct}%` }}
                        />
                      )}
                    </div>
                    <div className="flex justify-start">
                      {favorsHome && (
                        <div
                          className="h-2 rounded-sm bg-accent transition-[width] duration-200"
                          style={{ width: `${widthPct}%` }}
                        />
                      )}
                    </div>
                  </div>
                  <span
                    className={cn(
                      'text-right tabular-mono font-medium',
                      favorsHome
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : 'text-rose-600 dark:text-rose-400',
                    )}
                  >
                    {fmtSigned(value, 2)}
                  </span>
                </div>
              )
            })}
          </div>
        </section>
      )}
    </div>
  )
}

function mergeRosterAndInjuries(
  roster: PlayerImpactRow[],
  injuries: PlayerImpactRow[],
): PlayerImpactRow[] {
  const byId = new Map<string, PlayerImpactRow>()
  for (const p of roster) {
    byId.set(p.player_id || p.name.toLowerCase(), p)
  }
  for (const inj of injuries) {
    const key = inj.player_id || inj.name.toLowerCase()
    const existing = byId.get(key)
    byId.set(key, existing ? { ...existing, ...inj } : inj)
  }
  return Array.from(byId.values())
}
