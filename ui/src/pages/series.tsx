import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router'
import { useMutation, useQuery } from '@tanstack/react-query'
import { ArrowLeftRight, ChevronDown, ChevronUp, RotateCcw } from 'lucide-react'
import { getRankings, getTeamDetail, postSeriesPredict } from '@/lib/api'
import type { PlayerImpactRow, SeriesPredictRequest } from '@/lib/types'
import { cn, fmtPct, fmtSigned, fmtSpread } from '@/lib/utils'
import {
  InlineError,
  ProbSplitBar,
  SegmentedControl,
  TeamDot,
  TeamSelect,
} from '@/components/ui'
import { DecisionTierBadge } from '@/components/decision-tier-badge'

type PlayoffVersionId = 'playoffs_v5' | 'playoffs_v4' | 'playoffs_v3' | 'playoffs_v2' | 'playoffs_v1'

function parsePlayoffVersion(raw: string | null): PlayoffVersionId {
  const norm = raw?.trim().toLowerCase() ?? ''
  if (norm === 'v1' || norm === 'playoffs_v1') return 'playoffs_v1'
  if (norm === 'v2' || norm === 'playoffs_v2') return 'playoffs_v2'
  if (norm === 'v3' || norm === 'playoffs_v3') return 'playoffs_v3'
  if (norm === 'v4' || norm === 'playoffs_v4') return 'playoffs_v4'
  if (norm === 'v5' || norm === 'playoffs_v5') return 'playoffs_v5'
  return 'playoffs_v5'
}

interface LengthBarItem {
  key: string
  label: string
  side: 'higher' | 'lower'
  games: number
  prob: number
}

function normalizeLengthBars(
  lengthProbs: Record<string, number> | undefined,
  highAbbr: string,
  lowAbbr: string,
  highId: string,
  lowId: string,
): LengthBarItem[] {
  const buckets: Record<string, number> = {
    'higher-4': 0,
    'higher-5': 0,
    'higher-6': 0,
    'higher-7': 0,
    'lower-4': 0,
    'lower-5': 0,
    'lower-6': 0,
    'lower-7': 0,
  }

  if (lengthProbs) {
    const hTokens = ['higher', 'high', 'h', highAbbr.toLowerCase(), highId.toLowerCase()]
    const lTokens = ['lower', 'low', 'l', lowAbbr.toLowerCase(), lowId.toLowerCase()]

    for (const [rawKey, rawVal] of Object.entries(lengthProbs)) {
      if (typeof rawVal !== 'number' || Number.isNaN(rawVal)) continue
      const val = rawVal > 1 ? rawVal / 100 : rawVal
      const k = rawKey.toLowerCase().trim()

      // Score notation like "4-0", "4-1", "4-2", "4-3", "0-4", "1-4", "2-4", "3-4"
      const scoreMatch = k.match(/^([0-4])\s*[-:]\s*([0-4])$/)
      if (scoreMatch) {
        const hw = Number(scoreMatch[1])
        const lw = Number(scoreMatch[2])
        const total = hw + lw
        if (hw === 4 && total >= 4 && total <= 7) {
          buckets[`higher-${total}`] += val
          continue
        }
        if (lw === 4 && total >= 4 && total <= 7) {
          buckets[`lower-${total}`] += val
          continue
        }
      }

      const numMatch = k.match(/([4-7])/)
      if (!numMatch) continue
      const games = Number(numMatch[1])

      const isLower = lTokens.some(
        (tok) => k.startsWith(`${tok}_`) || k.startsWith(`${tok} `) || k.startsWith(`${tok}-`) || k === `${tok}${games}`,
      )
      const isHigher = hTokens.some(
        (tok) => k.startsWith(`${tok}_`) || k.startsWith(`${tok} `) || k.startsWith(`${tok}-`) || k === `${tok}${games}`,
      )

      if (isLower && !isHigher) {
        buckets[`lower-${games}`] += val
      } else if (isHigher) {
        buckets[`higher-${games}`] += val
      }
    }
  }

  return [
    { key: 'higher-4', label: `${highAbbr} in 4`, side: 'higher', games: 4, prob: buckets['higher-4'] },
    { key: 'higher-5', label: `${highAbbr} in 5`, side: 'higher', games: 5, prob: buckets['higher-5'] },
    { key: 'higher-6', label: `${highAbbr} in 6`, side: 'higher', games: 6, prob: buckets['higher-6'] },
    { key: 'higher-7', label: `${highAbbr} in 7`, side: 'higher', games: 7, prob: buckets['higher-7'] },
    { key: 'lower-7', label: `${lowAbbr} in 7`, side: 'lower', games: 7, prob: buckets['lower-7'] },
    { key: 'lower-6', label: `${lowAbbr} in 6`, side: 'lower', games: 6, prob: buckets['lower-6'] },
    { key: 'lower-5', label: `${lowAbbr} in 5`, side: 'lower', games: 5, prob: buckets['lower-5'] },
    { key: 'lower-4', label: `${lowAbbr} in 4`, side: 'lower', games: 4, prob: buckets['lower-4'] },
  ]
}

export function SeriesPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const initialHigh = searchParams.get('high') || 'okc'
  const initialLow = searchParams.get('low') || 'bos'
  const initialVersion = parsePlayoffVersion(searchParams.get('version'))

  const [higherSeed, setHigherSeed] = useState(initialHigh)
  const [lowerSeed, setLowerSeed] = useState(initialLow === initialHigh ? 'bos' : initialLow)
  const [modelVersion, setModelVersion] = useState<PlayoffVersionId>(initialVersion)
  const [higherWins, setHigherWins] = useState(0)
  const [lowerWins, setLowerWins] = useState(0)
  const [useZigzag, setUseZigzag] = useState(true)
  const [showInjuries, setShowInjuries] = useState(false)
  const [higherOverrides, setHigherOverrides] = useState<Record<string, boolean>>({})
  const [lowerOverrides, setLowerOverrides] = useState<Record<string, boolean>>({})

  const rankingsQuery = useQuery({
    queryKey: ['rankings'],
    queryFn: () => getRankings(),
  })

  const higherDetailQuery = useQuery({
    queryKey: ['team-detail', higherSeed],
    queryFn: () => getTeamDetail(higherSeed),
    enabled: Boolean(higherSeed),
  })

  const lowerDetailQuery = useQuery({
    queryKey: ['team-detail', lowerSeed],
    queryFn: () => getTeamDetail(lowerSeed),
    enabled: Boolean(lowerSeed),
  })

  const teams = rankingsQuery.data?.rankings ?? []
  const highMeta = useMemo(() => teams.find((t) => t.team_id === higherSeed), [teams, higherSeed])
  const lowMeta = useMemo(() => teams.find((t) => t.team_id === lowerSeed), [teams, lowerSeed])

  const highAbbr = highMeta?.abbr ?? higherSeed.toUpperCase()
  const lowAbbr = lowMeta?.abbr ?? lowerSeed.toUpperCase()

  const highRoster = higherDetailQuery.data?.roster ?? []
  const lowRoster = lowerDetailQuery.data?.roster ?? []

  const higherOutPlayers = useMemo(() => {
    const out: string[] = []
    for (const p of highRoster) {
      const def = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
      if (higherOverrides[p.player_id] ?? def) out.push(p.name)
    }
    return out
  }, [highRoster, higherOverrides])

  const lowerOutPlayers = useMemo(() => {
    const out: string[] = []
    for (const p of lowRoster) {
      const def = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
      if (lowerOverrides[p.player_id] ?? def) out.push(p.name)
    }
    return out
  }, [lowRoster, lowerOverrides])

  const seriesMutation = useMutation({
    mutationFn: (req: SeriesPredictRequest) => postSeriesPredict(req),
  })

  function buildReq(): SeriesPredictRequest {
    return {
      higher_seed: higherSeed,
      lower_seed: lowerSeed,
      higher_wins: higherWins,
      lower_wins: lowerWins,
      higher_out_players: Object.keys(higherOverrides).length > 0 ? higherOutPlayers : [],
      lower_out_players: Object.keys(lowerOverrides).length > 0 ? lowerOutPlayers : [],
      use_zigzag: useZigzag,
      model_version: modelVersion,
    }
  }

  useEffect(() => {
    if (!higherSeed || !lowerSeed || higherSeed === lowerSeed) return
    const params = new URLSearchParams()
    params.set('high', higherSeed)
    params.set('low', lowerSeed)
    if (modelVersion !== 'playoffs_v5') params.set('version', modelVersion)
    setSearchParams(params, { replace: true })
    seriesMutation.mutate(buildReq())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [higherSeed, lowerSeed, modelVersion, higherWins, lowerWins, useZigzag, higherOutPlayers, lowerOutPlayers])

  function handleSwap() {
    setHigherSeed(lowerSeed)
    setLowerSeed(higherSeed)
    setHigherWins(lowerWins)
    setLowerWins(higherWins)
    setHigherOverrides(lowerOverrides)
    setLowerOverrides(higherOverrides)
  }

  function toggleOverride(side: 'higher' | 'lower', player: PlayerImpactRow) {
    const def = player.injury_status === 'Out' || player.injury_status === 'Doubtful'
    const setter = side === 'higher' ? setHigherOverrides : setLowerOverrides
    setter((prev) => {
      const cur = prev[player.player_id] ?? def
      const next = !cur
      const copy = { ...prev }
      if (next === def) delete copy[player.player_id]
      else copy[player.player_id] = next
      return copy
    })
  }

  const res = seriesMutation.data
  const gamesPlayed = higherWins + lowerWins

  const lengthBars = useMemo(
    () => normalizeLengthBars(res?.length_probs, highAbbr, lowAbbr, higherSeed, lowerSeed),
    [res?.length_probs, highAbbr, lowAbbr, higherSeed, lowerSeed],
  )
  const maxBarProb = useMemo(
    () => Math.max(0.05, ...lengthBars.map((b) => b.prob)),
    [lengthBars],
  )

  const overrideCount = Object.keys(higherOverrides).length + Object.keys(lowerOverrides).length

  return (
    <div className="space-y-5">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-[18px] font-semibold tracking-tight text-fg">
            Best-of-7 Series Lab
          </h1>
          <span className="font-mono text-[11px] text-fg-muted">
            2-2-1-1-1 Exact DP · Trade-Churn Net + 2nd-Gen qSQ Transition
            {` · ${res?.model_version ?? modelVersion}`}
          </span>
        </div>

        {(higherWins > 0 || lowerWins > 0 || overrideCount > 0) && (
          <button
            type="button"
            onClick={() => {
              setHigherWins(0)
              setLowerWins(0)
              setHigherOverrides({})
              setLowerOverrides({})
            }}
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-hairline bg-surface px-2.5 text-[12px] text-fg-secondary transition-[color,background-color] duration-150 hover:bg-hover hover:text-fg"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset Series</span>
          </button>
        )}
      </div>

      {/* Series Controls Panel */}
      <section className="rounded-lg border border-hairline bg-surface p-3.5 surface-inset">
        <div className="grid grid-cols-1 items-end gap-3 lg:grid-cols-[1fr_auto_1fr_auto_auto_auto]">
          <TeamSelect
            label="Higher Seed (Hosts G1, G2, G5, G7)"
            value={higherSeed}
            onChange={(next) => {
              setHigherSeed(next)
              setHigherOverrides({})
            }}
            teams={teams}
            excludeTeamId={lowerSeed}
          />

          <button
            type="button"
            onClick={handleSwap}
            title="Swap Higher and Lower seeds"
            aria-label="Swap seeds"
            className="inline-flex h-9 w-9 items-center justify-center justify-self-center rounded-md border border-hairline bg-elevated text-fg-secondary transition-[color,background-color,border-color] duration-150 hover:border-strong hover:bg-hover hover:text-fg"
          >
            <ArrowLeftRight className="h-4 w-4" />
          </button>

          <TeamSelect
            label="Lower Seed (Hosts G3, G4, G6)"
            value={lowerSeed}
            onChange={(next) => {
              setLowerSeed(next)
              setLowerOverrides({})
            }}
            teams={teams}
            excludeTeamId={higherSeed}
          />

          {/* Current Series Score */}
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Current Score ({highAbbr}–{lowAbbr})
            </span>
            <div className="flex items-center gap-1.5">
              <WinCountPicker value={higherWins} onChange={setHigherWins} label={highAbbr} />
              <span className="font-mono text-[12px] text-fg-muted">–</span>
              <WinCountPicker value={lowerWins} onChange={setLowerWins} label={lowAbbr} />
            </div>
          </div>

          {/* Playoffs Model Version */}
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Playoffs Engine
            </span>
            <SegmentedControl<PlayoffVersionId>
              value={modelVersion}
              onChange={setModelVersion}
              options={[
                { value: 'playoffs_v5', label: 'v5' },
                { value: 'playoffs_v4', label: 'v4' },
                { value: 'playoffs_v3', label: 'v3' },
                { value: 'playoffs_v2', label: 'v2' },
                { value: 'playoffs_v1', label: 'v1' },
              ]}
            />
          </div>

          {/* Zigzag toggle */}
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Dynamics
            </span>
            <button
              type="button"
              onClick={() => setUseZigzag((v) => !v)}
              className={cn(
                'h-9 rounded-md border px-3 font-mono text-[12px] font-medium transition-[color,background-color,border-color] duration-150',
                useZigzag
                  ? 'border-accent/40 bg-accent-soft text-accent'
                  : 'border-hairline bg-elevated text-fg-secondary hover:text-fg',
              )}
            >
              Zig-Zag: {useZigzag ? 'ON' : 'OFF'}
            </button>
          </div>
        </div>

        {/* Collapsible Injury Override Drawer */}
        <div className="mt-3 border-t border-hairline pt-2.5">
          <button
            type="button"
            onClick={() => setShowInjuries((v) => !v)}
            className="inline-flex items-center gap-1.5 text-[12px] font-medium text-fg-secondary transition-colors duration-150 hover:text-fg"
          >
            {showInjuries ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            <span>
              Series Injury Overrides
              {overrideCount > 0 ? ` (${overrideCount} edited)` : ''}
            </span>
          </button>

          {showInjuries && (
            <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-2">
              <CompactRosterOverrides
                title={`${highAbbr} Rotation`}
                players={highRoster}
                overrides={higherOverrides}
                onToggle={(p) => toggleOverride('higher', p)}
              />
              <CompactRosterOverrides
                title={`${lowAbbr} Rotation`}
                players={lowRoster}
                overrides={lowerOverrides}
                onToggle={(p) => toggleOverride('lower', p)}
              />
            </div>
          )}
        </div>
      </section>

      {seriesMutation.isError && (
        <InlineError
          title="Series simulation failed"
          message={
            seriesMutation.error instanceof Error ? seriesMutation.error.message : undefined
          }
          onRetry={() => seriesMutation.mutate(buildReq())}
        />
      )}

      {res && (
        <>
          {/* Series Win Probability Hero Strip */}
          <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
            <div className="p-4 sm:p-5">
              <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <TeamDot color={highMeta?.color} size="md" />
                    <span className="text-[14px] font-semibold text-fg">
                      {highMeta?.name ?? highAbbr}
                    </span>
                    <span className="font-mono text-[11px] text-fg-muted">HIGH SEED</span>
                  </div>
                  <div className="mt-1 tabular-mono text-[28px] font-semibold tracking-tight text-fg sm:text-[32px]">
                    {fmtPct(res.series_win_prob_higher, 1)}
                  </div>
                </div>

                <div className="text-center">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                    Expected Length
                  </div>
                  <div className="mt-0.5 tabular-mono text-[18px] font-semibold text-fg">
                    {res.expected_games.toFixed(2)}g
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] tabular-nums text-fg-muted">
                    Series {res.higher_wins}–{res.lower_wins}
                  </div>
                </div>

                <div className="text-right">
                  <div className="flex items-center justify-end gap-2">
                    <span className="font-mono text-[11px] text-fg-muted">LOW SEED</span>
                    <span className="text-[14px] font-semibold text-fg">
                      {lowMeta?.name ?? lowAbbr}
                    </span>
                    <TeamDot color={lowMeta?.color} size="md" />
                  </div>
                  <div className="mt-1 tabular-mono text-[28px] font-semibold tracking-tight text-fg sm:text-[32px]">
                    {fmtPct(res.series_win_prob_lower, 1)}
                  </div>
                </div>
              </div>

              <ProbSplitBar
                leftProb={res.series_win_prob_higher}
                leftColor="var(--accent-blue)"
                rightColor="var(--border-strong)"
                height="lg"
                className="mt-4"
              />
            </div>
          </section>

          {/* Series Decision-Tree Conviction Tier */}
          {res.decision_tier && (
            <DecisionTierBadge decisionTier={res.decision_tier} variant="panel" />
          )}

          {/* 2-2-1-1-1 Per-Game Win-Prob Grid */}
          <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
              <h2 className="text-[13px] font-semibold text-fg">
                2-2-1-1-1 Per-Game Schedule &amp; Win Odds
              </h2>
              <span className="font-mono text-[11px] text-fg-muted">
                Win probability shown for {highAbbr} (Higher Seed)
              </span>
            </div>

            <div className="grid grid-cols-2 divide-y divide-hairline sm:grid-cols-4 lg:grid-cols-7 lg:divide-x lg:divide-y-0">
              {res.games.map((slot) => {
                const isHighHost = slot.host === 'higher'
                const isCompleted = slot.game_num <= gamesPlayed
                const isNext = slot.game_num === gamesPlayed + 1
                const hostAbbr = isHighHost ? highAbbr : lowAbbr

                return (
                  <div
                    key={slot.game_num}
                    className={cn(
                      'flex flex-col justify-between gap-2.5 p-3 transition-colors duration-150',
                      isCompleted && 'opacity-45',
                      isNext && 'bg-accent-soft/40',
                    )}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[12px] font-semibold text-fg">
                        G{slot.game_num}
                      </span>
                      <span
                        className={cn(
                          'font-mono text-[10px] uppercase',
                          isHighHost ? 'text-accent' : 'text-fg-muted',
                        )}
                      >
                        @ {hostAbbr}
                      </span>
                    </div>

                    <div>
                      <div className="tabular-mono text-[18px] font-semibold text-fg">
                        {fmtPct(slot.prob_higher, 1)}
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-fg-secondary">
                        {fmtSpread(slot.fair_spread_higher, highAbbr, lowAbbr)}
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="h-1.5 w-full overflow-hidden rounded-sm bg-elevated">
                        <div
                          className={cn(
                            'h-full transition-[width] duration-200',
                            slot.prob_higher >= 0.5 ? 'bg-accent' : 'bg-fg/45',
                          )}
                          style={{ width: `${Math.round(slot.prob_higher * 100)}%` }}
                        />
                      </div>
                      <div className="font-mono text-[10px] text-fg-muted">
                        {isCompleted
                          ? 'Played'
                          : isNext
                            ? 'Next Game'
                            : slot.game_num >= 5
                              ? 'If Necessary'
                              : 'Scheduled'}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          </section>

          {/* 8-Bar Series Length Distribution */}
          <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
              <h2 className="text-[13px] font-semibold text-fg">Series Length Distribution</h2>
              <div className="flex items-center gap-3 font-mono text-[11px] text-fg-muted">
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-2 w-2 rounded-[1px] bg-accent" />
                  {highAbbr} wins ({fmtPct(res.series_win_prob_higher, 1)})
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-2 w-2 rounded-[1px] bg-fg/45" />
                  {lowAbbr} wins ({fmtPct(res.series_win_prob_lower, 1)})
                </span>
              </div>
            </div>

            <div className="p-4">
              <div className="grid h-44 grid-cols-8 items-end gap-2 sm:gap-3">
                {lengthBars.map((bar) => {
                  const pctHeight = Math.max(
                    bar.prob > 0 ? 4 : 0,
                    Math.round((bar.prob / maxBarProb) * 100),
                  )
                  return (
                    <div
                      key={bar.key}
                      className="flex h-full flex-col items-center justify-end gap-1.5"
                    >
                      <span className="tabular-mono text-[11px] font-medium text-fg">
                        {fmtPct(bar.prob, 1)}
                      </span>
                      <div className="flex w-full flex-1 items-end">
                        <div
                          className={cn(
                            'w-full rounded-t-sm transition-[height] duration-200',
                            bar.side === 'higher' ? 'bg-accent' : 'bg-fg/40',
                          )}
                          style={{ height: `${pctHeight}%` }}
                        />
                      </div>
                      <span className="text-center font-mono text-[10px] text-fg-secondary">
                        {bar.label}
                      </span>
                    </div>
                  )
                })}
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  )
}

function WinCountPicker({
  value,
  onChange,
  label,
}: {
  value: number
  onChange: (next: number) => void
  label: string
}) {
  return (
    <div
      className="inline-flex h-9 items-center rounded-md border border-hairline bg-elevated p-0.5"
      role="group"
      aria-label={`${label} series wins`}
    >
      {[0, 1, 2, 3].map((n) => (
        <button
          key={n}
          type="button"
          onClick={() => onChange(n)}
          className={cn(
            'h-full w-7 rounded-sm font-mono text-[12px] font-medium tabular-nums transition-[color,background-color] duration-150',
            value === n
              ? 'bg-surface text-fg ring-1 ring-hairline dark:bg-hover'
              : 'text-fg-secondary hover:text-fg',
          )}
        >
          {n}
        </button>
      ))}
    </div>
  )
}

function CompactRosterOverrides({
  title,
  players,
  overrides,
  onToggle,
}: {
  title: string
  players: PlayerImpactRow[]
  overrides: Record<string, boolean>
  onToggle: (p: PlayerImpactRow) => void
}) {
  const sorted = useMemo(
    () => [...players].sort((a, b) => b.par_pts - a.par_pts).slice(0, 8),
    [players],
  )
  return (
    <div className="rounded-md border border-hairline bg-elevated/40">
      <div className="border-b border-hairline px-3 py-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
        {title}
      </div>
      {sorted.length === 0 ? (
        <div className="px-3 py-3 text-[12px] text-fg-muted">No roster rows loaded.</div>
      ) : (
        <div className="divide-y divide-hairline">
          {sorted.map((p) => {
            const def = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
            const isOut = overrides[p.player_id] ?? def
            return (
              <button
                key={p.player_id}
                type="button"
                onClick={() => onToggle(p)}
                className="flex w-full items-center justify-between px-3 py-1.5 text-left text-[12px] transition-colors duration-150 hover:bg-hover"
              >
                <span className={cn('truncate', isOut ? 'text-fg-muted line-through' : 'text-fg')}>
                  {p.name}
                </span>
                <span className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
                  <span className="text-fg-secondary">{fmtSigned(p.par_pts, 1)}</span>
                  <span
                    className={cn(
                      'w-11 text-right text-[10px] font-medium uppercase',
                      isOut ? 'text-rose-600 dark:text-rose-400' : 'text-fg-muted',
                    )}
                  >
                    {isOut ? 'OUT' : 'ACT'}
                  </span>
                </span>
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}
