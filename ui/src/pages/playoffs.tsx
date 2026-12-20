import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { ArrowRight, ArrowUpDown, RefreshCw } from 'lucide-react'
import { getPlayoffSim } from '@/lib/api'
import type { ConferenceType, PlayoffTeamOdds } from '@/lib/types'
import { cn, fmtNum, fmtPct, fmtSigned } from '@/lib/utils'
import {
  InlineError,
  SegmentedControl,
  SkeletonTableRows,
  TeamDot,
} from '@/components/ui'

type ConfFilter = 'All' | ConferenceType
type SimCountOption = '2000' | '10000' | '25000'
type OddsSortKey =
  | 'proj_wins'
  | 'make_playin_pct'
  | 'make_playoffs_pct'
  | 'top4_pct'
  | 'conf_semis_pct'
  | 'conf_finals_pct'
  | 'finals_pct'
  | 'champ_pct'
  | 'kalshi_champ_pct'
  | 'champ_edge_pp'

interface NormalizedBracketMatch {
  key: string
  label: string
  highSeed: number
  lowSeed: number
  highTeamId: string
  lowTeamId: string
  highAbbr: string
  lowAbbr: string
  highColor?: string
  lowColor?: string
  highWinProb: number | null
}

function normalizePct(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return fmtPct(val, 1, true)
}

function pctValue(val: number | null | undefined): number {
  if (val === null || val === undefined || Number.isNaN(val)) return 0
  return val
}

function extractBracketMatches(
  rawList: Record<string, unknown>[] | undefined,
  confTeams: PlayoffTeamOdds[],
  kind: 'playin' | 'r1',
): NormalizedBracketMatch[] {
  const byId = new Map(confTeams.map((t) => [t.team_id, t]))
  const byAbbr = new Map(confTeams.map((t) => [t.abbr.toUpperCase(), t]))

  const resolveTeam = (val: unknown): PlayoffTeamOdds | undefined => {
    if (typeof val !== 'string') return undefined
    return byId.get(val.toLowerCase()) ?? byAbbr.get(val.toUpperCase())
  }

  if (Array.isArray(rawList) && rawList.length > 0) {
    const parsed: NormalizedBracketMatch[] = []
    rawList.forEach((item, idx) => {
      const highObj = resolveTeam(
        item.higher_seed ?? item.high_team ?? item.home_team ?? item.team_a ?? item.higher_abbr ?? item.high_abbr,
      )
      const lowObj = resolveTeam(
        item.lower_seed ?? item.low_team ?? item.away_team ?? item.team_b ?? item.lower_abbr ?? item.low_abbr,
      )
      const highTeamId =
        highObj?.team_id ??
        String(item.higher_seed ?? item.high_team ?? item.home_team ?? '').toLowerCase()
      const lowTeamId =
        lowObj?.team_id ??
        String(item.lower_seed ?? item.low_team ?? item.away_team ?? '').toLowerCase()
      if (!highTeamId || !lowTeamId) return

      const rawProb =
        typeof item.series_win_prob_higher === 'number'
          ? item.series_win_prob_higher
          : typeof item.higher_win_prob === 'number'
            ? item.higher_win_prob
            : typeof item.prob_higher === 'number'
              ? item.prob_higher
              : typeof item.high_win_prob === 'number'
                ? item.high_win_prob
                : typeof item.win_prob_home === 'number'
                  ? item.win_prob_home
                  : null

      parsed.push({
        key: `${kind}-${idx}-${highTeamId}-${lowTeamId}`,
        label: String(
          item.label ??
            item.slot ??
            (kind === 'playin' ? (idx === 0 ? '7 vs 8' : '9 vs 10') : `R1 #${idx + 1}`),
        ),
        highSeed: Number(
          item.higher_seed_num ??
            item.high_seed ??
            item.seed_a ??
            (kind === 'playin' ? (idx === 0 ? 7 : 9) : idx + 1),
        ),
        lowSeed: Number(
          item.lower_seed_num ??
            item.low_seed ??
            item.seed_b ??
            (kind === 'playin' ? (idx === 0 ? 8 : 10) : 8 - idx),
        ),
        highTeamId,
        lowTeamId,
        highAbbr:
          highObj?.abbr ??
          String(item.higher_abbr ?? item.high_abbr ?? highTeamId.toUpperCase()),
        lowAbbr:
          lowObj?.abbr ??
          String(item.lower_abbr ?? item.low_abbr ?? lowTeamId.toUpperCase()),
        highColor:
          typeof item.higher_color === 'string' ? item.higher_color : highObj?.color,
        lowColor:
          typeof item.lower_color === 'string' ? item.lower_color : lowObj?.color,
        highWinProb: rawProb !== null ? (rawProb > 1 ? rawProb / 100 : rawProb) : null,
      })
    })
    if (parsed.length > 0) return parsed
  }

  // Fallback derived cleanly from conference projected seeds (sorted by avg_seed / proj_wins)
  const seeded = [...confTeams].sort((a, b) => a.avg_seed - b.avg_seed || b.proj_wins - a.proj_wins)
  if (kind === 'playin') {
    const pairs: Array<[number, number, string]> = [
      [7, 8, '7v8 · Winner → #7'],
      [9, 10, '9v10 · Winner plays 7v8 L'],
    ]
    const fallback: NormalizedBracketMatch[] = []
    for (const [sA, sB, label] of pairs) {
      const tA = seeded[sA - 1]
      const tB = seeded[sB - 1]
      if (!tA || !tB) continue
      fallback.push({
        key: `playin-${sA}-${sB}`,
        label,
        highSeed: sA,
        lowSeed: sB,
        highTeamId: tA.team_id,
        lowTeamId: tB.team_id,
        highAbbr: tA.abbr,
        lowAbbr: tB.abbr,
        highColor: tA.color,
        lowColor: tB.color,
        highWinProb: null,
      })
    }
    return fallback
  }

  const r1Pairs: Array<[number, number]> = [
    [1, 8],
    [4, 5],
    [3, 6],
    [2, 7],
  ]
  const fallbackR1: NormalizedBracketMatch[] = []
  for (const [sA, sB] of r1Pairs) {
    const tA = seeded[sA - 1]
    const tB = seeded[sB - 1]
    if (!tA || !tB) continue
    fallbackR1.push({
      key: `r1-${sA}-${sB}`,
      label: `Seed ${sA} vs ${sB}`,
      highSeed: sA,
      lowSeed: sB,
      highTeamId: tA.team_id,
      lowTeamId: tB.team_id,
      highAbbr: tA.abbr,
      lowAbbr: tB.abbr,
      highColor: tA.color,
      lowColor: tB.color,
      highWinProb: null,
    })
  }
  return fallbackR1
}

export function PlayoffsPage() {
  const navigate = useNavigate()
  const [nSimsOpt, setNSimsOpt] = useState<SimCountOption>('10000')
  const [seed, setSeed] = useState(42)
  const [confFilter, setConfFilter] = useState<ConfFilter>('All')
  const [sortKey, setSortKey] = useState<OddsSortKey>('champ_pct')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')

  const nSims = Number(nSimsOpt)

  const simQuery = useQuery({
    queryKey: ['playoffs-sim', nSims, seed],
    queryFn: () => getPlayoffSim(nSims, seed),
  })

  const allOdds = simQuery.data?.team_odds ?? []

  const eastTeams = useMemo(() => allOdds.filter((t) => t.conf === 'East'), [allOdds])
  const westTeams = useMemo(() => allOdds.filter((t) => t.conf === 'West'), [allOdds])

  const eastPlayIn = useMemo(
    () =>
      extractBracketMatches(
        simQuery.data?.projected_playin?.East ?? simQuery.data?.projected_playin?.east,
        eastTeams,
        'playin',
      ),
    [simQuery.data, eastTeams],
  )
  const westPlayIn = useMemo(
    () =>
      extractBracketMatches(
        simQuery.data?.projected_playin?.West ?? simQuery.data?.projected_playin?.west,
        westTeams,
        'playin',
      ),
    [simQuery.data, westTeams],
  )
  const eastR1 = useMemo(
    () =>
      extractBracketMatches(
        simQuery.data?.projected_r1?.East ?? simQuery.data?.projected_r1?.east,
        eastTeams,
        'r1',
      ),
    [simQuery.data, eastTeams],
  )
  const westR1 = useMemo(
    () =>
      extractBracketMatches(
        simQuery.data?.projected_r1?.West ?? simQuery.data?.projected_r1?.west,
        westTeams,
        'r1',
      ),
    [simQuery.data, westTeams],
  )

  const tableRows = useMemo(() => {
    const filtered =
      confFilter === 'All' ? allOdds : allOdds.filter((t) => t.conf === confFilter)
    const mul = sortDir === 'asc' ? 1 : -1
    return [...filtered].sort((a, b) => {
      const av = (a[sortKey] ?? -999) as number
      const bv = (b[sortKey] ?? -999) as number
      return (av - bv) * mul
    })
  }, [allOdds, confFilter, sortKey, sortDir])

  function handleSort(key: OddsSortKey) {
    if (sortKey === key) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    } else {
      setSortKey(key)
      setSortDir('desc')
    }
  }

  return (
    <div className="space-y-5">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-[18px] font-semibold tracking-tight text-fg">
            Play-In &amp; Playoffs Simulator
          </h1>
          <span className="font-mono text-[11px] tabular-nums text-fg-muted">
            {simQuery.data ? `${simQuery.data.n_sims.toLocaleString()} trials` : `${nSims.toLocaleString()} trials`}
            {' · '}seed {simQuery.data?.seed ?? seed}
            {simQuery.data?.as_of_date ? ` · ${simQuery.data.as_of_date}` : ''}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl<SimCountOption>
            value={nSimsOpt}
            onChange={setNSimsOpt}
            size="xs"
            options={[
              { value: '2000', label: '2k' },
              { value: '10000', label: '10k' },
              { value: '25000', label: '25k' },
            ]}
          />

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

          <button
            type="button"
            onClick={() => setSeed((s) => s + 1)}
            disabled={simQuery.isFetching}
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-hairline bg-surface px-2.5 text-[12px] text-fg-secondary transition-[color,background-color] duration-150 hover:bg-hover hover:text-fg disabled:opacity-50"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Resim</span>
          </button>
        </div>
      </div>

      {simQuery.isError && (
        <InlineError
          title="Playoff simulation failed"
          message={simQuery.error instanceof Error ? simQuery.error.message : undefined}
          onRetry={() => simQuery.refetch()}
        />
      )}

      {/* Visual East & West Play-In + Best-of-7 Projected Bracket Tree */}
      {(eastR1.length > 0 || westR1.length > 0) && (
        <section className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          {(confFilter === 'All' || confFilter === 'East') && (
            <ConferenceBracketPanel
              conference="Eastern Conference"
              playIn={eastPlayIn}
              round1={eastR1}
              topContenders={[...eastTeams]
                .sort((a, b) => b.conf_finals_pct - a.conf_finals_pct)
                .slice(0, 2)}
            />
          )}
          {(confFilter === 'All' || confFilter === 'West') && (
            <ConferenceBracketPanel
              conference="Western Conference"
              playIn={westPlayIn}
              round1={westR1}
              topContenders={[...westTeams]
                .sort((a, b) => b.conf_finals_pct - a.conf_finals_pct)
                .slice(0, 2)}
            />
          )}
        </section>
      )}

      {/* Sortable 30-Team Monte Carlo Odds Table */}
      <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
          <div className="flex items-center gap-2">
            <h2 className="text-[13px] font-semibold text-fg">
              Monte Carlo Championship &amp; Round Odds
            </h2>
            <span className="font-mono text-[11px] tabular-nums text-fg-muted">
              {tableRows.length} teams
            </span>
          </div>
          <span className="font-mono text-[11px] text-fg-muted">
            Edge = HoopsLab Champ% − Kalshi KXNBA%
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                <th className="px-3 py-2 font-medium">Team</th>
                <th className="hidden px-2.5 py-2 text-right font-medium sm:table-cell">Curr</th>
                <OddsTh label="Proj W-L" active={sortKey === 'proj_wins'} onClick={() => handleSort('proj_wins')} />
                <OddsTh label="Play-In" active={sortKey === 'make_playin_pct'} onClick={() => handleSort('make_playin_pct')} className="hidden md:table-cell" />
                <OddsTh label="Playoffs" active={sortKey === 'make_playoffs_pct'} onClick={() => handleSort('make_playoffs_pct')} />
                <OddsTh label="Top 4" active={sortKey === 'top4_pct'} onClick={() => handleSort('top4_pct')} className="hidden lg:table-cell" />
                <OddsTh label="R2" active={sortKey === 'conf_semis_pct'} onClick={() => handleSort('conf_semis_pct')} className="hidden md:table-cell" />
                <OddsTh label="Conf Fin" active={sortKey === 'conf_finals_pct'} onClick={() => handleSort('conf_finals_pct')} className="hidden sm:table-cell" />
                <OddsTh label="Finals" active={sortKey === 'finals_pct'} onClick={() => handleSort('finals_pct')} />
                <OddsTh label="Champ" active={sortKey === 'champ_pct'} onClick={() => handleSort('champ_pct')} />
                <OddsTh label="Kalshi" active={sortKey === 'kalshi_champ_pct'} onClick={() => handleSort('kalshi_champ_pct')} className="hidden sm:table-cell" />
                <OddsTh label="Edge" active={sortKey === 'champ_edge_pp'} onClick={() => handleSort('champ_edge_pp')} />
                <th className="w-7 px-2 py-2" aria-hidden="true" />
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline text-[13px]">
              {simQuery.isLoading ? (
                <SkeletonTableRows rows={10} cols={13} />
              ) : (
                tableRows.map((row) => {
                  const champPctVal = pctValue(row.champ_pct)
                  const edge = row.champ_edge_pp

                  return (
                    <tr
                      key={row.team_id}
                      onClick={() => navigate(`/teams/${row.team_id}`)}
                      className="group cursor-pointer transition-colors duration-150 hover:bg-hover"
                    >
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2">
                          <TeamDot color={row.color} size="sm" />
                          <span className="font-medium text-fg">{row.name}</span>
                          <span className="font-mono text-[10px] text-fg-muted">
                            {row.conf}
                          </span>
                        </div>
                      </td>
                      <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-muted sm:table-cell">
                        {row.current_wins}-{row.current_losses}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                        {fmtNum(row.proj_wins, 1)}-{fmtNum(row.proj_losses, 1)}
                      </td>
                      <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary md:table-cell">
                        {normalizePct(row.make_playin_pct)}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                        {normalizePct(row.make_playoffs_pct)}
                      </td>
                      <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary lg:table-cell">
                        {normalizePct(row.top4_pct)}
                      </td>
                      <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary md:table-cell">
                        {normalizePct(row.conf_semis_pct)}
                      </td>
                      <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary sm:table-cell">
                        {normalizePct(row.conf_finals_pct)}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                        {normalizePct(row.finals_pct)}
                      </td>
                      <td
                        className={cn(
                          'px-2.5 py-2 text-right tabular-mono text-[12px] font-semibold',
                          champPctVal >= 10
                            ? 'text-accent'
                            : champPctVal >= 1
                              ? 'text-fg'
                              : 'text-fg-muted',
                        )}
                      >
                        {normalizePct(row.champ_pct)}
                      </td>
                      <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary sm:table-cell">
                        {row.kalshi_champ_pct !== null && row.kalshi_champ_pct !== undefined
                          ? normalizePct(row.kalshi_champ_pct)
                          : '—'}
                      </td>
                      <td
                        className={cn(
                          'px-2.5 py-2 text-right tabular-mono text-[12px] font-medium',
                          edge !== null && edge !== undefined
                            ? edge >= 1.5
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : edge <= -1.5
                                ? 'text-rose-600 dark:text-rose-400'
                                : 'text-fg-secondary'
                            : 'text-fg-muted',
                        )}
                      >
                        {edge !== null && edge !== undefined ? fmtSigned(edge, 1, 'pp') : '—'}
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
      </section>
    </div>
  )
}

function ConferenceBracketPanel({
  conference,
  playIn,
  round1,
  topContenders,
}: {
  conference: string
  playIn: NormalizedBracketMatch[]
  round1: NormalizedBracketMatch[]
  topContenders: PlayoffTeamOdds[]
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
        <h2 className="text-[13px] font-semibold text-fg">{conference} Projected Bracket</h2>
        <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
          Click matchup → Series Lab
        </span>
      </div>

      <div className="grid grid-cols-1 divide-y divide-hairline sm:grid-cols-[0.95fr_1.15fr] sm:divide-x sm:divide-y-0">
        {/* Play-In Column */}
        <div className="flex flex-col justify-between gap-3 p-3.5">
          <div>
            <div className="mb-2 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              Play-In Tournament (Single Elim)
            </div>
            <div className="space-y-2">
              {playIn.map((m) => (
                <Link
                  key={m.key}
                  to={`/predict?away=${encodeURIComponent(m.lowTeamId)}&home=${encodeURIComponent(m.highTeamId)}&mode=playoffs`}
                  className="block rounded-md border border-hairline bg-elevated/50 p-2.5 transition-[background-color,border-color] duration-150 hover:border-strong hover:bg-hover"
                >
                  <div className="mb-1.5 font-mono text-[10px] text-fg-muted">{m.label}</div>
                  <div className="space-y-1 font-mono text-[12px] tabular-nums">
                    <div className="flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 font-sans font-medium text-fg">
                        <span className="font-mono text-[10px] text-fg-muted">#{m.highSeed}</span>
                        <TeamDot color={m.highColor} size="xs" />
                        {m.highAbbr}
                      </span>
                      <span className="text-fg">
                        {m.highWinProb !== null ? fmtPct(m.highWinProb, 0) : '—'}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 font-sans text-fg-secondary">
                        <span className="font-mono text-[10px] text-fg-muted">#{m.lowSeed}</span>
                        <TeamDot color={m.lowColor} size="xs" />
                        {m.lowAbbr}
                      </span>
                      <span className="text-fg-secondary">
                        {m.highWinProb !== null ? fmtPct(1 - m.highWinProb, 0) : '—'}
                      </span>
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          </div>

          {topContenders.length > 0 && (
            <div className="border-t border-hairline pt-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                Projected Conf Finals Leaders
              </div>
              <div className="mt-1.5 flex items-center justify-between gap-2">
                {topContenders.map((t) => (
                  <Link
                    key={t.team_id}
                    to={`/teams/${t.team_id}`}
                    className="inline-flex items-center gap-1.5 font-mono text-[11px] tabular-nums text-fg transition-colors duration-150 hover:text-accent"
                  >
                    <TeamDot color={t.color} size="xs" />
                    <span className="font-semibold">{t.abbr}</span>
                    <span className="text-fg-muted">{normalizePct(t.conf_finals_pct)}</span>
                  </Link>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Round 1 Best-of-7 Column */}
        <div className="p-3.5">
          <div className="mb-2 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
            First Round (Best-of-7 · 2-2-1-1-1)
          </div>
          <div className="space-y-2">
            {round1.map((m) => (
              <Link
                key={m.key}
                to={`/series?high=${encodeURIComponent(m.highTeamId)}&low=${encodeURIComponent(m.lowTeamId)}`}
                className="group flex items-center justify-between gap-2 rounded-md border border-hairline bg-elevated/40 px-2.5 py-2 transition-[background-color,border-color] duration-150 hover:border-strong hover:bg-hover"
              >
                <div className="space-y-1 text-[12px]">
                  <div className="flex items-center gap-1.5 font-medium text-fg">
                    <span className="w-4 font-mono text-[10px] text-fg-muted">#{m.highSeed}</span>
                    <TeamDot color={m.highColor} size="xs" />
                    <span>{m.highAbbr}</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-fg-secondary">
                    <span className="w-4 font-mono text-[10px] text-fg-muted">#{m.lowSeed}</span>
                    <TeamDot color={m.lowColor} size="xs" />
                    <span>{m.lowAbbr}</span>
                  </div>
                </div>

                <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
                  <div className="space-y-1 text-right">
                    <div className="font-medium text-accent">
                      {m.highWinProb !== null ? fmtPct(m.highWinProb, 1) : 'Bo7'}
                    </div>
                    <div className="text-fg-muted">
                      {m.highWinProb !== null ? fmtPct(1 - m.highWinProb, 1) : 'Sim →'}
                    </div>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-fg-muted opacity-0 transition-opacity duration-150 group-hover:opacity-100" />
                </div>
              </Link>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

function OddsTh({
  label,
  active,
  onClick,
  className,
}: {
  label: string
  active: boolean
  onClick: () => void
  className?: string
}) {
  return (
    <th className={cn('px-2.5 py-2 text-right font-medium', className)}>
      <button
        type="button"
        onClick={onClick}
        className={cn(
          'inline-flex flex-row-reverse items-center gap-1 uppercase tracking-wider transition-colors duration-150 hover:text-fg',
          active && 'text-fg',
        )}
      >
        <span>{label}</span>
        <ArrowUpDown className={cn('h-2.5 w-2.5', active ? 'text-accent' : 'opacity-40')} />
      </button>
    </th>
  )
}
