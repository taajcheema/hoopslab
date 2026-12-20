import { Link, useParams } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, ArrowRight } from 'lucide-react'
import { getTeamDetail } from '@/lib/api'
import { cn, fmtNum, fmtPct, fmtSigned } from '@/lib/utils'
import {
  InlineError,
  SegmentedPowerBar,
  SkeletonTableRows,
  TeamDot,
} from '@/components/ui'

export function TeamDetailPage() {
  const { teamId = '' } = useParams()

  const detailQuery = useQuery({
    queryKey: ['team-detail', teamId],
    queryFn: () => getTeamDetail(teamId),
    enabled: Boolean(teamId),
  })

  const detail = detailQuery.data
  const team = detail?.team
  const roster = detail?.roster ?? []
  const schedule = detail?.schedule ?? []

  return (
    <div className="space-y-5">
      {/* Breadcrumb + Header */}
      <div className="space-y-2.5 border-b border-hairline pb-4">
        <Link
          to="/"
          className="inline-flex items-center gap-1 font-mono text-[11px] text-fg-secondary transition-colors duration-150 hover:text-fg"
        >
          <ArrowLeft className="h-3 w-3" />
          <span>Power Ratings</span>
        </Link>

        {detailQuery.isError ? (
          <InlineError
            title={`Failed to load team "${teamId}"`}
            message={detailQuery.error instanceof Error ? detailQuery.error.message : undefined}
            onRetry={() => detailQuery.refetch()}
          />
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2.5">
                <TeamDot color={team?.color} size="md" />
                <h1 className="text-[20px] font-semibold tracking-tight text-fg">
                  {team?.name ?? teamId.toUpperCase()}
                </h1>
                {team && (
                  <span className="font-mono text-[12px] tabular-nums text-fg-secondary">
                    {team.wins}-{team.losses} · #{team.rank} Overall · {team.conf}
                    {team.conf_rank > 0 ? ` #${team.conf_rank}` : ''}
                  </span>
                )}
              </div>

              {(detail?.arena || detail?.city || team?.div) && (
                <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-fg-muted">
                  {team?.div && <span>{team.div} Division</span>}
                  {detail?.arena && (
                    <>
                      <span>·</span>
                      <span>{detail.arena}</span>
                    </>
                  )}
                  {detail?.city && (
                    <>
                      <span>·</span>
                      <span>{detail.city}</span>
                    </>
                  )}
                  {detail?.elev_ft !== null && detail?.elev_ft !== undefined && detail.elev_ft >= 1000 && (
                    <>
                      <span>·</span>
                      <span className="tabular-nums">{detail.elev_ft.toLocaleString()} ft elev</span>
                    </>
                  )}
                </div>
              )}
            </div>

            <div className="flex items-center gap-2">
              <Link
                to={`/series?high=${encodeURIComponent(teamId)}`}
                className="inline-flex h-8 items-center gap-1.5 rounded-md border border-hairline bg-surface px-3 text-[12px] font-medium text-fg transition-[background-color,border-color] duration-150 hover:border-strong hover:bg-hover"
              >
                <span>Best-of-7 Series</span>
              </Link>
              <Link
                to={`/predict?home=${encodeURIComponent(teamId)}`}
                className="inline-flex h-8 items-center gap-1.5 rounded-md bg-accent px-3 text-[12px] font-medium text-white transition-opacity duration-150 hover:opacity-90"
              >
                <span>Predict Matchup</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>
        )}
      </div>

      {/* Efficiency Splits Flat Stat Strip */}
      {team && (
        <section className="grid grid-cols-2 divide-y divide-hairline overflow-hidden rounded-lg border border-hairline bg-surface surface-inset sm:grid-cols-4 lg:grid-cols-8 lg:divide-x lg:divide-y-0">
          <MetricCell label="AdjORtg" value={fmtNum(team.adj_ortg, 1)} />
          <MetricCell label="AdjDRtg" value={fmtNum(team.adj_drtg, 1)} />
          <MetricCell
            label="AdjNet"
            value={fmtSigned(team.adj_net, 1)}
            tone={team.adj_net >= 0 ? 'pos' : 'neg'}
          />
          <MetricCell
            label="Playoff Top-8"
            value={fmtSigned(team.playoff_top8_net, 1)}
            tone={team.playoff_top8_net >= 0 ? 'pos' : 'neg'}
          />
          <MetricCell label="Pace" value={fmtNum(team.pace, 1)} />
          <MetricCell
            label="Last 10 Net"
            value={fmtSigned(team.last10_net, 1)}
            tone={team.last10_net >= 0 ? 'pos' : 'neg'}
          />
          <MetricCell
            label="Missing PAR"
            value={fmtSigned(team.missing_par, 1)}
            tone={team.missing_par <= -1 ? 'neg' : 'neutral'}
          />
          <div className="flex flex-col justify-between gap-1 px-3.5 py-2.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              Champ / Power
            </span>
            <div className="flex items-center justify-between gap-2">
              <span className="tabular-mono text-[15px] font-semibold text-fg">
                {team.champ_pct !== null && team.champ_pct !== undefined
                  ? fmtPct(team.champ_pct, 1, true)
                  : '—'}
              </span>
              <SegmentedPowerBar
                netRating={team.adj_net}
                isTopTier={team.conf_rank > 0 ? team.conf_rank <= 4 : team.rank <= 8}
              />
            </div>
          </div>
        </section>
      )}

      {/* Playoff Odds Strip (when provided by API) */}
      {detail?.playoff_odds && (
        <section className="grid grid-cols-3 divide-y divide-hairline overflow-hidden rounded-lg border border-hairline bg-surface surface-inset sm:grid-cols-6 sm:divide-x sm:divide-y-0">
          <MetricCell
            label="Proj W-L"
            value={`${fmtNum(detail.playoff_odds.proj_wins, 1)}-${fmtNum(detail.playoff_odds.proj_losses, 1)}`}
          />
          <MetricCell
            label="Avg Seed"
            value={`#${fmtNum(detail.playoff_odds.avg_seed, 1)}`}
          />
          <MetricCell
            label="Playoffs"
            value={fmtPct(detail.playoff_odds.make_playoffs_pct, 1, true)}
          />
          <MetricCell
            label="Conf Finals"
            value={fmtPct(detail.playoff_odds.conf_finals_pct, 1, true)}
          />
          <MetricCell
            label="NBA Finals"
            value={fmtPct(detail.playoff_odds.finals_pct, 1, true)}
          />
          <MetricCell
            label="Champ / Edge"
            value={
              detail.playoff_odds.champ_edge_pp !== null &&
              detail.playoff_odds.champ_edge_pp !== undefined
                ? `${fmtPct(detail.playoff_odds.champ_pct, 1, true)} (${fmtSigned(detail.playoff_odds.champ_edge_pp, 1)}pp)`
                : fmtPct(detail.playoff_odds.champ_pct, 1, true)
            }
            tone={
              detail.playoff_odds.champ_edge_pp && detail.playoff_odds.champ_edge_pp >= 1.5
                ? 'pos'
                : detail.playoff_odds.champ_edge_pp && detail.playoff_odds.champ_edge_pp <= -1.5
                  ? 'neg'
                  : 'neutral'
            }
          />
        </section>
      )}

      {/* Roster PAR & Injury Table */}
      <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
          <div className="flex items-center gap-2">
            <h2 className="text-[13px] font-semibold text-fg">Roster PAR &amp; Injury Report</h2>
            <span className="font-mono text-[11px] tabular-nums text-fg-muted">
              {roster.length} players
            </span>
          </div>
          <Link
            to={`/predict?home=${encodeURIComponent(teamId)}`}
            className="font-mono text-[11px] text-accent transition-opacity duration-150 hover:opacity-80"
          >
            Simulate injury overrides in Matchup Lab →
          </Link>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                <th className="px-3.5 py-2 font-medium">Player</th>
                <th className="px-2.5 py-2 font-medium">Pos</th>
                <th className="px-2.5 py-2 text-right font-medium">GP</th>
                <th className="px-2.5 py-2 text-right font-medium">MPG</th>
                <th className="px-2.5 py-2 text-right font-medium">BPM (PIT)</th>
                <th className="px-2.5 py-2 text-right font-medium">PAR Pts</th>
                <th className="px-3.5 py-2 text-right font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline text-[13px]">
              {detailQuery.isLoading ? (
                <SkeletonTableRows rows={8} cols={7} />
              ) : roster.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted">
                    No player impact logs loaded for this team.
                  </td>
                </tr>
              ) : (
                [...roster]
                  .sort((a, b) => b.par_pts - a.par_pts)
                  .map((p) => {
                    const isOut = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
                    const isWarn = p.injury_status === 'Questionable'
                    return (
                      <tr
                        key={p.player_id}
                        className="transition-colors duration-150 hover:bg-hover"
                      >
                        <td className="px-3.5 py-2">
                          <div className="font-medium text-fg">{p.name}</div>
                          {p.injury_note && (
                            <div className="font-mono text-[10px] text-fg-muted">
                              {p.injury_note}
                            </div>
                          )}
                        </td>
                        <td className="px-2.5 py-2 font-mono text-[11px] text-fg-muted">
                          {p.position || '—'}
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {p.gp}
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {fmtNum(p.mpg, 1)}
                        </td>
                        <td
                          className={cn(
                            'px-2.5 py-2 text-right tabular-mono text-[12px]',
                            p.bpm_pit > 0
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : p.bpm_pit < 0
                                ? 'text-fg-secondary'
                                : 'text-fg-muted',
                          )}
                        >
                          {fmtSigned(p.bpm_pit, 1)}
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px] font-medium text-fg">
                          {fmtSigned(p.par_pts, 2)}
                        </td>
                        <td className="px-3.5 py-2 text-right font-mono text-[11px]">
                          <span
                            className={cn(
                              isOut
                                ? 'font-medium text-rose-600 dark:text-rose-400'
                                : isWarn
                                  ? 'font-medium text-amber-700 dark:text-amber-400'
                                  : 'text-fg-muted',
                            )}
                          >
                            {p.injury_status}
                          </span>
                        </td>
                      </tr>
                    )
                  })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Upcoming / Recent Schedule (when provided by API) */}
      {schedule.length > 0 && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="border-b border-hairline px-3.5 py-2.5">
            <h2 className="text-[13px] font-semibold text-fg">Upcoming &amp; Recent Schedule</h2>
          </div>
          <div className="divide-y divide-hairline">
            {schedule.slice(0, 10).map((g, idx) => {
              const homeParam = g.is_home ? teamId : g.opponent
              const awayParam = g.is_home ? g.opponent : teamId
              return (
                <Link
                  key={g.game_id ?? `${g.game_date}-${idx}`}
                  to={`/predict?away=${encodeURIComponent(awayParam)}&home=${encodeURIComponent(homeParam)}`}
                  className="group flex items-center justify-between gap-3 px-3.5 py-2 text-[13px] transition-colors duration-150 hover:bg-hover"
                >
                  <div className="flex items-center gap-3">
                    <span className="w-24 font-mono text-[11px] tabular-nums text-fg-muted">
                      {g.game_date}
                    </span>
                    <span className="font-mono text-[11px] text-fg-muted">
                      {g.is_home ? 'vs' : '@'}
                    </span>
                    <span className="font-medium text-fg">
                      {g.opponent_name ?? g.opponent_abbr ?? g.opponent.toUpperCase()}
                    </span>
                  </div>

                  <div className="flex items-center gap-3 font-mono text-[12px] tabular-nums">
                    {g.completed && g.team_score !== null && g.opp_score !== null ? (
                      <span
                        className={cn(
                          g.team_score! > g.opp_score!
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : 'text-rose-600 dark:text-rose-400',
                        )}
                      >
                        {g.team_score! > g.opp_score! ? 'W' : 'L'} {g.team_score}–{g.opp_score}
                      </span>
                    ) : g.win_prob !== null && g.win_prob !== undefined ? (
                      <span className="text-fg-secondary">{fmtPct(g.win_prob, 1)}</span>
                    ) : (
                      <span className="text-fg-muted">Predict</span>
                    )}
                    <ArrowRight className="h-3.5 w-3.5 text-fg-muted opacity-0 transition-opacity duration-150 group-hover:opacity-100" />
                  </div>
                </Link>
              )
            })}
          </div>
        </section>
      )}
    </div>
  )
}

function MetricCell({
  label,
  value,
  tone = 'neutral',
}: {
  label: string
  value: string
  tone?: 'pos' | 'neg' | 'neutral'
}) {
  return (
    <div className="flex flex-col justify-between gap-1 px-3.5 py-2.5">
      <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
        {label}
      </span>
      <span
        className={cn(
          'tabular-mono text-[15px] font-semibold',
          tone === 'pos'
            ? 'text-emerald-600 dark:text-emerald-400'
            : tone === 'neg'
              ? 'text-rose-600 dark:text-rose-400'
              : 'text-fg',
        )}
      >
        {value}
      </span>
    </div>
  )
}
