import { useQuery } from '@tanstack/react-query'
import { ChevronDown, ChevronUp, Lock } from 'lucide-react'
import { getLiveGameDetail } from '@/lib/api'
import type { LiveGameRow } from '@/lib/types'
import {
  cn,
  fmtPct,
  fmtPeriodLabel,
  fmtSigned,
  fmtSpread,
} from '@/lib/utils'
import {
  ProbSplitBar,
  StatusDot,
  SteamBadge,
  TeamDot,
} from '@/components/ui'
import {
  WinProbSparkline,
  type WinProbSample,
} from '@/components/win-prob-sparkline'
import {
  LiveRegressionBadge,
  isActiveRegressionAlert,
} from '@/components/live-regression-badge'
import { LiveCardSecondHalfStrip } from '@/components/second-half-panel'

export function LiveGameCard({
  game,
  trajectory,
  expanded,
  onToggleExpand,
  onLoadCalc,
}: {
  game: LiveGameRow
  trajectory?: WinProbSample[]
  expanded: boolean
  onToggleExpand: () => void
  onLoadCalc: () => void
}) {
  const detailQuery = useQuery({
    queryKey: ['live-game-detail', game.event_id],
    queryFn: () => getLiveGameDetail(game.event_id),
    enabled: expanded,
    staleTime: 20_000,
  })

  const awayAbbr = String(game.away.abbr ?? game.away.team_id ?? 'AWY').toUpperCase()
  const homeAbbr = String(game.home.abbr ?? game.home.team_id ?? 'HME').toUpperCase()
  const awayName = String(game.away.name ?? game.away.short ?? awayAbbr)
  const homeName = String(game.home.name ?? game.home.short ?? homeAbbr)
  const awayScore = typeof game.away.score === 'number' ? game.away.score : 0
  const homeScore = typeof game.home.score === 'number' ? game.home.score : 0
  const awayColor = typeof game.away.color === 'string' ? game.away.color : undefined
  const homeColor = typeof game.home.color === 'string' ? game.home.color : undefined

  const isLive = game.state === 'in'
  const isPost = game.state === 'post'
  const awayBox = detailQuery.data?.away_box ?? []
  const homeBox = detailQuery.data?.home_box ?? []
  const regressionAlert = game.live?.regression_alert ?? game.regression_alert ?? null
  const hasRegressionAlert = isActiveRegressionAlert(regressionAlert)
  const alertTierUpper = (regressionAlert?.tier ?? '').toUpperCase()
  const showRegressionBanner =
    hasRegressionAlert && (alertTierUpper === 'REGRESSION_BUY' || alertTierUpper === 'STRONG_LIVE_EDGE')

  return (
    <article className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      {/* Top Status Strip */}
      <div className="flex items-center justify-between gap-2 border-b border-hairline px-3.5 py-2">
        <div className="flex items-center gap-2 font-mono text-[11px]">
          <StatusDot tone={isLive ? 'emerald' : isPost ? 'muted' : 'blue'} />
          <span
            className={cn(
              'font-medium',
              isLive ? 'text-emerald-600 dark:text-emerald-400' : 'text-fg-secondary',
            )}
          >
            {isLive
              ? `${fmtPeriodLabel(game.period)} ${game.display_clock}`
              : game.status_detail || (isPost ? 'FINAL' : 'Scheduled')}
          </span>
          {game.live.live_signal && game.live.live_signal !== 'neutral' && (
            <span className="hidden text-fg-muted sm:inline">· {game.live.live_signal}</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {hasRegressionAlert && (
            <LiveRegressionBadge alert={regressionAlert} variant="compact" />
          )}
          {game.pretip_locked && (
            <span
              title="Pre-tip anchor frozen before tipoff"
              className="inline-flex items-center gap-1 rounded-sm border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] font-medium uppercase tracking-wider text-emerald-700 dark:text-emerald-400"
            >
              <Lock className="h-2.5 w-2.5" />
              <span>Pre-Tip</span>
            </span>
          )}
          <SteamBadge steam={game.steam} />
          <span className="font-mono text-[11px] tabular-nums text-fg-muted">
            Pre {fmtSpread(game.pregame_spread_home, homeAbbr, awayAbbr)}
          </span>
        </div>
      </div>

      {showRegressionBanner && regressionAlert && (
        <div className="border-b border-hairline bg-elevated/25 px-3.5 py-2">
          <LiveRegressionBadge alert={regressionAlert} variant="panel" />
        </div>
      )}

      {/* Team Scores */}
      <div className="space-y-1.5 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <TeamDot color={awayColor} size="sm" />
            <span className="truncate text-[14px] font-medium text-fg">{awayName}</span>
            {typeof game.away.record === 'string' && (
              <span className="font-mono text-[11px] text-fg-muted">{game.away.record}</span>
            )}
          </div>
          <div className="flex items-center gap-3">
            <span className="tabular-mono text-[12px] text-fg-secondary">
              {fmtPct(game.live.win_prob_away, 1)}
            </span>
            <span
              className={cn(
                'w-9 text-right tabular-mono text-[18px] font-semibold',
                awayScore >= homeScore ? 'text-fg' : 'text-fg-secondary',
              )}
            >
              {game.state === 'pre' ? '—' : awayScore}
            </span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <TeamDot color={homeColor} size="sm" />
            <span className="truncate text-[14px] font-medium text-fg">{homeName}</span>
            {typeof game.home.record === 'string' && (
              <span className="font-mono text-[11px] text-fg-muted">{game.home.record}</span>
            )}
          </div>
          <div className="flex items-center gap-3">
            <span className="tabular-mono text-[12px] font-medium text-accent">
              {fmtPct(game.live.win_prob_home, 1)}
            </span>
            <span
              className={cn(
                'w-9 text-right tabular-mono text-[18px] font-semibold',
                homeScore >= awayScore ? 'text-fg' : 'text-fg-secondary',
              )}
            >
              {game.state === 'pre' ? '—' : homeScore}
            </span>
          </div>
        </div>

        {/* Pre-game vs Live Win-Prob Bar + Trajectory Sparkline */}
        <div className="pt-2">
          <ProbSplitBar
            leftProb={game.live.win_prob_away}
            leftColor="var(--border-strong)"
            rightColor="var(--accent-blue)"
            markerProb={1 - game.pregame_prob_home}
            height="md"
          />
          <div className="mt-1 flex items-center justify-between font-mono text-[10px] tabular-nums text-fg-muted">
            <span>{awayAbbr}</span>
            <span>
              Pre {homeAbbr} {fmtPct(game.pregame_prob_home, 0)} → Live {fmtPct(game.live.win_prob_home, 1)}
            </span>
            <span>{homeAbbr}</span>
          </div>

          <WinProbSparkline
            samples={trajectory}
            pregameProbHome={game.pregame_prob_home}
            currentProbHome={game.live.win_prob_home}
            homeAbbr={homeAbbr}
            awayAbbr={awayAbbr}
            pretipLocked={game.pretip_locked}
            state={game.state}
          />
        </div>
      </div>

      {/* Halftime 2H Projection Strip (when game.second_half is present) */}
      <LiveCardSecondHalfStrip
        secondHalf={game.second_half}
        homeAbbr={homeAbbr}
        awayAbbr={awayAbbr}
      />

      {/* Inline 3PT Regression / Foul Trouble / Repeatable Edge Strip */}
      <div className="grid grid-cols-3 divide-x divide-hairline border-t border-hairline bg-elevated/30 font-mono text-[11px] tabular-nums">
        <div className="px-3 py-2">
          <div className="text-[9px] uppercase tracking-wider text-fg-muted">3PT Regress</div>
          <div
            className={cn(
              'mt-0.5 font-medium',
              game.live.shooting_regression_pts > 0.2
                ? 'text-emerald-600 dark:text-emerald-400'
                : game.live.shooting_regression_pts < -0.2
                  ? 'text-rose-600 dark:text-rose-400'
                  : 'text-fg-secondary',
            )}
          >
            {fmtSigned(game.live.shooting_regression_pts, 1, ' pts')}
          </div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[9px] uppercase tracking-wider text-fg-muted">Foul Trouble</div>
          <div
            className={cn(
              'mt-0.5 font-medium',
              Math.abs(game.live.foul_trouble_pts) >= 0.4
                ? 'text-amber-700 dark:text-amber-400'
                : 'text-fg-secondary',
            )}
          >
            {fmtSigned(game.live.foul_trouble_pts, 1, ' pts')}
          </div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[9px] uppercase tracking-wider text-fg-muted">Repeat Edge</div>
          <div
            className={cn(
              'mt-0.5 font-medium',
              game.live.repeatable_edge_pts > 0.2
                ? 'text-emerald-600 dark:text-emerald-400'
                : game.live.repeatable_edge_pts < -0.2
                  ? 'text-rose-600 dark:text-rose-400'
                  : 'text-fg-secondary',
            )}
          >
            {fmtSigned(game.live.repeatable_edge_pts, 1, ' pts')}
          </div>
        </div>
      </div>

      {/* Expandable Box Score Drawer Trigger */}
      <div className="flex items-center justify-between border-t border-hairline px-3.5 py-1.5 text-[11px]">
        <button
          type="button"
          onClick={onToggleExpand}
          className="inline-flex items-center gap-1 font-mono text-fg-secondary transition-colors duration-150 hover:text-fg"
        >
          {expanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
          <span>Box Score &amp; Model State</span>
        </button>

        <button
          type="button"
          onClick={onLoadCalc}
          className="font-mono text-accent transition-opacity duration-150 hover:opacity-80"
        >
          Load in Calculator →
        </button>
      </div>

      {expanded && (
        <div className="space-y-3 border-t border-hairline bg-elevated/40 px-3.5 py-3 text-[12px]">
          {detailQuery.isLoading ? (
            <div className="font-mono text-[11px] text-fg-muted">Loading live box score...</div>
          ) : awayBox.length > 0 || homeBox.length > 0 ? (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <MiniPlayerBox title={awayAbbr} rows={awayBox} />
              <MiniPlayerBox title={homeAbbr} rows={homeBox} />
            </div>
          ) : (
            <div className="font-mono text-[11px] text-fg-muted">
              Player box score populates once tip-off stats arrive.
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-2 font-mono text-[10px] tabular-nums text-fg-muted">
            <span>Brownian: {fmtPct(game.live.brownian_win_prob, 1)}</span>
            <span>Exp Final: {fmtSigned(game.live.expected_final_margin, 1)}</span>
            <span>σ_rem: {game.live.sigma_remaining.toFixed(1)}</span>
            <span>τ: {(game.live.tau * 100).toFixed(0)}%</span>
          </div>
        </div>
      )}
    </article>
  )
}

function MiniPlayerBox({
  title,
  rows,
}: {
  title: string
  rows: Array<Record<string, unknown>>
}) {
  return (
    <div>
      <div className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-fg-muted">
        {title} Box
      </div>
      <table className="w-full border-collapse font-mono text-[10px] tabular-nums">
        <thead>
          <tr className="border-b border-hairline text-fg-muted">
            <th className="py-1 text-left font-medium">Player</th>
            <th className="py-1 text-right font-medium">PTS</th>
            <th className="py-1 text-right font-medium">3PT</th>
            <th className="py-1 text-right font-medium">PF</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-hairline text-fg-secondary">
          {rows.slice(0, 6).map((r, i) => {
            const foulTrouble = Boolean(r.foul_trouble)
            return (
              <tr key={`${String(r.name ?? i)}-${i}`}>
                <td className="max-w-[110px] truncate py-1 font-sans text-[11px] text-fg">
                  {String(r.name ?? '—')}
                </td>
                <td className="py-1 text-right text-fg">{String(r.pts ?? '0')}</td>
                <td className="py-1 text-right">{String(r.fg3 ?? '0-0')}</td>
                <td
                  className={cn(
                    'py-1 text-right',
                    foulTrouble && 'font-semibold text-amber-700 dark:text-amber-400',
                  )}
                >
                  {String(r.pf ?? '0')}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
