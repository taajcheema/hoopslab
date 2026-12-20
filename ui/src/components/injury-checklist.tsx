import { useMemo } from 'react'
import type { PlayerImpactRow } from '@/lib/types'
import { cn, fmtSigned } from '@/lib/utils'
import { TeamDot } from '@/components/ui'
import {
  DarkoTeamReplacementRow,
  type DarkoTeamInfo,
} from '@/components/predict-v7-panels'

export function InjuryChecklistPanel({
  title,
  color,
  players,
  overrides,
  onToggle,
  isLoading,
  darkoInfo,
}: {
  title: string
  color?: string
  players: PlayerImpactRow[]
  overrides: Record<string, boolean>
  onToggle: (player: PlayerImpactRow) => void
  isLoading: boolean
  darkoInfo?: DarkoTeamInfo | null
}) {
  const sorted = useMemo(() => {
    return [...players].sort((a, b) => {
      const aInj = a.injury_status !== 'Active' ? 1 : 0
      const bInj = b.injury_status !== 'Active' ? 1 : 0
      if (aInj !== bInj) return bInj - aInj
      return b.par_pts - a.par_pts
    })
  }, [players])

  const outParSum = useMemo(() => {
    let sum = 0
    for (const p of sorted) {
      const defaultOut = p.injury_status === 'Out' || p.injury_status === 'Doubtful'
      const isOut = overrides[p.player_id] ?? defaultOut
      if (isOut) sum += Math.max(0, p.par_pts)
    }
    return sum
  }, [sorted, overrides])

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <TeamDot color={color} size="sm" />
          <h2 className="text-[13px] font-semibold text-fg">{title}</h2>
        </div>
        <span className="font-mono text-[11px] tabular-nums text-fg-muted">
          {outParSum > 0 ? `-${outParSum.toFixed(1)} PAR out` : 'Full strength'}
        </span>
      </div>

      <DarkoTeamReplacementRow info={darkoInfo} />

      {isLoading && sorted.length === 0 ? (
        <div className="space-y-2 p-3.5">
          {Array.from({ length: 6 }, (_, i) => (
            <div key={i} className="h-7 rounded-sm bg-elevated" />
          ))}
        </div>
      ) : sorted.length === 0 ? (
        <div className="px-3.5 py-6 text-center text-[12px] text-fg-muted">
          No roster impact records available yet for this team.
        </div>
      ) : (
        <div className="max-h-[340px] divide-y divide-hairline overflow-y-auto">
          {sorted.slice(0, 14).map((player) => {
            const defaultOut =
              player.injury_status === 'Out' || player.injury_status === 'Doubtful'
            const isOverridden = overrides[player.player_id] !== undefined
            const isOut = overrides[player.player_id] ?? defaultOut

            return (
              <button
                key={player.player_id}
                type="button"
                onClick={() => onToggle(player)}
                className={cn(
                  'flex w-full items-center justify-between gap-2 px-3.5 py-2 text-left transition-colors duration-150 hover:bg-hover',
                  isOut && 'bg-rose-500/[0.04]',
                )}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span
                      className={cn(
                        'truncate text-[13px] font-medium',
                        isOut ? 'text-fg-secondary line-through' : 'text-fg',
                      )}
                    >
                      {player.name}
                    </span>
                    {player.position && (
                      <span className="font-mono text-[10px] text-fg-muted">
                        {player.position}
                      </span>
                    )}
                    {isOverridden && (
                      <span className="font-mono text-[10px] text-accent">edited</span>
                    )}
                  </div>
                  {player.injury_note && (
                    <p className="truncate font-mono text-[10px] text-fg-muted">
                      {player.injury_status}: {player.injury_note}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 items-center gap-3 font-mono text-[11px] tabular-nums">
                  <span className="hidden text-fg-muted sm:inline">
                    {player.mpg.toFixed(1)}m
                  </span>
                  <span
                    className={cn(
                      'w-14 text-right font-medium',
                      player.par_pts >= 2 ? 'text-fg' : 'text-fg-secondary',
                    )}
                  >
                    {fmtSigned(player.par_pts, 1)} PAR
                  </span>
                  <span
                    className={cn(
                      'w-14 rounded-sm border px-1.5 py-0.5 text-center text-[10px] font-medium uppercase',
                      isOut
                        ? 'border-rose-500/30 bg-rose-500/12 text-rose-600 dark:text-rose-400'
                        : player.injury_status === 'Questionable'
                          ? 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400'
                          : 'border-hairline bg-elevated text-fg-secondary',
                    )}
                  >
                    {isOut ? 'OUT' : 'ACTIVE'}
                  </span>
                </div>
              </button>
            )
          })}
        </div>
      )}
    </section>
  )
}
