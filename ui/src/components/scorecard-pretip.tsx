import { useState } from 'react'
import { Lock } from 'lucide-react'
import type {
  LivePretipGradeRow,
  LivePretipSummary,
  LivePretipTierBucket,
} from '@/lib/types'
import { cn, fmtLogLoss, fmtSpread } from '@/lib/utils'
import { SegmentedControl } from '@/components/ui'
import { DecisionTierBadge } from '@/components/decision-tier-badge'

type PretipTierTrack = 'track_a' | 'track_b'

const MODEL_PRIORITY = [
  'v10',
  'v10_market',
  'v8',
  'v8_market',
  'v7',
  'v7_market',
  'v6',
  'v6_market',
  'draftkings_close',
  'kalshi_pretip',
]

const MODEL_META: Record<string, { label: string; isBench?: boolean; isPrimary?: boolean }> = {
  v10: { label: 'HoopsLab v10 Frontier (Zero Odds)', isPrimary: true },
  v10_market: { label: 'HoopsLab v10 Shock Market', isPrimary: true },
  v8: { label: 'HoopsLab v8 Frontier' },
  v8_market: { label: 'HoopsLab v8 Shock Market' },
  v7: { label: 'HoopsLab v7 Frontier' },
  v7_market: { label: 'HoopsLab v7 Market Hybrid' },
  v6: { label: 'HoopsLab v6 Frontier' },
  v6_market: { label: 'HoopsLab v6 Market Hybrid' },
  draftkings_close: { label: 'DraftKings Closing Line', isBench: true },
  kalshi_pretip: { label: 'Kalshi Pre-Tip Market', isBench: true },
}

const TIER_ROWS: Array<{ key: string; tierCode: string; label: string }> = [
  { key: 'ULTRA_90', tierCode: 'ULTRA_90', label: 'ULTRA 90%+' },
  { key: 'LOCK_85_plus', tierCode: 'LOCK_85', label: 'LOCK 85%+' },
  { key: 'LOCK_85', tierCode: 'LOCK_85', label: 'LOCK 85%+' },
  { key: 'TRUST_80_plus', tierCode: 'TRUST_80', label: 'TRUST 80%+' },
  { key: 'STRONG_74_plus', tierCode: 'STRONG_74', label: 'STRONG 74%+' },
  { key: 'LEAN_66_plus', tierCode: 'LEAN_66', label: 'LEAN 66%+' },
]

function fmtPctOpt(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${val.toFixed(1)}%`
}

export function ScorecardPretipSection({
  summary,
  recentGrades,
}: {
  summary?: LivePretipSummary | null
  recentGrades?: LivePretipGradeRow[] | null
}) {
  const [tierTrack, setTierTrack] = useState<PretipTierTrack>('track_a')

  if (!summary && (!recentGrades || recentGrades.length === 0)) return null

  const modelsMap = summary?.models ?? {}
  const modelKeys = [
    ...MODEL_PRIORITY.filter((k) => Boolean(modelsMap[k])),
    ...Object.keys(modelsMap).filter((k) => !MODEL_PRIORITY.includes(k)),
  ]

  const dates = summary?.dates_covered ?? []
  const dateRangeText =
    dates.length === 0
      ? 'Awaiting first final scores'
      : dates.length === 1
        ? dates[0]
        : `${dates[0]} → ${dates[dates.length - 1]}`

  const trackBlock = summary?.decision_tiers?.[tierTrack]
  const cumMap = trackBlock?.cumulative ?? trackBlock?.exclusive ?? {}
  const seenTierCodes = new Set<string>()
  const visibleTiers: Array<{ key: string; tierCode: string; label: string; bucket: LivePretipTierBucket }> = []
  for (const spec of TIER_ROWS) {
    if (seenTierCodes.has(spec.tierCode)) continue
    const b = cumMap[spec.key]
    if (b) {
      seenTierCodes.add(spec.tierCode)
      visibleTiers.push({ ...spec, bucket: b })
    }
  }

  return (
    <div className="space-y-5">
      {summary && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
            <div>
              <div className="flex items-center gap-2">
                <Lock className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                <h2 className="text-[13px] font-semibold text-fg">
                  Nightly Frozen Pre-Tip Ledger (Live 2026–27)
                </h2>
              </div>
              <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
                Immutable pre-tip snapshots locked before tipoff · Graded automatically against final scores &amp; DK close
              </p>
            </div>
            <span className="font-mono text-[11px] tabular-nums text-fg-secondary">
              {summary.n_games_graded.toLocaleString()} graded · {dateRangeText}
            </span>
          </div>

          {/* Model SU / ATS / LogLoss / MAE Table */}
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                  <th className="px-3.5 py-2 font-medium">Model</th>
                  <th className="px-2.5 py-2 text-right font-medium">Games</th>
                  <th className="px-2.5 py-2 text-right font-medium">SU (W-L, %)</th>
                  <th className="px-2.5 py-2 text-right font-medium">ATS vs DK</th>
                  <th className="px-2.5 py-2 text-right font-medium">Log Loss</th>
                  <th className="hidden px-2.5 py-2 text-right font-medium sm:table-cell">Brier</th>
                  <th className="px-3.5 py-2 text-right font-medium">Margin MAE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline text-[13px]">
                {modelKeys.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-3.5 py-5 text-center font-mono text-[12px] text-fg-muted"
                    >
                      Pre-tip ledger initialized — tonight&apos;s frozen slate grades after final whistles.
                    </td>
                  </tr>
                ) : (
                  modelKeys.map((mkey) => {
                    const row = modelsMap[mkey]
                    const meta = MODEL_META[mkey] ?? { label: mkey }
                    const hasAts =
                      (row.ats_wins ?? 0) + (row.ats_losses ?? 0) + (row.ats_pushes ?? 0) > 0
                    return (
                      <tr
                        key={mkey}
                        className={cn(
                          'transition-colors duration-150 hover:bg-hover',
                          meta.isPrimary && 'bg-accent-soft/20',
                        )}
                      >
                        <td className="px-3.5 py-2">
                          <div className="flex items-center gap-2">
                            <span
                              className={cn(
                                'font-medium',
                                meta.isBench ? 'text-fg-secondary' : 'text-fg',
                              )}
                            >
                              {meta.label}
                            </span>
                            <span className="font-mono text-[10px] uppercase text-fg-muted">
                              {meta.isBench ? 'bench' : 'frozen'}
                            </span>
                          </div>
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {row.n_games.toLocaleString()}
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                          {row.n_games > 0
                            ? `${row.su_wins}-${row.su_losses} (${fmtPctOpt(row.su_accuracy_pct)})`
                            : '—'}
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px]">
                          {hasAts ? (
                            <span
                              className={cn(
                                (row.ats_win_pct ?? 0) >= 52.4
                                  ? 'font-medium text-emerald-600 dark:text-emerald-400'
                                  : 'text-fg-secondary',
                              )}
                            >
                              {row.ats_wins ?? 0}-{row.ats_losses ?? 0}
                              {(row.ats_pushes ?? 0) > 0 ? `-${row.ats_pushes}` : ''} (
                              {fmtPctOpt(row.ats_win_pct)})
                            </span>
                          ) : (
                            <span className="text-fg-muted">—</span>
                          )}
                        </td>
                        <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                          {fmtLogLoss(row.log_loss)}
                        </td>
                        <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary sm:table-cell">
                          {row.brier !== null && row.brier !== undefined
                            ? row.brier.toFixed(4)
                            : '—'}
                        </td>
                        <td className="px-3.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                          {row.margin_mae !== null && row.margin_mae !== undefined
                            ? row.margin_mae.toFixed(2)
                            : '—'}
                        </td>
                      </tr>
                    )
                  })
                )}
              </tbody>
            </table>
          </div>

          {/* Decision-Tier Frozen Record Strip */}
          {visibleTiers.length > 0 && (
            <div className="border-t border-hairline bg-elevated/25">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2">
                <span className="font-mono text-[11px] font-medium text-fg-secondary">
                  Frozen Pre-Tip Decision-Tier Record (Cumulative)
                </span>
                <SegmentedControl<PretipTierTrack>
                  value={tierTrack}
                  onChange={setTierTrack}
                  size="xs"
                  options={[
                    { value: 'track_a', label: 'Track A Fundamental' },
                    { value: 'track_b', label: 'Track B Market-Aware' },
                  ]}
                />
              </div>

              <div className="grid grid-cols-2 divide-y divide-hairline sm:grid-cols-5 sm:divide-x sm:divide-y-0">
                {visibleTiers.map(({ tierCode, label, bucket }) => (
                  <div key={tierCode} className="px-3.5 py-2">
                    <DecisionTierBadge
                      decisionTier={{ tier: tierCode, label }}
                      variant="compact"
                    />
                    <div className="mt-1.5 flex items-baseline justify-between font-mono text-[12px] tabular-nums">
                      <span className="font-semibold text-fg">
                        {bucket.n_games > 0 ? fmtPctOpt(bucket.accuracy_pct) : '—'}
                      </span>
                      <span className="text-[11px] text-fg-muted">
                        {bucket.wins}-{bucket.losses} ({bucket.n_games}g)
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Recent Graded Pre-Tip Games */}
      {recentGrades && recentGrades.length > 0 && (
        <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
          <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
            <div>
              <h2 className="text-[13px] font-semibold text-fg">Recent Graded Pre-Tip Games</h2>
              <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
                Latest {recentGrades.length} immutable pre-tip predictions graded against final scores
              </p>
            </div>
            <span className="font-mono text-[11px] text-fg-muted">SU · ATS · Tier</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                  <th className="px-3 py-2 font-medium">Date</th>
                  <th className="px-3 py-2 font-medium">Matchup</th>
                  <th className="px-2.5 py-2 text-right font-medium">Final</th>
                  <th className="px-2.5 py-2 text-right font-medium">DK Close</th>
                  <th className="px-2.5 py-2 text-right font-medium">Model Fair</th>
                  <th className="px-2.5 py-2 text-right font-medium">SU</th>
                  <th className="px-2.5 py-2 text-right font-medium">ATS</th>
                  <th className="px-3 py-2 text-right font-medium">Tier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline text-[12px]">
                {recentGrades.slice(0, 20).map((g) => {
                  const awayAbbr = (g.away_abbr ?? g.away_team).toUpperCase()
                  const homeAbbr = (g.home_abbr ?? g.home_team).toUpperCase()
                  const m =
                    g.models?.v7 ??
                    g.models?.v7_market ??
                    g.models?.v6 ??
                    g.models?.v6_market
                  const tier = g.decision_tiers?.track_b ?? g.decision_tiers?.track_a
                  return (
                    <tr
                      key={`${g.event_id}-${g.game_date}`}
                      className="transition-colors duration-150 hover:bg-hover"
                    >
                      <td className="px-3 py-2 tabular-mono text-fg-muted">{g.game_date}</td>
                      <td className="px-3 py-2 font-medium text-fg">
                        {awayAbbr} @ {homeAbbr}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono text-fg">
                        {g.away_score}–{g.home_score}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono text-fg-secondary">
                        {fmtSpread(g.dk_close_spread, homeAbbr, awayAbbr)}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono text-fg-secondary">
                        {fmtSpread(m?.fair_spread_home, homeAbbr, awayAbbr)}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono font-medium">
                        {m?.su_correct === true ? (
                          <span className="text-emerald-600 dark:text-emerald-400">WIN</span>
                        ) : m?.su_correct === false ? (
                          <span className="text-rose-600 dark:text-rose-400">LOSS</span>
                        ) : (
                          <span className="text-fg-muted">—</span>
                        )}
                      </td>
                      <td className="px-2.5 py-2 text-right tabular-mono font-medium">
                        {m?.ats_result === 'win' ? (
                          <span className="text-emerald-600 dark:text-emerald-400">WIN</span>
                        ) : m?.ats_result === 'loss' ? (
                          <span className="text-rose-600 dark:text-rose-400">LOSS</span>
                        ) : m?.ats_result === 'push' ? (
                          <span className="text-fg-muted">PUSH</span>
                        ) : (
                          <span className="text-fg-muted">—</span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {tier?.tier ? (
                          <div className="inline-flex items-center gap-1.5">
                            <DecisionTierBadge
                              decisionTier={{ tier: tier.tier, label: '' }}
                              variant="compact"
                            />
                            {tier.correct !== null && tier.correct !== undefined && (
                              <span
                                className={cn(
                                  'font-mono text-[10px] font-medium',
                                  tier.correct
                                    ? 'text-emerald-600 dark:text-emerald-400'
                                    : 'text-rose-600 dark:text-rose-400',
                                )}
                              >
                                {tier.correct ? 'W' : 'L'}
                              </span>
                            )}
                          </div>
                        ) : (
                          <span className="font-mono text-fg-muted">—</span>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
