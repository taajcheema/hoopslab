import { useState } from 'react'
import { useNavigate } from 'react-router'
import { ArrowRight } from 'lucide-react'
import type {
  ArenaDecisionTierRow,
  ArenaDecisionTierSplit,
  ArenaEspnBpiRow,
} from '@/lib/types'
import { cn, fmtPct, fmtSigned } from '@/lib/utils'
import { SegmentedControl, SkeletonTableRows, TeamDot } from '@/components/ui'
import { DecisionTierBadge } from '@/components/decision-tier-badge'

export type TierTrackTab = 'fundamental_rs' | 'market_aware_rs' | 'playoff_series'

function fmtAccPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  const pct = val > 0 && val <= 1 ? val * 100 : val
  return `${pct.toFixed(digits)}%`
}

function fmtCovPct(val: number | null | undefined): string | null {
  if (val === null || val === undefined || Number.isNaN(val)) return null
  return `${val.toFixed(1)}%`
}

function numVal(v: unknown): number | null {
  return typeof v === 'number' && !Number.isNaN(v) ? v : null
}

function extractTierSplit(
  row: ArenaDecisionTierRow,
  flatPrefixes: string[],
  nestedKeys: string[],
): { acc: number | null; cov: number | null; n: number | null } {
  for (const nk of nestedKeys) {
    const obj = row[nk] as ArenaDecisionTierSplit | null | undefined
    if (obj && typeof obj === 'object') {
      const acc = numVal(obj.accuracy_pct ?? obj.acc_pct)
      const cov = numVal(obj.coverage_pct ?? obj.cov_pct)
      const n = numVal(obj.n ?? obj.n_games ?? obj.n_series)
      if (acc !== null || cov !== null || n !== null) {
        return { acc, cov, n }
      }
    }
  }
  for (const p of flatPrefixes) {
    const acc = numVal(row[`${p}_acc_pct`] ?? row[`${p}_accuracy_pct`] ?? row[`${p}_acc`])
    const cov = numVal(row[`${p}_cov_pct`] ?? row[`${p}_coverage_pct`] ?? row[`${p}_cov`])
    const n = numVal(row[`${p}_n`] ?? row[`${p}_n_games`] ?? row[`${p}_n_series`])
    if (acc !== null || cov !== null || n !== null) {
      return { acc, cov, n }
    }
  }
  return { acc: null, cov: null, n: null }
}

function accToneClass(acc: number): string {
  const pct = acc > 0 && acc <= 1 ? acc * 100 : acc
  if (pct >= 90) return 'text-teal-700 dark:text-teal-300'
  if (pct >= 85) return 'text-emerald-600 dark:text-emerald-400'
  if (pct >= 80) return 'text-accent'
  return 'text-fg'
}

export function DecisionTiersPanel({
  fundamental,
  marketAware,
  playoffSeries,
  isLoading,
}: {
  fundamental: ArenaDecisionTierRow[]
  marketAware: ArenaDecisionTierRow[]
  playoffSeries: ArenaDecisionTierRow[]
  isLoading: boolean
}) {
  const [track, setTrack] = useState<TierTrackTab>('fundamental_rs')

  const activeRows =
    track === 'fundamental_rs'
      ? fundamental
      : track === 'market_aware_rs'
        ? marketAware
        : playoffSeries

  const trackMeta: Record<TierTrackTab, string> = {
    fundamental_rs:
      'Track A · Zero Odds · RegSeason v10 (40f qSQ + Circadian) + Heteroscedastic σ_i + DARKO/Four-Factors guards',
    market_aware_rs:
      'Track B · RegSeason v10 Shock Market + σ_i · Shock/April/PAR-gated ULTRA 90%+ / LOCK 85%+ bands',
    playoff_series:
      'Playoffs v5 · Exact 2-2-1-1-1 DP (0.5255 Bo7, -470 bps vs Vegas G1) · elite_lock_90 88.1% (59/67)',
  }

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            Decision-Tree v2 Conviction Engine (ULTRA 90%+ · LOCK 85%+ · TRUST 80%+)
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">{trackMeta[track]}</p>
        </div>

        <SegmentedControl<TierTrackTab>
          value={track}
          onChange={setTrack}
          size="xs"
          options={[
            { value: 'fundamental_rs', label: 'Pure Fundamental' },
            { value: 'market_aware_rs', label: 'Market-Aware' },
            { value: 'playoff_series', label: 'Playoff Series' },
          ]}
        />
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Tier</th>
              <th className="px-3 py-2 text-right font-medium">OOT CV Acc (Cov)</th>
              <th className="px-3 py-2 text-right font-medium">2026 Holdout Acc (Cov)</th>
              <th className="px-3 py-2 text-right font-medium">2027 Unseen OOS Acc (Cov)</th>
              <th className="px-3.5 py-2 text-right font-medium">Pooled Acc (n)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {isLoading ? (
              <SkeletonTableRows rows={4} cols={5} />
            ) : activeRows.length === 0 ? (
              <tr>
                <td
                  colSpan={5}
                  className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted"
                >
                  Decision-tier OOT split telemetry not yet loaded.
                </td>
              </tr>
            ) : (
              activeRows.map((row) => {
                const cv = extractTierSplit(
                  row,
                  ['cv', 'oot_cv', 'oot'],
                  ['cv', 'oot_cv', 'oot_2019_2025'],
                )
                const ho26 = extractTierSplit(row, ['ho26', 'holdout_2026'], ['ho26', 'holdout_2026'])
                const oos27 = extractTierSplit(row, ['oos27', 'oos_2027'], ['oos27', 'oos_2027'])
                const pooled = extractTierSplit(
                  row,
                  ['pooled'],
                  ['pooled', 'pooled_2019_2026', 'pooled_2021_2027'],
                )
                const tierLabel = row.label || row.tier
                const ruleText = row.description || row.rule

                return (
                  <tr
                    key={row.tier}
                    className="transition-colors duration-150 hover:bg-hover"
                  >
                    <td className="px-3.5 py-2.5">
                      <div className="flex flex-col gap-0.5">
                        <div className="flex items-center gap-2">
                          <DecisionTierBadge
                            decisionTier={{ tier: row.tier, label: tierLabel }}
                            variant="compact"
                          />
                          {tierLabel && tierLabel.toLowerCase() !== row.tier.toLowerCase() && (
                            <span className="text-[12px] font-medium text-fg">{tierLabel}</span>
                          )}
                        </div>
                        {ruleText && (
                          <span className="font-mono text-[10px] text-fg-muted">{ruleText}</span>
                        )}
                      </div>
                    </td>
                    <TierSplitCell split={cv} />
                    <TierSplitCell split={ho26} />
                    <TierSplitCell split={oos27} />
                    <td className="px-3.5 py-2.5 text-right tabular-mono text-[12px]">
                      {pooled.acc !== null ? (
                        <div className="inline-flex items-baseline gap-1.5">
                          <span className={cn('font-semibold', accToneClass(pooled.acc))}>
                            {fmtAccPct(pooled.acc, 1)}
                          </span>
                          {pooled.n !== null && (
                            <span className="text-[11px] text-fg-muted">
                              (n={Math.round(pooled.n).toLocaleString()})
                            </span>
                          )}
                        </div>
                      ) : (
                        <span className="text-fg-muted">—</span>
                      )}
                    </td>
                  </tr>
                )
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function TierSplitCell({
  split,
}: {
  split: { acc: number | null; cov: number | null; n: number | null }
}) {
  if (split.acc === null) {
    return <td className="px-3 py-2.5 text-right tabular-mono text-[12px] text-fg-muted">—</td>
  }
  const covStr = fmtCovPct(split.cov)
  return (
    <td className="px-3 py-2.5 text-right tabular-mono text-[12px]">
      <span className={cn('font-medium', accToneClass(split.acc))}>
        {fmtAccPct(split.acc, 1)}
      </span>
      {covStr && <span className="ml-1.5 text-[11px] text-fg-muted">({covStr})</span>}
    </td>
  )
}

export function EspnBpiCheckTable({
  rows,
  isLoading,
}: {
  rows: ArenaEspnBpiRow[]
  isLoading: boolean
}) {
  const navigate = useNavigate()

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            Live 2027 External Consensus Check
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            ESPN BPI Top-10 vs HoopsLab Adjusted Net vs Kalshi KXNBA Championship Implied Odds
          </p>
        </div>
        <span className="font-mono text-[11px] text-fg-muted">
          Sanity cross-check · Zero model leakage
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="w-11 px-3 py-2 text-right font-medium">Rk</th>
              <th className="px-3 py-2 font-medium">Team</th>
              <th className="px-3 py-2 text-right font-medium">ESPN BPI</th>
              <th className="px-3 py-2 text-right font-medium">HoopsLab Net</th>
              <th className="px-3 py-2 text-right font-medium">BPI Champ%</th>
              <th className="px-3 py-2 text-right font-medium">Kalshi KXNBA</th>
              <th className="px-3 py-2 text-right font-medium">BPI − Kalshi</th>
              <th className="w-7 px-2 py-2" aria-hidden="true" />
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {isLoading ? (
              <SkeletonTableRows rows={6} cols={8} />
            ) : rows.length === 0 ? (
              <tr>
                <td
                  colSpan={8}
                  className="px-3.5 py-6 text-center font-mono text-[12px] text-fg-muted"
                >
                  ESPN BPI consensus snapshot not available.
                </td>
              </tr>
            ) : (
              rows.map((row, idx) => {
                const rank = row.rank ?? row.bpi_rank ?? idx + 1
                const kalshi = row.kalshi_champ_pct
                const delta =
                  kalshi !== null && kalshi !== undefined ? row.bpi_champ_pct - kalshi : null

                return (
                  <tr
                    key={row.team_id}
                    onClick={() => navigate(`/teams/${row.team_id}`)}
                    className="group cursor-pointer transition-colors duration-150 hover:bg-hover"
                  >
                    <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg-muted">
                      {rank}
                    </td>
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-2">
                        {row.color && <TeamDot color={row.color} size="xs" />}
                        <span className="font-medium text-fg">{row.abbr}</span>
                        {row.name && (
                          <span className="hidden text-[12px] text-fg-secondary sm:inline">
                            {row.name}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2 text-right tabular-mono text-[12px] font-medium text-fg">
                      {fmtSigned(row.bpi, 1)}
                    </td>
                    <td
                      className={cn(
                        'px-3 py-2 text-right tabular-mono text-[12px] font-medium',
                        row.hoopslab_net !== null && row.hoopslab_net !== undefined
                          ? row.hoopslab_net >= 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : 'text-rose-600 dark:text-rose-400'
                          : 'text-fg-muted',
                      )}
                    >
                      {row.hoopslab_net !== null && row.hoopslab_net !== undefined
                        ? fmtSigned(row.hoopslab_net, 1)
                        : '—'}
                    </td>
                    <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg">
                      {fmtPct(row.bpi_champ_pct, 1, true)}
                    </td>
                    <td className="px-3 py-2 text-right tabular-mono text-[12px] text-fg-secondary">
                      {kalshi !== null && kalshi !== undefined ? fmtPct(kalshi, 1, true) : '—'}
                    </td>
                    <td
                      className={cn(
                        'px-3 py-2 text-right tabular-mono text-[12px]',
                        delta === null
                          ? 'text-fg-muted'
                          : delta >= 3
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : delta <= -3
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-fg-secondary',
                      )}
                    >
                      {delta !== null ? fmtSigned(delta, 1, 'pp') : '—'}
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
  )
}

export function fmtArenaChampionShort(raw: string | undefined, fallback: string): string {
  if (!raw) return fallback
  const cleaned = raw.replace(/^nba_/, '').replace(/_/g, ' ')
  return cleaned
    .split(' ')
    .map((part) =>
      part.startsWith('v') && /^v\d/.test(part)
        ? part
        : part.charAt(0).toUpperCase() + part.slice(1),
    )
    .join(' ')
}
