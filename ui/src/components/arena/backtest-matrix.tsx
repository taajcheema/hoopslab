import { useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import type {
  ArenaBacktest20252027,
  ArenaBacktestLeafRow,
  ArenaBacktestLeafSplit,
  ArenaBacktestModelSplit,
} from '@/lib/types'
import { cn, fmtLogLoss, fmtSigned } from '@/lib/utils'
import { SegmentedControl } from '@/components/ui'
import { DecisionTierBadge } from '@/components/decision-tier-badge'

type BacktestSplitKey =
  | 'combined_2025_2027'
  | 'season_2025'
  | 'season_2026'
  | 'season_2027'
  | 'pooled_2021_2027'

type LeafTrackKey = 'pure_fundamental' | 'market_aware'

const MODEL_ORDER = [
  'v10_market',
  'v10',
  'v8_market',
  'v8',
  'v7_market',
  'v7',
  'v6_market',
  'v6',
  'v5',
  'v4',
  'v3',
  'v2',
  'v1',
  'vegas_closing',
]

const MODEL_LABELS: Record<
  string,
  { label: string; isBench?: boolean; isChampion?: boolean; tag?: string }
> = {
  v10_market: { label: 'HoopsLab v10 Shock Market', isChampion: true, tag: 'v10 mkt' },
  v10: { label: 'HoopsLab v10 Frontier (40f, Zero Odds)', isChampion: true, tag: 'v10' },
  v8_market: { label: 'HoopsLab v8 Shock Market' },
  v8: { label: 'HoopsLab v8 Frontier (39f, Zero Odds)' },
  v7_market: { label: 'HoopsLab v7 Market Hybrid' },
  v7: { label: 'HoopsLab v7 Frontier (Zero Odds)' },
  v6_market: { label: 'HoopsLab v6 Market Hybrid' },
  v6: { label: 'HoopsLab v6 Frontier' },
  v5: { label: 'HoopsLab v5 Role Inj' },
  v4: { label: 'HoopsLab v4 Stint-RAPM' },
  v3: { label: 'HoopsLab v3 Spatial xEFG' },
  v2: { label: 'HoopsLab v2 PIT Base' },
  v1: { label: 'HoopsLab v1 Legacy' },
  vegas_closing: { label: 'Vegas Closing Line', isBench: true },
}

function accTone(pct: number): string {
  if (pct >= 90) return 'text-teal-700 dark:text-teal-300'
  if (pct >= 85) return 'text-emerald-600 dark:text-emerald-400'
  if (pct >= 80) return 'text-accent'
  return 'text-fg'
}

function minVal(nums: Array<number | null | undefined>): number | null {
  const valid = nums.filter((v): v is number => typeof v === 'number' && !Number.isNaN(v))
  return valid.length > 0 ? Math.min(...valid) : null
}

function formatRulePath(raw: string): string {
  return raw
    .replace(/conf_sigma/g, 'conf(σ_i)')
    .replace(/conf_main/g, 'conf')
    .replace(/opp_repl_savings/g, 'opp_DARKO_repl')
    .replace(/ AND /g, ' ∧ ')
}

function leafTierTag(leaf: ArenaBacktestLeafRow): string | null {
  const cvAcc = leaf.cv_2021_2025?.accuracy_pct ?? 0
  if (cvAcc >= 90) return 'ULTRA_90'
  if (cvAcc >= 85) return 'LOCK_85'
  if (cvAcc >= 80) return 'TRUST_80'
  return null
}

function poolLeafSplits(leaf: ArenaBacktestLeafRow): ArenaBacktestLeafSplit | null {
  if (leaf.pooled_2021_2027) return leaf.pooled_2021_2027
  const parts = [leaf.cv_2021_2025, leaf.holdout_2026, leaf.forward_2027].filter(
    (p): p is ArenaBacktestLeafSplit => Boolean(p && typeof p.n_games === 'number'),
  )
  if (parts.length === 0) return null
  const correct = parts.reduce((acc, p) => acc + p.correct, 0)
  const nGames = parts.reduce((acc, p) => acc + p.n_games, 0)
  if (nGames <= 0) return null
  return { correct, n_games: nGames, accuracy_pct: (correct / nGames) * 100 }
}

export function BacktestMatrixSection({ backtest }: { backtest: ArenaBacktest20252027 }) {
  const splitsMap = backtest.splits ?? {}
  const availableSplits: Array<{ value: BacktestSplitKey; label: string }> = [
    { value: 'combined_2025_2027', label: '2025–2027' },
    { value: 'season_2025', label: '2025' },
    { value: 'season_2026', label: '2026 HO' },
    { value: 'season_2027', label: '2027 OOS' },
    { value: 'pooled_2021_2027', label: '2021–27' },
  ].filter((opt) => Boolean(splitsMap[opt.value])) as Array<{
    value: BacktestSplitKey
    label: string
  }>

  const [splitKey, setSplitKey] = useState<BacktestSplitKey>(
    availableSplits[0]?.value ?? 'combined_2025_2027',
  )
  const [showAudit, setShowAudit] = useState(false)

  const currentSplit = splitsMap[splitKey] ?? {}
  const orderedKeys = [
    ...MODEL_ORDER.filter((k) => Boolean(currentSplit[k])),
    ...Object.keys(currentSplit).filter((k) => !MODEL_ORDER.includes(k)),
  ]
  const rows: Array<{ key: string; stats: ArenaBacktestModelSplit }> = orderedKeys.map((k) => ({
    key: k,
    stats: currentSplit[k],
  }))

  const bestLL = minVal(rows.map((r) => r.stats.log_loss))
  const bestMae = minVal(rows.map((r) => r.stats.margin_mae))
  const flipInfo = backtest.flip_and_consensus_analysis?.[splitKey]
  const audit = backtest.lal_den_dec19_audit

  if (rows.length === 0) return null

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            2025–2027 Every-Game Walk-Forward Backtest Matrix
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            {backtest.protocol ??
              'Strictly walk-forward OOT (train <= season - 1) · SU W/N, LogLoss, Margin MAE & ATS >=2pt'}
          </p>
        </div>

        {availableSplits.length > 1 && (
          <SegmentedControl<BacktestSplitKey>
            value={splitKey}
            onChange={setSplitKey}
            size="xs"
            options={availableSplits}
          />
        )}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">W / N (Acc%)</th>
              <th className="px-2.5 py-2 text-right font-medium">Log Loss</th>
              <th className="hidden px-2.5 py-2 text-right font-medium lg:table-cell">Brier</th>
              <th className="px-2.5 py-2 text-right font-medium">Margin MAE</th>
              <th className="hidden px-2.5 py-2 text-right font-medium md:table-cell">RMSE</th>
              <th className="px-3.5 py-2 text-right font-medium">ATS ≥2pt</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {rows.map(({ key, stats }) => {
              const meta = MODEL_LABELS[key] ?? { label: key }
              const isBestLL = bestLL !== null && Math.abs(stats.log_loss - bestLL) < 1e-6
              const isBestMae =
                bestMae !== null &&
                stats.margin_mae !== null &&
                stats.margin_mae !== undefined &&
                Math.abs(stats.margin_mae - bestMae) < 1e-4
              const ats2 = stats.ats_vs_vegas?.edge_ge_2pt

              return (
                <tr
                  key={key}
                  className={cn(
                    'transition-colors duration-150 hover:bg-hover',
                    meta.isChampion && 'bg-accent-soft/25',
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
                      {meta.isChampion && (
                        <span className="font-mono text-[10px] font-medium uppercase text-accent">
                          {meta.tag ?? 'v8'}
                        </span>
                      )}
                      {meta.isBench && (
                        <span className="font-mono text-[10px] uppercase text-fg-muted">bench</span>
                      )}
                    </div>
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                    <span>{stats.record ?? `${stats.correct}/${stats.total}`}</span>
                    <span className="ml-1.5 text-[11px] text-fg-secondary">
                      ({stats.accuracy_pct.toFixed(1)}%)
                    </span>
                  </td>
                  <td
                    className={cn(
                      'px-2.5 py-2 text-right tabular-mono text-[12px]',
                      isBestLL ? 'font-semibold text-accent' : 'text-fg',
                    )}
                  >
                    {fmtLogLoss(stats.log_loss)}
                  </td>
                  <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary lg:table-cell">
                    {stats.brier !== null && stats.brier !== undefined
                      ? stats.brier.toFixed(4)
                      : '—'}
                  </td>
                  <td
                    className={cn(
                      'px-2.5 py-2 text-right tabular-mono text-[12px]',
                      isBestMae ? 'font-semibold text-accent' : 'text-fg',
                    )}
                  >
                    {stats.margin_mae !== null && stats.margin_mae !== undefined
                      ? stats.margin_mae.toFixed(2)
                      : '—'}
                  </td>
                  <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary md:table-cell">
                    {stats.margin_rmse !== null && stats.margin_rmse !== undefined
                      ? stats.margin_rmse.toFixed(2)
                      : '—'}
                  </td>
                  <td className="px-3.5 py-2 text-right tabular-mono text-[12px]">
                    {ats2 && ats2.n_bets > 0 ? (
                      <span
                        className={cn(
                          ats2.win_pct >= 52.4
                            ? 'font-medium text-emerald-600 dark:text-emerald-400'
                            : 'text-fg-secondary',
                        )}
                      >
                        {ats2.wins}-{ats2.losses} ({ats2.win_pct.toFixed(1)}%)
                      </span>
                    ) : (
                      <span className="text-fg-muted">—</span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Flat Hairline-Divided Flips & Panel Consensus Strip */}
      {flipInfo && (() => {
        const mktVsVegas = flipInfo.v10_market_vs_vegas_flips ?? flipInfo.v8_market_vs_vegas_flips
        const mktVsVegasLabel = flipInfo.v10_market_vs_vegas_flips
          ? 'v10 Shock Mkt vs Vegas'
          : 'v8 Shock Mkt vs Vegas'
        const mktVsPrev =
          flipInfo.v10_market_vs_v8_market_flips ?? flipInfo.v8_market_vs_v7_market_flips
        const mktVsPrevLabel = flipInfo.v10_market_vs_v8_market_flips
          ? 'v10 Mkt vs v8 Mkt Flips'
          : 'v8 Mkt vs v7 Mkt Flips'
        const pureVsPrev = flipInfo.v10_vs_v8_flips ?? flipInfo.v8_vs_v7_flips
        const pureLabels = flipInfo.v10_vs_v8_flips
          ? { title: 'v10 Frontier vs v8 Flips', cand: 'v10', ref: 'v8' }
          : { title: 'v8 Frontier vs v7 Flips', cand: 'v8', ref: 'v7' }
        return (
        <div
          className={cn(
            'grid grid-cols-1 divide-y divide-hairline border-t border-hairline bg-elevated/30 sm:grid-cols-2 sm:divide-x sm:divide-y-0',
            mktVsVegas ? 'lg:grid-cols-4' : 'sm:grid-cols-3',
          )}
        >
          {mktVsVegas && (
            <div className="px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                {mktVsVegasLabel}
              </div>
              <div className="mt-0.5 tabular-mono text-[14px] font-semibold text-emerald-600 dark:text-emerald-400">
                {mktVsVegas.cand_win_pct.toFixed(1)}%
                <span className="ml-1.5 text-[11px] font-normal text-fg-secondary">
                  ({mktVsVegas.cand_wins}–{mktVsVegas.ref_wins})
                </span>
              </div>
              <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
                {mktVsVegas.n_flips} flips · Net{' '}
                {fmtSigned(mktVsVegas.net_games, 0)}g vs Vegas
              </div>
            </div>
          )}

          {mktVsPrev && (
            <div className="px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                {mktVsPrevLabel}
              </div>
              <div className="mt-0.5 tabular-mono text-[14px] font-semibold text-fg">
                {mktVsPrev.cand_win_pct.toFixed(1)}%
                <span className="ml-1.5 text-[11px] font-normal text-fg-secondary">
                  ({mktVsPrev.cand_wins}–{mktVsPrev.ref_wins})
                </span>
              </div>
              <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
                {mktVsPrev.n_flips} flips · Net{' '}
                {fmtSigned(mktVsPrev.net_games, 0)}g
              </div>
            </div>
          )}

          {pureVsPrev ? (
            <div className="px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                {pureLabels.title}
              </div>
              <div className="mt-0.5 tabular-mono text-[14px] font-semibold text-fg">
                {pureVsPrev.n_flips} flips
                <span className="ml-1.5 text-[11px] font-normal text-fg-secondary">
                  ({pureLabels.cand} {pureVsPrev.cand_wins}–{pureVsPrev.ref_wins} {pureLabels.ref})
                </span>
              </div>
              <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
                {pureLabels.cand} flip win {pureVsPrev.cand_win_pct.toFixed(1)}% · Net{' '}
                {fmtSigned(pureVsPrev.net_games, 0)}g
              </div>
            </div>
          ) : (
            <div className="px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                v7 vs v6 Head-to-Head Flips
              </div>
              {flipInfo.v7_vs_v6_flips ? (
                <>
                  <div className="mt-0.5 tabular-mono text-[14px] font-semibold text-fg">
                    {flipInfo.v7_vs_v6_flips.n_flips} flips
                    <span className="ml-1.5 text-[11px] font-normal text-fg-secondary">
                      (v7 {flipInfo.v7_vs_v6_flips.v7_wins}–{flipInfo.v7_vs_v6_flips.v6_wins} v6)
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
                    v7 flip win {flipInfo.v7_vs_v6_flips.v7_flip_win_pct.toFixed(1)}% · Net{' '}
                    {fmtSigned(flipInfo.v7_vs_v6_flips.net_games_gained, 0)}g
                  </div>
                </>
              ) : (
                <div className="mt-0.5 font-mono text-[12px] text-fg-muted">—</div>
              )}
            </div>
          )}

          <div className="px-3.5 py-2.5">
            <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              Unanimous Consensus
            </div>
            {flipInfo.panel_v2_to_v7_consensus ? (
              <>
                <div className="mt-0.5 tabular-mono text-[14px] font-semibold text-emerald-600 dark:text-emerald-400">
                  {flipInfo.panel_v2_to_v7_consensus.unanimous_accuracy_pct.toFixed(1)}%
                  <span className="ml-1.5 text-[11px] font-normal text-fg-secondary">
                    ({flipInfo.panel_v2_to_v7_consensus.unanimous_correct.toLocaleString()}/
                    {flipInfo.panel_v2_to_v7_consensus.unanimous_n.toLocaleString()})
                  </span>
                </div>
                <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
                  {flipInfo.panel_v2_to_v7_consensus.unanimous_coverage_pct.toFixed(1)}% cov · Split
                  games {flipInfo.panel_v2_to_v7_consensus.split_v7_accuracy_pct.toFixed(1)}% (n=
                  {flipInfo.panel_v2_to_v7_consensus.split_n})
                </div>
              </>
            ) : (
              <div className="mt-0.5 font-mono text-[12px] text-fg-muted">—</div>
            )}
          </div>
        </div>
        )
      })()}

      {/* Optional Dec 19 LAL @ DEN Guard Case Study Drawer */}
      {audit && (
        <div className="border-t border-hairline">
          <button
            type="button"
            onClick={() => setShowAudit((v) => !v)}
            className="flex w-full items-center justify-between bg-elevated/25 px-3.5 py-2 text-left transition-colors duration-150 hover:bg-hover"
          >
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              {showAudit ? (
                <ChevronUp className="h-3.5 w-3.5 text-fg-muted" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-fg-muted" />
              )}
              <span className="font-medium text-fg">Guard Verification Case Study</span>
              <span className="text-fg-muted">
                Dec 19 LAL @ DEN · Downgraded out of TRUST 80%+ →{' '}
                {audit.dt_v2_pure_fundamental?.tier ?? 'STRONG_74'}
              </span>
            </div>
            <span className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
              {showAudit ? 'Hide' : 'Inspect'}
            </span>
          </button>

          {showAudit && (
            <div className="grid grid-cols-2 gap-3 border-t border-hairline bg-surface px-3.5 py-3 font-mono text-[11px] tabular-nums sm:grid-cols-4">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">
                  LAL DARKO Repl
                </div>
                <div className="mt-0.5 text-fg">
                  {audit.lal_team_repl_bpm !== undefined
                    ? `${fmtSigned(audit.lal_team_repl_bpm, 2)} BPM`
                    : '—'}
                </div>
                <div className="text-[10px] text-emerald-600 dark:text-emerald-400">
                  Savings {fmtSigned(audit.lal_repl_savings_shrunk_damped, 2, ' pts')}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">
                  FF Skill-MOV (DEN−LAL)
                </div>
                <div className="mt-0.5 text-rose-600 dark:text-rose-400">
                  {fmtSigned(audit.ff_asym_skill_mov_diff_den_minus_lal, 2, ' pts')}
                </div>
                <div className="text-[10px] text-fg-muted">Disagrees w/ DEN pick</div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">
                  Star-Out B2B Stack
                </div>
                <div className="mt-0.5 text-amber-700 dark:text-amber-400">
                  {audit.star_out_b2b_stack !== undefined
                    ? `${audit.star_out_b2b_stack.toFixed(2)} pts`
                    : '—'}
                </div>
                <div className="text-[10px] text-fg-muted">
                  σ_i ±{audit.sigma_i?.toFixed(1) ?? '13.9'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-fg-muted">
                  DT v2 Guards Fired
                </div>
                <div className="mt-0.5 text-amber-700 dark:text-amber-400">
                  {(audit.dt_v2_pure_fundamental?.downgrade_reasons ?? []).length > 0
                    ? audit.dt_v2_pure_fundamental!.downgrade_reasons!.join(', ')
                    : 'Downgraded to STRONG_74'}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}

export function DecisionTreeLeafAuditTable({ backtest }: { backtest: ArenaBacktest20252027 }) {
  const [track, setTrack] = useState<LeafTrackKey>('pure_fundamental')
  const leaves = backtest.decision_tree_v2_leaf_oot_table?.[track] ?? []
  const metrics = backtest.decision_tree_v2_metrics

  if (leaves.length === 0) return null

  const tierStripSpecs = [
    { key: 'ULTRA_90', label: 'ULTRA 90%+' },
    { key: 'LOCK_85_plus', fallbackKey: 'LOCK_85', label: 'LOCK 85%+' },
    { key: 'TRUST_80_plus', fallbackKey: 'TRUST_80', label: 'TRUST 80%+' },
  ]

  const getTierMetric = (splitName: string, key: string, fallbackKey?: string) => {
    const cum = metrics?.[splitName]?.[track]?.cumulative_tiers
    const ex = metrics?.[splitName]?.[track]?.exclusive_tiers
    return cum?.[key] ?? (fallbackKey ? cum?.[fallbackKey] : undefined) ?? ex?.[key]
  }

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            Decision-Tree v2 Leaf-by-Leaf OOT Audit
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            Pruned depth-3 tree with heteroscedastic conf(σ_i), DARKO bench replacement &amp; Four-Factors guards
          </p>
        </div>

        <SegmentedControl<LeafTrackKey>
          value={track}
          onChange={setTrack}
          size="xs"
          options={[
            { value: 'pure_fundamental', label: 'Pure Fundamental' },
            { value: 'market_aware', label: 'Market-Aware' },
          ]}
        />
      </div>

      {/* ULTRA_90 / LOCK_85 / TRUST_80+ Summary Strip across CV / 2026 HO / 2027 OOS */}
      {metrics && (
        <div className="grid grid-cols-1 divide-y divide-hairline border-b border-hairline bg-elevated/30 sm:grid-cols-3 sm:divide-x sm:divide-y-0">
          {tierStripSpecs.map((spec) => {
            const cv = getTierMetric('cv_2021_2025', spec.key, spec.fallbackKey)
            const ho = getTierMetric('holdout_2026', spec.key, spec.fallbackKey)
            const oos = getTierMetric('forward_2027', spec.key, spec.fallbackKey)
            return (
              <div key={spec.key} className="px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2">
                  <DecisionTierBadge
                    decisionTier={{ tier: spec.key.replace('_plus', ''), label: spec.label }}
                    variant="compact"
                  />
                  {cv?.coverage_pct !== undefined && (
                    <span className="font-mono text-[10px] tabular-nums text-fg-muted">
                      {cv.coverage_pct.toFixed(1)}% CV cov
                    </span>
                  )}
                </div>
                <div className="mt-1.5 flex items-baseline justify-between gap-2 font-mono text-[11px] tabular-nums">
                  <span>
                    <span className="text-fg-muted">CV </span>
                    <strong className={cn('font-semibold', accTone(cv?.accuracy_pct ?? 0))}>
                      {cv?.accuracy_pct !== undefined ? `${cv.accuracy_pct.toFixed(1)}%` : '—'}
                    </strong>
                  </span>
                  <span>
                    <span className="text-fg-muted">26HO </span>
                    <strong className={cn('font-semibold', accTone(ho?.accuracy_pct ?? 0))}>
                      {ho?.accuracy_pct !== undefined ? `${ho.accuracy_pct.toFixed(1)}%` : '—'}
                    </strong>
                  </span>
                  <span>
                    <span className="text-fg-muted">27OOS </span>
                    <strong className={cn('font-semibold', accTone(oos?.accuracy_pct ?? 0))}>
                      {oos?.accuracy_pct !== undefined ? `${oos.accuracy_pct.toFixed(1)}%` : '—'}
                    </strong>
                  </span>
                </div>
              </div>
            )
          })}
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="w-16 px-3.5 py-2 font-medium">Leaf</th>
              <th className="px-2.5 py-2 font-medium">Depth-3 Rule Path</th>
              <th className="px-2.5 py-2 text-right font-medium">CV 2021–25</th>
              <th className="px-2.5 py-2 text-right font-medium">2026 Holdout</th>
              <th className="px-2.5 py-2 text-right font-medium">2027 OOS</th>
              <th className="px-3.5 py-2 text-right font-medium">Pooled</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[12px]">
            {leaves.map((leaf) => {
              const tierCode = leafTierTag(leaf)
              const pooled = poolLeafSplits(leaf)
              return (
                <tr
                  key={leaf.leaf_id}
                  className={cn(
                    'transition-colors duration-150 hover:bg-hover',
                    tierCode === 'ULTRA_90' && 'bg-teal-500/[0.04]',
                  )}
                >
                  <td className="px-3.5 py-2 tabular-mono text-fg-muted">#{leaf.leaf_id}</td>
                  <td className="px-2.5 py-2">
                    <div className="flex flex-wrap items-center gap-2">
                      {tierCode && (
                        <DecisionTierBadge
                          decisionTier={{ tier: tierCode, label: '' }}
                          variant="compact"
                        />
                      )}
                      <span className="font-mono text-[11px] text-fg-secondary">
                        {formatRulePath(leaf.rule_path)}
                      </span>
                    </div>
                  </td>
                  <LeafSplitCell split={leaf.cv_2021_2025} />
                  <LeafSplitCell split={leaf.holdout_2026} />
                  <LeafSplitCell split={leaf.forward_2027} />
                  <LeafSplitCell split={pooled} bold />
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function LeafSplitCell({
  split,
  bold = false,
}: {
  split?: ArenaBacktestLeafSplit | null
  bold?: boolean
}) {
  if (!split || split.n_games <= 0) {
    return <td className="px-2.5 py-2 text-right tabular-mono text-fg-muted">—</td>
  }
  return (
    <td className="px-2.5 py-2 text-right tabular-mono">
      <span className={cn(bold ? 'font-semibold' : 'font-medium', accTone(split.accuracy_pct))}>
        {split.accuracy_pct.toFixed(1)}%
      </span>
      <span className="ml-1.5 text-[10px] text-fg-muted">
        ({split.correct}/{split.n_games})
      </span>
    </td>
  )
}
