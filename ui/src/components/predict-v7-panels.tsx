import type { FourFactorsMov, SteamSignal } from '@/lib/types'
import { cn, fmtFeatureLabel, fmtPct, fmtSigned } from '@/lib/utils'
import { StatusDot, SteamBadge } from '@/components/ui'

export interface DarkoTeamInfo {
  teamReplBpm: number
  replSavingsPts: number
  b2bQProb?: number | null
  teamAbbr: string
}

const FLAT_REPLACEMENT_FLOOR = -4.0

function fmtFactorVal(key: string, val: number | undefined): string {
  if (val === undefined || Number.isNaN(val)) return '—'
  const k = key.toLowerCase()
  if (k.includes('pct') || k.includes('efg') || k.includes('tov') || k.includes('orb') || k.includes('ftf') || k.includes('ftr')) {
    const pct = Math.abs(val) <= 1.2 ? val * 100 : val
    return `${pct.toFixed(1)}%`
  }
  return val.toFixed(2)
}

function pickFactorValue(
  factors: Record<string, number> | null | undefined,
  keys: string[],
): number | undefined {
  if (!factors) return undefined
  for (const k of keys) {
    if (typeof factors[k] === 'number' && !Number.isNaN(factors[k])) {
      return factors[k]
    }
  }
  return undefined
}

export function DarkoTeamReplacementRow({ info }: { info?: DarkoTeamInfo | null }) {
  if (!info) return null
  const deltaVsFloor = info.teamReplBpm - FLAT_REPLACEMENT_FLOOR
  const hasB2bQ =
    typeof info.b2bQProb === 'number' && !Number.isNaN(info.b2bQProb) && info.b2bQProb > 0

  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-hairline bg-elevated/40 px-3.5 py-1.5 font-mono text-[11px] tabular-nums">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[10px] uppercase tracking-wider text-fg-muted">DARKO 240m Repl</span>
        <span className="rounded-sm border border-hairline bg-surface px-1.5 py-0.5 text-[10px] font-medium text-fg">
          {fmtSigned(info.teamReplBpm, 1)} BPM
          <span className="ml-1 text-fg-muted">vs -4.0 floor</span>
        </span>
        <span
          className={cn(
            'text-[10px] font-medium',
            deltaVsFloor >= 1.5
              ? 'text-emerald-600 dark:text-emerald-400'
              : deltaVsFloor <= -0.5
                ? 'text-rose-600 dark:text-rose-400'
                : 'text-fg-secondary',
          )}
        >
          ({fmtSigned(deltaVsFloor, 1)} bench)
        </span>
      </div>

      <div className="flex items-center gap-2.5 text-[10px]">
        <span className="text-fg-secondary">
          Savings{' '}
          <strong
            className={cn(
              'font-semibold',
              info.replSavingsPts >= 0.5
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-fg',
            )}
          >
            {fmtSigned(info.replSavingsPts, 2, ' pts')}
          </strong>
        </span>
        {hasB2bQ && (
          <span className="text-fg-muted">
            B2B Q {(info.b2bQProb! <= 1 ? info.b2bQProb! * 100 : info.b2bQProb!).toFixed(0)}%
          </span>
        )}
      </div>
    </div>
  )
}

export function FourFactorsMovCard({
  data,
  awayAbbr,
  homeAbbr,
}: {
  data?: FourFactorsMov | null
  awayAbbr: string
  homeAbbr: string
}) {
  if (!data) return null

  const weights = data.thesis_weights_pct ?? { efg: 41.3, tov: 37.2, orb: 13.5, ftf: 8.1 }
  const nonGtDiff = data.home_non_gt_ortg - data.away_non_gt_ortg

  const factorSpecs = [
    {
      key: 'efg',
      label: 'eFG%',
      weight: weights.efg,
      keys: ['efg', 'efg_pct', 'off_efg', 'off_efg_pct', 'efg_diff'],
      invert: false,
    },
    {
      key: 'tov',
      label: 'TOV%',
      weight: weights.tov,
      keys: ['tov', 'tov_pct', 'off_tov', 'off_tov_pct', 'tov_diff'],
      invert: true,
    },
    {
      key: 'orb',
      label: 'ORB%',
      weight: weights.orb,
      keys: ['orb', 'orb_pct', 'off_orb', 'off_orb_pct', 'orb_diff'],
      invert: false,
    },
    {
      key: 'ftf',
      label: 'FTF',
      weight: weights.ftf,
      keys: ['ftf', 'ftr', 'ft_rate', 'off_ftf', 'off_ftr', 'ftf_diff'],
      invert: false,
    },
  ]

  const hasFactorBreakdown = factorSpecs.some(
    (s) =>
      pickFactorValue(data.home_factors, s.keys) !== undefined &&
      pickFactorValue(data.away_factors, s.keys) !== undefined,
  )

  return (
    <section
      aria-label="Four-Factors Skill-MOV Breakdown"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-[13px] font-semibold text-fg">Four-Factors Skill-MOV</h2>
          <span className="font-mono text-[11px] text-fg-muted">
            Non-Garbage-Time Decomposition
          </span>
        </div>
        <span className="font-mono text-[11px] tabular-nums text-fg-secondary">
          eFG {weights.efg.toFixed(1)}% · TOV {weights.tov.toFixed(1)}% · ORB{' '}
          {weights.orb.toFixed(1)}% · FTF {weights.ftf.toFixed(1)}%
        </span>
      </div>

      {/* Flat Hairline-Divided Metric Strip */}
      <div className="grid grid-cols-2 divide-y divide-hairline sm:grid-cols-4 sm:divide-x sm:divide-y-0">
        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Skill-MOV Diff ({homeAbbr} − {awayAbbr})
          </div>
          <div
            className={cn(
              'mt-0.5 tabular-mono text-[15px] font-semibold',
              data.ff_skill_mov_diff > 0.2
                ? 'text-emerald-600 dark:text-emerald-400'
                : data.ff_skill_mov_diff < -0.2
                  ? 'text-rose-600 dark:text-rose-400'
                  : 'text-fg',
            )}
          >
            {fmtSigned(data.ff_skill_mov_diff, 2, ' pts')}
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            {awayAbbr} {fmtSigned(data.away_ff_skill_mov, 1)} · {homeAbbr}{' '}
            {fmtSigned(data.home_ff_skill_mov, 1)}
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Non-GT Adj ORtg
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-fg">
            {fmtSigned(nonGtDiff, 1, ' pts')}
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            {awayAbbr} {data.away_non_gt_ortg.toFixed(1)} · {homeAbbr}{' '}
            {data.home_non_gt_ortg.toFixed(1)}
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            {awayAbbr} Scoring Luck
          </div>
          <div
            className={cn(
              'mt-0.5 tabular-mono text-[15px] font-semibold',
              data.away_luck_resid >= 1.0
                ? 'text-amber-700 dark:text-amber-400'
                : data.away_luck_resid <= -1.0
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : 'text-fg',
            )}
          >
            {fmtSigned(data.away_luck_resid, 2, ' pts')}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            {data.away_luck_resid >= 0.75
              ? 'Outrunning 4-factors'
              : data.away_luck_resid <= -0.75
                ? 'Positive regression due'
                : 'Near skill baseline'}
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            {homeAbbr} Scoring Luck
          </div>
          <div
            className={cn(
              'mt-0.5 tabular-mono text-[15px] font-semibold',
              data.home_luck_resid >= 1.0
                ? 'text-amber-700 dark:text-amber-400'
                : data.home_luck_resid <= -1.0
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : 'text-fg',
            )}
          >
            {fmtSigned(data.home_luck_resid, 2, ' pts')}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            {data.home_luck_resid >= 0.75
              ? 'Outrunning 4-factors'
              : data.home_luck_resid <= -0.75
                ? 'Positive regression due'
                : 'Near skill baseline'}
          </div>
        </div>
      </div>

      {hasFactorBreakdown && (
        <div className="grid grid-cols-2 divide-y divide-hairline border-t border-hairline bg-elevated/30 font-mono text-[11px] tabular-nums sm:grid-cols-4 sm:divide-x sm:divide-y-0">
          {factorSpecs.map((spec) => {
            const av = pickFactorValue(data.away_factors, spec.keys)
            const hv = pickFactorValue(data.home_factors, spec.keys)
            const homeBetter =
              av !== undefined && hv !== undefined
                ? spec.invert
                  ? hv < av
                  : hv > av
                : null
            return (
              <div key={spec.key} className="flex items-center justify-between px-3.5 py-1.5">
                <span className="text-[10px] text-fg-muted">
                  {spec.label}{' '}
                  <span className="opacity-75">({spec.weight.toFixed(0)}%)</span>
                </span>
                <span className="text-fg-secondary">
                  <span className={cn(homeBetter === false && 'font-medium text-fg')}>
                    {awayAbbr} {fmtFactorVal(spec.key, av)}
                  </span>
                  <span className="mx-1 text-fg-muted">/</span>
                  <span className={cn(homeBetter === true && 'font-medium text-accent')}>
                    {homeAbbr} {fmtFactorVal(spec.key, hv)}
                  </span>
                </span>
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}

export function KalshiSteamPanel({
  steam,
  winProbHome,
  homeAbbr,
}: {
  steam: SteamSignal
  winProbHome: number
  homeAbbr: string
}) {
  return (
    <section className="rounded-lg border border-hairline bg-surface px-4 py-3 surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <StatusDot
            tone={
              steam.severity === 'critical'
                ? 'rose'
                : steam.severity === 'high'
                  ? 'amber'
                  : 'muted'
            }
          />
          <span className="text-[13px] font-semibold text-fg">Kalshi Pre-Tip Steam Monitor</span>
          {steam.ticker && (
            <span className="font-mono text-[11px] text-fg-muted">{steam.ticker}</span>
          )}
        </div>
        <SteamBadge steam={steam} />
      </div>

      <div className="mt-2.5 grid grid-cols-2 gap-3 font-mono text-[12px] tabular-nums sm:grid-cols-4">
        <div>
          <div className="text-[10px] uppercase tracking-wider text-fg-muted">
            Open ({homeAbbr})
          </div>
          <div className="mt-0.5 text-fg">
            {steam.opening_home_prob !== null && steam.opening_home_prob !== undefined
              ? fmtPct(steam.opening_home_prob, 1)
              : '—'}
          </div>
        </div>
        <div>
          <div className="text-[10px] uppercase tracking-wider text-fg-muted">
            Current ({homeAbbr})
          </div>
          <div className="mt-0.5 text-fg">
            {steam.market_home_prob !== null && steam.market_home_prob !== undefined
              ? fmtPct(steam.market_home_prob, 1)
              : '—'}
          </div>
        </div>
        <div>
          <div className="text-[10px] uppercase tracking-wider text-fg-muted">Model Edge</div>
          <div
            className={cn(
              'mt-0.5 font-medium',
              steam.market_home_prob !== null &&
                steam.market_home_prob !== undefined &&
                Math.abs(winProbHome - steam.market_home_prob) >= 0.04
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-fg',
            )}
          >
            {steam.market_home_prob !== null && steam.market_home_prob !== undefined
              ? fmtSigned((winProbHome - steam.market_home_prob) * 100, 1, ' pp')
              : '—'}
          </div>
        </div>
        <div>
          <div className="text-[10px] uppercase tracking-wider text-fg-muted">Snapshots</div>
          <div className="mt-0.5 text-fg-secondary">{steam.snapshots_count}</div>
        </div>
      </div>
    </section>
  )
}

export function FeatureContributionsPanel({
  entries,
  maxAbs,
  awayAbbr,
  homeAbbr,
}: {
  entries: Array<[string, number]>
  maxAbs: number
  awayAbbr: string
  homeAbbr: string
}) {
  if (entries.length === 0) return null
  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
        <h2 className="text-[13px] font-semibold text-fg">Feature Contribution Breakdown</h2>
        <span className="font-mono text-[11px] text-fg-muted">
          + favors {homeAbbr} · − favors {awayAbbr}
        </span>
      </div>

      <div className="divide-y divide-hairline">
        {entries.map(([key, value]) => {
          const widthPct = Math.min(100, (Math.abs(value) / maxAbs) * 100)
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
  )
}
