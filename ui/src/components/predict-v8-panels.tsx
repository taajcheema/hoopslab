import type { PeriodPrediction, V8Context } from '@/lib/types'
import { cn, fmtPct, fmtSigned } from '@/lib/utils'
import { DecisionTierBadge } from '@/components/decision-tier-badge'

function formatPeriodSummary(
  period: PeriodPrediction,
  homeAbbr: string,
  awayAbbr: string,
): {
  pickTeam: string
  pickProb: number
  spreadLine: string
  sigmaText: string
  tieText: string | null
  hasActiveTier: boolean
} {
  const favorsHome = period.win_prob_home >= period.win_prob_away
  const pickTeam = (period.pick_team || (favorsHome ? homeAbbr : awayAbbr)).toUpperCase()
  const pickProb = favorsHome ? period.win_prob_home : period.win_prob_away
  const absMargin = Math.abs(period.fair_margin_home)
  const spreadLine = absMargin < 0.05 ? 'PK' : `-${absMargin.toFixed(1)}`
  const sigmaText =
    typeof period.sigma_margin === 'number' && !Number.isNaN(period.sigma_margin)
      ? `± ${period.sigma_margin.toFixed(1)}`
      : ''
  const tieText =
    typeof period.tie_prob_est === 'number' &&
    !Number.isNaN(period.tie_prob_est) &&
    period.tie_prob_est > 0
      ? `Tie ${fmtPct(period.tie_prob_est, 1, period.tie_prob_est > 1)}`
      : null
  const tierNorm = (period.tier ?? '').trim().toUpperCase()
  const hasActiveTier = Boolean(tierNorm && tierNorm !== 'PASS' && tierNorm !== 'NONE' && tierNorm !== 'ALL')
  return { pickTeam, pickProb, spreadLine, sigmaText, tieText, hasActiveTier }
}

export function FirstHalfQuarterStrip({
  firstHalf,
  firstQuarter,
  homeAbbr,
  awayAbbr,
}: {
  firstHalf?: PeriodPrediction | null
  firstQuarter?: PeriodPrediction | null
  homeAbbr: string
  awayAbbr: string
}) {
  if (!firstHalf && !firstQuarter) return null

  const items: Array<{ code: '1H' | '1Q'; title: string; data: PeriodPrediction }> = []
  if (firstHalf) {
    const isV2 = (firstHalf.model_version ?? '').toLowerCase().includes('v2')
    items.push({
      code: '1H',
      title: isV2 ? '1H v2 Starter-Dominance' : '1H Starter-Dominance',
      data: firstHalf,
    })
  }
  if (firstQuarter) items.push({ code: '1Q', title: '1Q Opening-Quarter', data: firstQuarter })

  return (
    <div
      aria-label="1H and 1Q starter-dominance projections"
      className={cn(
        'grid grid-cols-1 divide-y divide-hairline border-t border-hairline bg-elevated/30',
        items.length === 2 && 'sm:grid-cols-2 sm:divide-x sm:divide-y-0',
      )}
    >
      {items.map((item) => {
        const s = formatPeriodSummary(item.data, homeAbbr, awayAbbr)
        return (
          <div
            key={item.code}
            className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 font-mono text-[11px] tabular-nums"
          >
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-sm border border-hairline bg-surface px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-fg-secondary">
                {item.code}
              </span>
              <span className="font-semibold text-fg">
                {s.pickTeam} {fmtPct(s.pickProb, 1)}
              </span>
              <span className="text-fg-secondary">
                ({s.spreadLine}
                {s.sigmaText ? ` ${s.sigmaText}` : ''})
              </span>
              {s.hasActiveTier && item.data.tier && (
                <>
                  <span className="text-fg-muted">·</span>
                  <DecisionTierBadge
                    decisionTier={{ tier: item.data.tier, label: item.data.tier }}
                    variant="compact"
                  />
                </>
              )}
            </div>

            <div className="flex items-center gap-2 text-[10px] text-fg-muted">
              {s.tieText && <span>{s.tieText}</span>}
              <span className="hidden md:inline">{item.title}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

interface ContextPillSpec {
  id: string
  label: string
  detail: string
  tone: 'neutral' | 'emerald' | 'amber' | 'blue'
  title: string
}

function numActive(v: number | null | undefined, eps: number): v is number {
  return typeof v === 'number' && !Number.isNaN(v) && Math.abs(v) >= eps
}

export function V8ContextPills({
  context,
  homeAbbr,
  awayAbbr,
}: {
  context?: V8Context | null
  homeAbbr: string
  awayAbbr: string
}) {
  if (!context) return null

  const pills: ContextPillSpec[] = []

  if (context.nov_jan_ev_flag) {
    pills.push({
      id: 'nov-jan-ev',
      label: '+EV Pocket',
      detail: 'Nov–Jan Healthy',
      tone: 'emerald',
      title: 'v8 Nov–Jan healthy game pocket (+14.6% fair EV at >=6pp divergence across 2021–2027 OOT)',
    })
  }

  if (
    typeof context.shock_gate_weight === 'number' &&
    !Number.isNaN(context.shock_gate_weight)
  ) {
    const w = context.shock_gate_weight
    pills.push({
      id: 'shock-gate',
      label: 'Shock Gate',
      detail: `w=${w.toFixed(2)}`,
      tone: w < 0.35 ? 'blue' : 'neutral',
      title: 'v8 Shock Market effective fundamental blend weight after divergence/April/PAR gating',
    })
  }

  if (numActive(context.west_to_east_tz_jetlag, 0.5)) {
    pills.push({
      id: 'w2e-jetlag',
      label: 'W→E Jetlag',
      detail: `${fmtSigned(context.west_to_east_tz_jetlag, 0)}h`,
      tone: 'amber',
      title: 'West-to-East timezone circadian jetlag differential (v8c)',
    })
  }

  const hasHomeChurn = numActive(context.home_churn_drtg, 0.05)
  const hasAwayChurn = numActive(context.away_churn_drtg, 0.05)
  if (hasHomeChurn || hasAwayChurn) {
    const parts: string[] = []
    if (hasAwayChurn) parts.push(`${awayAbbr} ${fmtSigned(context.away_churn_drtg, 1)}`)
    if (hasHomeChurn) parts.push(`${homeAbbr} ${fmtSigned(context.home_churn_drtg, 1)}`)
    pills.push({
      id: 'churn-drtg',
      label: 'Trade Churn DRtg',
      detail: parts.join(' / '),
      tone: 'neutral',
      title: 'Cosine trade-turnover adjusted defensive rating signal (v8b)',
    })
  }

  if (numActive(context.departed_darko_70d_diff, 0.2)) {
    pills.push({
      id: 'departed-darko',
      label: 'Departed DARKO 70d',
      detail: fmtSigned(context.departed_darko_70d_diff, 1),
      tone: 'neutral',
      title: '70-day departed roster DARKO impact differential (v8b)',
    })
  }

  if (numActive(context.playin_cutline_urgency_diff, 0.05)) {
    pills.push({
      id: 'playin-urgency',
      label: 'Play-In Urgency',
      detail: fmtSigned(context.playin_cutline_urgency_diff, 2),
      tone: 'blue',
      title: 'Late-season Play-In cutline seeding leverage differential (v8a)',
    })
  }

  if (numActive(context.clinched_seed_lock_diff, 0.05)) {
    pills.push({
      id: 'seed-lock',
      label: 'Seed Lock',
      detail: fmtSigned(context.clinched_seed_lock_diff, 2),
      tone: 'amber',
      title: 'Clinched seed lock rest/coasting risk differential (v8a)',
    })
  }

  if (numActive(context.both_meaningless_net_diff, 0.05)) {
    pills.push({
      id: 'meaningless-net',
      label: 'Meaningless Net',
      detail: fmtSigned(context.both_meaningless_net_diff, 1),
      tone: 'neutral',
      title: 'Both-teams-eliminated/locked net rating attenuation (v8a)',
    })
  }

  if (pills.length === 0) return null

  const toneClasses: Record<ContextPillSpec['tone'], string> = {
    neutral: 'border-hairline bg-elevated text-fg-secondary',
    emerald:
      'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400',
    amber:
      'border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-300',
    blue: 'border-accent/35 bg-accent-soft text-accent',
  }

  return (
    <div
      aria-label="Active model context signals"
      className="flex flex-wrap items-center gap-1.5 border-t border-hairline bg-surface px-4 py-2 font-mono text-[10px] tabular-nums"
    >
      <span className="mr-1 uppercase tracking-wider text-fg-muted">Context Signals</span>
      {pills.map((pill) => (
        <span
          key={pill.id}
          title={pill.title}
          className={cn(
            'inline-flex items-center gap-1.5 rounded-sm border px-1.5 py-0.5',
            toneClasses[pill.tone],
          )}
        >
          <span className="font-medium">{pill.label}</span>
          <span className="opacity-85">{pill.detail}</span>
        </span>
      ))}
    </div>
  )
}
