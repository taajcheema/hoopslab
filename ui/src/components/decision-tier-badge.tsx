import type { DecisionTier } from '@/lib/types'
import { cn, fmtPct, fmtSigmaRegime } from '@/lib/utils'
import { StatusDot } from '@/components/ui'

type TierTone = 'ultra' | 'emerald' | 'blue' | 'strong' | 'lean' | 'pass'

interface TierPresentation {
  tone: TierTone
  shortLabel: string
  isHighConviction: boolean
}

function classifyTier(rawTier: string | undefined, fallbackLabel?: string): TierPresentation {
  const key = (rawTier ?? '').trim().toLowerCase()
  if (key === 'ultra_90' || key === 'ultra_90_plus') {
    return { tone: 'ultra', shortLabel: 'ULTRA 90%+', isHighConviction: true }
  }
  if (key === 'elite_lock_90') {
    return { tone: 'ultra', shortLabel: 'ELITE LOCK 90%', isHighConviction: true }
  }
  if (key === 'lock_85' || key === 'lock_85_plus') {
    return { tone: 'emerald', shortLabel: 'LOCK 85%+', isHighConviction: true }
  }
  if (key === 'trust_80' || key === 'trust_80_plus') {
    return { tone: 'blue', shortLabel: 'TRUST 80%+', isHighConviction: true }
  }
  if (key === 'high_conviction_80') {
    return { tone: 'blue', shortLabel: 'CONVICTION 80%+', isHighConviction: true }
  }
  if (key === 'strong_74' || key === 'strong_74_plus') {
    return { tone: 'strong', shortLabel: 'STRONG 74%+', isHighConviction: false }
  }
  if (key === 'lean_66' || key === 'lean_66_plus') {
    return { tone: 'lean', shortLabel: 'LEAN 66%+', isHighConviction: false }
  }
  if (key === 'pass' || !key) {
    return { tone: 'pass', shortLabel: 'PASS', isHighConviction: false }
  }
  const readable = fallbackLabel?.trim() || key.replace(/_/g, ' ').toUpperCase()
  if (key.includes('90')) {
    return { tone: 'ultra', shortLabel: readable, isHighConviction: true }
  }
  if (key.includes('85') || key.includes('84')) {
    return { tone: 'emerald', shortLabel: readable, isHighConviction: false }
  }
  if (key.includes('80') || key.includes('79')) {
    return { tone: 'blue', shortLabel: readable, isHighConviction: false }
  }
  if (key === 'all') {
    return { tone: 'pass', shortLabel: readable, isHighConviction: false }
  }
  return { tone: 'strong', shortLabel: readable, isHighConviction: false }
}

export function isHighConvictionTier(decisionTier?: DecisionTier | null): boolean {
  if (!decisionTier?.tier) return false
  return classifyTier(decisionTier.tier).isHighConviction
}

function formatTrackLabel(track?: string): string | null {
  if (!track) return null
  const t = track.toLowerCase()
  if (t === 'pure_fundamental' || t === 'fundamental') return 'Pure Fundamental'
  if (t === 'market_aware') return 'Market-Aware'
  if (t === 'playoff_series') return 'Playoff Series'
  return track.replace(/_/g, ' ')
}

function formatFlagLabel(flag: string): string {
  const cleaned = flag.includes(':') ? flag.slice(flag.indexOf(':') + 1) : flag
  const map: Record<string, string> = {
    ff_skill_disagrees: 'FF Skill-MOV disagrees',
    deep_bench_stack_trap: 'Deep-bench B2B stack trap',
    injury_chaos_trap: 'Injury chaos trap',
    panel_disagreement_trap: 'Model panel split',
    high_sigma_shootout_cap: 'High-σ shootout cap',
    low_sigma_boost_active: 'Low-σ volatility boost',
    darko_240_disagrees: 'DARKO 240m disagrees',
    star_out_b2b_stack: 'Star-out B2B stack',
    b2b_trap: 'B2B fatigue trap',
    b2b_soft_trap: 'B2B soft trap',
    stint_rapm_disagrees: 'Stint-RAPM disagrees',
    stint_top7_disagrees: 'Stint Top-7 disagrees',
    model_market_disagree: 'Model vs market disagree',
    expert_disagreement_trap: 'Expert spread wide',
    close_win_luck_trap: 'Close-game luck flag',
    low_continuity_flag: 'Low roster continuity',
  }
  return map[cleaned] ?? cleaned.replace(/_/g, ' ')
}

function normalizeProb(val: number | null | undefined): number | null {
  if (val === null || val === undefined || Number.isNaN(val)) return null
  return val > 1 ? val / 100 : val
}

function normalizePct(val: number | null | undefined): number | null {
  if (val === null || val === undefined || Number.isNaN(val)) return null
  return val <= 1 ? val * 100 : val
}

function extractGuardBadges(decisionTier: DecisionTier): Array<{ label: string; kind: 'warn' | 'info' }> {
  const seen = new Set<string>()
  const out: Array<{ label: string; kind: 'warn' | 'info' }> = []

  const push = (rawKey: string, kind: 'warn' | 'info') => {
    const label = formatFlagLabel(rawKey)
    if (!label || seen.has(label)) return
    seen.add(label)
    out.push({ label, kind })
  }

  for (const flag of Array.isArray(decisionTier.trap_flags) ? decisionTier.trap_flags : []) {
    if (flag) push(flag, 'warn')
  }
  for (const reason of Array.isArray(decisionTier.downgrade_reasons) ? decisionTier.downgrade_reasons : []) {
    if (reason) push(reason, 'warn')
  }

  if (decisionTier.guards && typeof decisionTier.guards === 'object') {
    const g = decisionTier.guards
    if (g.ff_skill_agrees === false) push('ff_skill_disagrees', 'warn')
    if (g.deep_bench_stack_trap === true) push('deep_bench_stack_trap', 'warn')
    if (g.injury_chaos_trap === true) push('injury_chaos_trap', 'warn')
    if (g.panel_disagreement_trap === true) push('panel_disagreement_trap', 'warn')
    if (g.high_sigma_shootout_cap === true) push('high_sigma_shootout_cap', 'warn')
    if (g.low_sigma_boost_active === true) push('low_sigma_boost_active', 'info')
  }

  return out
}

export function DecisionTierBadge({
  decisionTier,
  variant = 'compact',
  sigmaMargin,
  sigmaRatio,
  className,
}: {
  decisionTier?: DecisionTier | null
  variant?: 'compact' | 'panel'
  sigmaMargin?: number | null
  sigmaRatio?: number | null
  className?: string
}) {
  if (!decisionTier || !decisionTier.tier) return null

  const meta = classifyTier(decisionTier.tier, decisionTier.label)
  const displayLabel = decisionTier.label?.trim() || meta.shortLabel
  const ootAccPct = normalizePct(decisionTier.expected_oot_acc_pct)
  const confProb = normalizeProb(decisionTier.confidence ?? decisionTier.win_prob_pick)
  const treeProb = normalizeProb(decisionTier.tree_prob ?? decisionTier.tree_p_correct)
  const trackLabel = formatTrackLabel(decisionTier.track)
  const guardBadges = extractGuardBadges(decisionTier)

  const effectiveSigma =
    typeof decisionTier.sigma_i === 'number' && !Number.isNaN(decisionTier.sigma_i)
      ? decisionTier.sigma_i
      : typeof sigmaMargin === 'number' && !Number.isNaN(sigmaMargin)
        ? sigmaMargin
        : null
  const effectiveRatio =
    typeof decisionTier.sigma_ratio === 'number' && !Number.isNaN(decisionTier.sigma_ratio)
      ? decisionTier.sigma_ratio
      : sigmaRatio
  const sigmaRegime =
    effectiveSigma !== null ? fmtSigmaRegime(effectiveSigma, effectiveRatio) : null

  const pillClasses: Record<TierTone, string> = {
    ultra:
      'inline-flex items-center gap-1.5 rounded-sm border border-teal-500/45 bg-teal-500/14 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide tabular-nums text-teal-800 dark:border-teal-400/40 dark:bg-teal-400/14 dark:text-teal-300',
    emerald:
      'inline-flex items-center gap-1.5 rounded-sm border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide tabular-nums text-emerald-700 dark:text-emerald-400',
    blue: 'inline-flex items-center gap-1.5 rounded-sm border border-accent/35 bg-accent-soft px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide tabular-nums text-accent',
    strong:
      'inline-flex items-center gap-1.5 rounded-sm border border-hairline bg-elevated px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide tabular-nums text-fg-secondary',
    lean: 'inline-flex items-center gap-1 rounded-sm border border-hairline bg-surface px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wide tabular-nums text-fg-muted',
    pass: 'inline-flex items-center font-mono text-[10px] uppercase tracking-wide text-fg-muted',
  }

  if (variant === 'compact') {
    const titleParts = [displayLabel]
    if (ootAccPct !== null) titleParts.push(`OOT Acc ${ootAccPct.toFixed(1)}%`)
    if (effectiveSigma !== null && sigmaRegime) {
      titleParts.push(`σ_i ${effectiveSigma.toFixed(1)} (${sigmaRegime.label})`)
    }
    if (decisionTier.agreement) titleParts.push(decisionTier.agreement)
    if (guardBadges.length > 0) {
      titleParts.push(`Guards: ${guardBadges.map((g) => g.label).join(', ')}`)
    }

    return (
      <span className={cn(pillClasses[meta.tone], className)} title={titleParts.join(' · ')}>
        {meta.tone === 'ultra' && <StatusDot tone="teal" />}
        {meta.tone === 'emerald' && <StatusDot tone="emerald" />}
        {meta.tone === 'blue' && <StatusDot tone="blue" />}
        <span>{meta.shortLabel}</span>
        {ootAccPct !== null && meta.isHighConviction && (
          <span className="opacity-80">{ootAccPct.toFixed(0)}%</span>
        )}
      </span>
    )
  }

  return (
    <section
      aria-label="Decision-tree conviction tier"
      className={cn(
        'rounded-lg border border-hairline bg-surface px-4 py-3 surface-inset',
        className,
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className={pillClasses[meta.tone]}>
            {meta.tone === 'ultra' && <StatusDot tone="teal" />}
            {meta.tone === 'emerald' && <StatusDot tone="emerald" />}
            {meta.tone === 'blue' && <StatusDot tone="blue" />}
            <span>{displayLabel}</span>
          </span>

          {decisionTier.pick_team && (
            <span className="text-[13px] font-medium text-fg">
              Pick: <span className="font-semibold">{decisionTier.pick_team}</span>
              {confProb !== null && (
                <span className="ml-1.5 font-mono text-[12px] tabular-nums text-fg-secondary">
                  ({fmtPct(confProb, 1)})
                </span>
              )}
            </span>
          )}

          {trackLabel && (
            <span className="font-mono text-[11px] text-fg-muted">· {trackLabel}</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums text-fg-secondary">
          {ootAccPct !== null && (
            <span>
              OOT Acc{' '}
              <strong
                className={cn(
                  'font-semibold',
                  ootAccPct >= 90
                    ? 'text-teal-700 dark:text-teal-300'
                    : ootAccPct >= 85
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : ootAccPct >= 80
                        ? 'text-accent'
                        : 'text-fg',
                )}
              >
                {ootAccPct.toFixed(1)}%
              </strong>
            </span>
          )}
          {treeProb !== null && (
            <span>
              Tree Leaf <strong className="font-medium text-fg">{fmtPct(treeProb, 1)}</strong>
            </span>
          )}
          {effectiveSigma !== null && sigmaRegime && (
            <span
              className={cn(
                sigmaRegime.tone === 'low'
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : sigmaRegime.tone === 'high'
                    ? 'text-amber-700 dark:text-amber-400'
                    : 'text-fg-secondary',
              )}
            >
              σ_i ±{effectiveSigma.toFixed(1)} ({decisionTier.volatility_label || sigmaRegime.label})
            </span>
          )}
        </div>
      </div>

      {(decisionTier.agreement || decisionTier.description || guardBadges.length > 0) && (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-2 font-mono text-[11px]">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-fg-secondary">
            {decisionTier.agreement && <span>{decisionTier.agreement}</span>}
            {!decisionTier.agreement && decisionTier.description && (
              <span>{decisionTier.description}</span>
            )}
          </div>

          {guardBadges.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] uppercase tracking-wider text-fg-muted">Guards</span>
              {guardBadges.map((g) => (
                <span
                  key={g.label}
                  className={cn(
                    'rounded-sm border px-1.5 py-0.5 text-[10px] font-medium',
                    g.kind === 'info'
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
                      : 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400',
                  )}
                >
                  {g.label}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  )
}
