import { useEffect, useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Clock } from 'lucide-react'
import { postSecondHalf } from '@/lib/api'
import type {
  LiveRegressionAlert,
  SecondHalfRequest,
  SecondHalfResponse,
  TeamRankingRow,
} from '@/lib/types'
import { cn, fmtPct, fmtSigned, fmtSpread } from '@/lib/utils'
import {
  InlineError,
  ProbSplitBar,
  SegmentedControl,
  StatusDot,
  TeamSelect,
} from '@/components/ui'
import { DecisionTierBadge } from '@/components/decision-tier-badge'
import {
  LiveRegressionBadge,
  isActiveRegressionAlert,
} from '@/components/live-regression-badge'

export interface SecondHalfSeed extends Partial<SecondHalfRequest> {
  regressionAlert?: LiveRegressionAlert | null
  nonce?: number
}

const DEFAULT_2H_REQ: SecondHalfRequest = {
  home_team: 'okc',
  away_team: 'bos',
  margin_1h: -6,
  neutral: false,
  ht_3p_luck_diff: -3.2,
  ht_foul_trouble_diff: 1.5,
  ht_orb_diff: 2,
  ht_ft_luck_diff: -0.5,
  ht_xefg_qual_diff: 0.4,
  ht_q3_poss_home: 1,
  ht_total_pts_pace: 0,
}

function isNum(v: number | null | undefined): v is number {
  return typeof v === 'number' && !Number.isNaN(v)
}

function hasActive2hTier(tier: string | null | undefined): boolean {
  const norm = (tier ?? '').trim().toUpperCase()
  return Boolean(norm && norm !== 'PASS' && norm !== 'NONE' && norm !== 'ALL')
}

export function LiveCardSecondHalfStrip({
  secondHalf,
  homeAbbr,
  awayAbbr,
}: {
  secondHalf?: SecondHalfResponse | null
  homeAbbr: string
  awayAbbr: string
}) {
  if (!secondHalf || !isNum(secondHalf.win_prob_2h_home)) return null

  const favHome = secondHalf.win_prob_2h_home >= (secondHalf.win_prob_2h_away ?? 1 - secondHalf.win_prob_2h_home)
  const pickTeam = (secondHalf.pick_2h_team || (favHome ? homeAbbr : awayAbbr)).toUpperCase()
  const pickProb = favHome
    ? secondHalf.win_prob_2h_home
    : (secondHalf.win_prob_2h_away ?? 1 - secondHalf.win_prob_2h_home)
  const fgHome = isNum(secondHalf.full_game_win_prob_home) ? secondHalf.full_game_win_prob_home : null

  return (
    <div
      aria-label="Halftime 2H projection"
      className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline bg-elevated/40 px-3.5 py-2 font-mono text-[10.5px] tabular-nums"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="inline-flex items-center gap-1 rounded-sm border border-accent/35 bg-accent-soft px-1.5 py-0.5 text-[9.5px] font-semibold uppercase tracking-wider text-accent">
          <StatusDot tone="blue" />
          2H
        </span>
        <span className="font-semibold text-fg">
          {pickTeam} {fmtPct(pickProb, 1)}
        </span>
        <span className="text-fg-secondary">
          ({fmtSpread(secondHalf.fair_margin_2h_home, homeAbbr, awayAbbr)}
          {isNum(secondHalf.sigma_2h) ? ` ±${secondHalf.sigma_2h.toFixed(1)}` : ''})
        </span>
        {hasActive2hTier(secondHalf.tier_2h) && secondHalf.tier_2h && (
          <DecisionTierBadge
            decisionTier={{ tier: secondHalf.tier_2h, label: `2H ${secondHalf.tier_2h}` }}
            variant="compact"
          />
        )}
      </div>

      {fgHome !== null && (
        <span className="text-[10px] text-fg-muted">
          HT Final: <strong className="font-medium text-fg">{homeAbbr} {fmtPct(fgHome, 1)}</strong>
        </span>
      )}
    </div>
  )
}

export function SecondHalfCalculatorPanel({
  teams,
  seed,
}: {
  teams: TeamRankingRow[]
  seed?: SecondHalfSeed | null
}) {
  const [req, setReq] = useState<SecondHalfRequest>(DEFAULT_2H_REQ)
  const [seededAlert, setSeededAlert] = useState<LiveRegressionAlert | null>(null)

  useEffect(() => {
    if (!seed) return
    setReq((prev) => ({
      ...prev,
      home_team: seed.home_team || prev.home_team,
      away_team: seed.away_team || prev.away_team,
      margin_1h: seed.margin_1h !== undefined ? seed.margin_1h : prev.margin_1h,
      ht_3p_luck_diff:
        seed.ht_3p_luck_diff !== undefined ? seed.ht_3p_luck_diff : prev.ht_3p_luck_diff,
      ht_foul_trouble_diff:
        seed.ht_foul_trouble_diff !== undefined
          ? seed.ht_foul_trouble_diff
          : prev.ht_foul_trouble_diff,
      ht_orb_diff: seed.ht_orb_diff !== undefined ? seed.ht_orb_diff : prev.ht_orb_diff,
      ht_total_pts_pace:
        seed.ht_total_pts_pace !== undefined ? seed.ht_total_pts_pace : prev.ht_total_pts_pace,
    }))
    setSeededAlert(seed.regressionAlert ?? null)
  }, [seed])

  const mutation = useMutation({
    mutationFn: (payload: SecondHalfRequest) => postSecondHalf(payload),
  })

  useEffect(() => {
    mutation.mutate(req)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [req])

  const homeMeta = useMemo(
    () => teams.find((t) => t.team_id === req.home_team),
    [teams, req.home_team],
  )
  const awayMeta = useMemo(
    () => teams.find((t) => t.team_id === req.away_team),
    [teams, req.away_team],
  )
  const homeAbbr = homeMeta?.abbr ?? (req.home_team || 'HOME').toUpperCase()
  const awayAbbr = awayMeta?.abbr ?? (req.away_team || 'AWAY').toUpperCase()

  const out = mutation.data
  const activeAlert = out?.regression_alert ?? seededAlert
  const showAlert = isActiveRegressionAlert(activeAlert)

  const q3PossValue =
    (req.ht_q3_poss_home ?? 0) > 0 ? 'home' : (req.ht_q3_poss_home ?? 0) < 0 ? 'away' : 'even'

  return (
    <section
      id="halftime-2h-calculator"
      className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-2.5">
        <div className="flex items-center gap-2">
          <Clock className="h-3.5 w-3.5 text-fg-muted" />
          <h2 className="text-[13px] font-semibold text-fg">
            Halftime 2H Model &amp; Full-Game Calibration Calculator
          </h2>
        </div>
        <span className="font-mono text-[11px] text-fg-muted">
          {out?.model_version ?? 'second_half_v1'} · -205.3 bps &amp; +222W vs Scaled-v8 · 2H TRUST_80 82.8%
        </span>
      </div>

      <div className="grid grid-cols-1 divide-y divide-hairline lg:grid-cols-[1.25fr_1fr] lg:divide-x lg:divide-y-0">
        {/* Halftime Inputs */}
        <div className="space-y-4 p-4">
          {teams.length > 0 && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <TeamSelect
                label="Away Team"
                value={req.away_team}
                onChange={(v) => setReq((p) => ({ ...p, away_team: v }))}
                teams={teams}
                excludeTeamId={req.home_team}
              />
              <TeamSelect
                label="Home Team"
                value={req.home_team}
                onChange={(v) => setReq((p) => ({ ...p, home_team: v }))}
                teams={teams}
                excludeTeamId={req.away_team}
              />
              <div className="flex flex-col gap-1">
                <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                  Site
                </span>
                <SegmentedControl<'home' | 'neutral'>
                  value={req.neutral ? 'neutral' : 'home'}
                  onChange={(val) => setReq((p) => ({ ...p, neutral: val === 'neutral' }))}
                  options={[
                    { value: 'home', label: 'Home/Away' },
                    { value: 'neutral', label: 'Neutral' },
                  ]}
                />
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 gap-3 border-t border-hairline pt-3 sm:grid-cols-3">
            <CompactNumberInput
              label={`1H Margin (${homeAbbr} − ${awayAbbr})`}
              value={req.margin_1h}
              step={1}
              onChange={(v) => setReq((p) => ({ ...p, margin_1h: v }))}
              hint={
                req.margin_1h >= 0
                  ? `${homeAbbr} +${req.margin_1h}`
                  : `${awayAbbr} +${Math.abs(req.margin_1h)}`
              }
            />
            <CompactNumberInput
              label="1H 3P Luck Diff (H−A)"
              value={req.ht_3p_luck_diff ?? 0}
              step={0.5}
              onChange={(v) => setReq((p) => ({ ...p, ht_3p_luck_diff: v }))}
              hint="3PM vs exp"
            />
            <CompactNumberInput
              label="1H Foul Trouble (H−A)"
              value={req.ht_foul_trouble_diff ?? 0}
              step={0.5}
              onChange={(v) => setReq((p) => ({ ...p, ht_foul_trouble_diff: v }))}
              hint="star PAR"
            />
          </div>

          <div className="grid grid-cols-2 gap-3 border-t border-hairline pt-3 sm:grid-cols-4">
            <CompactNumberInput
              label="1H ORB Diff"
              value={req.ht_orb_diff ?? 0}
              step={1}
              onChange={(v) => setReq((p) => ({ ...p, ht_orb_diff: v }))}
            />
            <CompactNumberInput
              label="1H FT Luck"
              value={req.ht_ft_luck_diff ?? 0}
              step={0.5}
              onChange={(v) => setReq((p) => ({ ...p, ht_ft_luck_diff: v }))}
            />
            <CompactNumberInput
              label="1H xEFG Qual"
              value={req.ht_xefg_qual_diff ?? 0}
              step={0.2}
              onChange={(v) => setReq((p) => ({ ...p, ht_xefg_qual_diff: v }))}
            />
            <div className="flex flex-col gap-1">
              <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                Q3 Opening Poss
              </span>
              <SegmentedControl<'away' | 'even' | 'home'>
                value={q3PossValue}
                onChange={(val) =>
                  setReq((p) => ({
                    ...p,
                    ht_q3_poss_home: val === 'home' ? 1 : val === 'away' ? -1 : 0,
                  }))
                }
                size="xs"
                options={[
                  { value: 'away', label: awayAbbr },
                  { value: 'even', label: '0' },
                  { value: 'home', label: homeAbbr },
                ]}
              />
            </div>
          </div>
        </div>

        {/* Halftime 2H & Full-Game Outputs */}
        <div className="flex flex-col justify-between gap-4 bg-elevated/30 p-4">
          {mutation.isError ? (
            <InlineError
              title="Halftime 2H calculation error"
              message={mutation.error instanceof Error ? mutation.error.message : undefined}
              onRetry={() => mutation.mutate(req)}
            />
          ) : out ? (
            <>
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-fg-muted">
                  <span>2H Incl. OT Projection</span>
                  {hasActive2hTier(out.tier_2h) && out.tier_2h && (
                    <DecisionTierBadge
                      decisionTier={{
                        tier: out.tier_2h,
                        label: `2H ${out.tier_2h.replace(/_/g, ' ')}`,
                      }}
                      variant="compact"
                    />
                  )}
                </div>

                <div className="mt-2.5 flex items-baseline justify-between">
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                      {awayAbbr} 2H Win%
                    </div>
                    <div className="tabular-mono text-[24px] font-semibold text-fg">
                      {fmtPct(out.win_prob_2h_away, 1)}
                    </div>
                  </div>
                  <div className="text-center">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                      2H Fair Margin
                    </div>
                    <div className="tabular-mono text-[14px] font-semibold text-fg">
                      {fmtSpread(out.fair_margin_2h_home, homeAbbr, awayAbbr)}
                    </div>
                    <div className="font-mono text-[10px] tabular-nums text-fg-muted">
                      ±{out.sigma_2h.toFixed(1)} pts
                      {isNum(out.tie_prob_2h) && out.tie_prob_2h > 0
                        ? ` · Tie ${fmtPct(out.tie_prob_2h, 1, out.tie_prob_2h > 1)}`
                        : ''}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
                      {homeAbbr} 2H Win%
                    </div>
                    <div className="tabular-mono text-[24px] font-semibold text-accent">
                      {fmtPct(out.win_prob_2h_home, 1)}
                    </div>
                  </div>
                </div>

                <ProbSplitBar
                  leftProb={out.win_prob_2h_away}
                  leftColor="var(--border-strong)"
                  rightColor="var(--accent-blue)"
                  height="md"
                  className="mt-2.5"
                />
              </div>

              {showAlert && activeAlert && (
                <LiveRegressionBadge alert={activeAlert} variant="panel" />
              )}

              {/* Halftime Full-Game Win % Box */}
              <div className="divide-y divide-hairline rounded-md border border-hairline bg-surface font-mono text-[12px] tabular-nums">
                <div className="flex items-center justify-between px-3 py-2">
                  <span className="font-sans text-[12px] text-fg-secondary">
                    Halftime Full-Game Win%
                  </span>
                  <span className="font-semibold text-fg">
                    {isNum(out.full_game_win_prob_home) ? (
                      <>
                        <span className="text-fg-secondary">
                          {awayAbbr}{' '}
                          {fmtPct(
                            out.full_game_win_prob_away ?? 1 - out.full_game_win_prob_home,
                            1,
                          )}
                        </span>
                        <span className="mx-1.5 text-fg-muted">/</span>
                        <span className="text-accent">
                          {homeAbbr} {fmtPct(out.full_game_win_prob_home, 1)}
                        </span>
                      </>
                    ) : (
                      '—'
                    )}
                  </span>
                </div>
                <div className="flex items-center justify-between px-3 py-2">
                  <span className="font-sans text-[12px] text-fg-secondary">
                    Projected Final Margin ({homeAbbr})
                  </span>
                  <span className="font-medium text-fg">
                    {isNum(out.full_game_fair_margin_home)
                      ? fmtSigned(out.full_game_fair_margin_home, 1, ' pts')
                      : fmtSigned(req.margin_1h + out.fair_margin_2h_home, 1, ' pts')}
                  </span>
                </div>
                <div className="flex items-center justify-between px-3 py-2">
                  <span className="font-sans text-[12px] text-fg-secondary">
                    2H Pick &amp; Conviction
                  </span>
                  <span className="font-medium text-fg">
                    {(out.pick_2h_team || (out.win_prob_2h_home >= 0.5 ? homeAbbr : awayAbbr)).toUpperCase()}
                    {' · '}
                    <span className={cn(hasActive2hTier(out.tier_2h) ? 'text-accent' : 'text-fg-muted')}>
                      {out.tier_2h || 'PASS'}
                    </span>
                  </span>
                </div>
              </div>
            </>
          ) : (
            <div className="py-10 text-center font-mono text-[12px] text-fg-muted">
              Computing Halftime 2H projection...
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function CompactNumberInput({
  label,
  value,
  onChange,
  step = 1,
  hint,
}: {
  label: string
  value: number
  onChange: (next: number) => void
  step?: number
  hint?: string
}) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-1">
        <label className="truncate font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
          {label}
        </label>
        {hint && <span className="font-mono text-[10px] tabular-nums text-fg-secondary">{hint}</span>}
      </div>
      <input
        type="number"
        value={Number.isFinite(value) ? value : 0}
        step={step}
        onChange={(e) => {
          const parsed = Number(e.target.value)
          onChange(Number.isFinite(parsed) ? parsed : 0)
        }}
        className="h-8 w-full rounded-md border border-hairline bg-elevated px-2.5 text-right font-mono text-[12px] tabular-nums text-fg transition-[border-color] duration-150 focus:border-accent focus:outline-none"
      />
    </div>
  )
}
