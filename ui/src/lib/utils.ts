import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function fmtPct(probOrPct: number | null | undefined, digits = 1, isAlreadyPct = false): string {
  if (probOrPct === null || probOrPct === undefined || Number.isNaN(probOrPct)) return '—'
  const val = isAlreadyPct ? probOrPct : probOrPct * 100
  return `${val.toFixed(digits)}%`
}

export function fmtSigned(val: number | null | undefined, digits = 1, suffix = ''): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  const rounded = Number(val.toFixed(digits))
  const sign = rounded > 0 ? '+' : ''
  return `${sign}${rounded.toFixed(digits)}${suffix}`
}

export function fmtSpread(homeFairMargin: number | null | undefined, homeAbbr?: string, awayAbbr?: string): string {
  if (homeFairMargin === null || homeFairMargin === undefined || Number.isNaN(homeFairMargin)) return '—'
  if (Math.abs(homeFairMargin) < 0.05) return 'PK'
  if (homeAbbr && awayAbbr) {
    if (homeFairMargin > 0) return `${homeAbbr} -${homeFairMargin.toFixed(1)}`
    return `${awayAbbr} -${Math.abs(homeFairMargin).toFixed(1)}`
  }
  const line = -homeFairMargin
  return `${line > 0 ? '+' : ''}${line.toFixed(1)}`
}

export function fmtNum(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return val.toFixed(digits)
}

export function fmtLogLoss(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return val.toFixed(4)
}

export function fmtClockFromSeconds(seconds: number): string {
  const clamped = Math.max(0, Math.round(seconds))
  const mins = Math.floor(clamped / 60)
  const secs = clamped % 60
  return `${mins}:${secs.toString().padStart(2, '0')}`
}

export function fmtPeriodLabel(period: number): string {
  if (period <= 4) return `Q${period}`
  const ot = period - 4
  return ot === 1 ? 'OT' : `${ot}OT`
}

export function fmtFeatureLabel(key: string): string {
  const map: Record<string, string> = {
    net_diff: 'Adj. Net Rating Diff',
    adj_net_diff: 'Adj. Net Rating Diff',
    ortg_diff: 'Adj. Offense Diff',
    adj_ortg_diff: 'Adj. Offense Diff',
    drtg_diff: 'Adj. Defense Diff',
    adj_zreg_drtg_diff: 'Zone-Reg. Defense Diff',
    def_3opp_luck_slow: 'Opp. 3P% Luck (Slow)',
    def_zreg_luck_diff: 'Shot-Zone Defense Luck',
    def_mid_luck_diff: 'Midrange Defense Luck',
    fast_drtg_3opp_delta: 'Recent 3P-Adj Defense',
    fast_def_3luck_delta: 'Recent 3P Luck Delta',
    win_pct_diff: 'Win % Diff',
    playoff_top8_diff: 'Playoff Top-8 Rotation',
    top8_diff: 'Playoff Top-8 Rotation',
    active_par_diff: 'Active Roster PAR',
    roster_par_net_diff: 'Full Roster PAR Net',
    injury_par_diff: 'Active Injury PAR',
    injury_adj_pts: 'Active Injury PAR',
    injury_diff: 'Active Injury PAR',
    lineup_med_diff: 'Median Lineup PAR',
    lineup_upgrade_diff: 'Lineup Upgrade vs Season',
    top2_par_diff: 'Top-2 Star PAR',
    top3_par_diff: 'Top-3 Star PAR',
    best_par_diff: 'Best Player PAR',
    stint_lineup_orapm_diff: '5v5 Stint ORAPM Diff',
    stint_rapm_upgrade_diff: 'Stint RAPM Upgrade',
    stint_top2_rapm_diff: 'Top-2 Stint RAPM',
    stint_top7_rapm_diff: 'Playoff Top-7 Stint RAPM',
    prior_cont_played_diff: 'Roster Continuity',
    cont_early_prior_diff: 'Early-Season Continuity Prior',
    three_vol_collision_diff: '3PA Volume Collision',
    rim_collision_ctr_diff: 'Rim Frequency Collision',
    zone_val_collision_diff: 'Spatial Zone Collision',
    trans_net_pts_rate_diff: 'Transition Net Rate',
    halfcourt_drtg_3adj_diff: 'Half-Court 3P-Adj Defense',
    dn_vol_diff: 'Defense/Offense Volatility',
    rest_bounceback_par_diff: 'Star Rest Bounceback',
    multi_star_nl_conf_diff: 'Multi-Star Non-Linear Loss',
    b2b_diff: 'Back-to-Back Fatigue',
    b2b_ot_fatigue_diff: 'B2B + OT Fatigue',
    b2b_star_rest_diff: 'B2B Star Rest Risk',
    b2b_adj_missing_par_diff: 'B2B Missing PAR',
    return_rust_diff: 'Injury Return Rust',
    nat_tv_hca: 'National TV Home Edge',
    tank_diff: 'Late-Season Tank Signal',
    early_prior_net_diff: 'Early-Season Prior Net',
    rest_diff: 'Rest & B2B Fatigue',
    rest_travel_diff: 'Rest & Travel',
    travel_diff: 'Travel & Altitude',
    altitude_diff: 'Arena Altitude',
    altitude_shock: 'Altitude Shock',
    last10_diff: 'Recent 10g Form',
    last10_net_diff: 'Recent 10g Net Form',
    form_diff: 'Recent Form',
    hca: 'Home Court Advantage',
    home_court: 'Home Court Advantage',
    is_home: 'Home Court Advantage',
    elo_diff: 'Elo Differential',
    star_top2_diff: 'Top-2 Star Talent',
    experience_diff: 'Playoff Experience',
    zigzag: 'Series Zig-Zag',
    prev_winner_home: 'Series Zig-Zag',
    prior_round_games_g12_diff: 'Prior-Round Fatigue (G1–2)',
    pace_mismatch: 'Pace / Matchup Fit',
    pace_diff: 'Pace Differential',
    efg_diff: 'Effective FG% Diff',
    tov_diff: 'Turnover Rate Diff',
    orb_diff: 'Off. Rebound Diff',
    ftr_diff: 'Free Throw Rate Diff',
    non_gt_adj_ortg_diff: 'Non-GT Adj. ORtg Diff',
    roster_true_ft_skill_diff: 'Roster True FT% Skill',
    repl_savings_shrunk_damped_diff: 'DARKO Bench Repl. Savings',
    team_repl_o_diff: 'DARKO Team Repl. Offense',
    darko_lineup_upgrade_diff: 'DARKO 240m Lineup Upgrade',
    orb_collision_diff: 'ORB Collision Edge',
    ftf_collision_diff: 'FT Rate Collision Edge',
    adj_xnet_diff: 'Spatial Adj. xNet Diff',
    series_prev_3p_lg_luck_diff: 'Series Prev-Game 3P Luck',
    ms_top7_orapm_diff: 'Multi-Season Top-7 O-RAPM',
    clinched_seed_lock_diff: 'Clinched Seed-Lock Diff',
    playin_cutline_urgency_diff: 'Play-In Cutline Urgency',
    both_meaningless_net_diff: 'Both-Meaningless Net Diff',
    churn_adj_drtg_diff: 'Trade-Churn Adj. Defense',
    departed_darko_70d_diff: 'Departed DARKO (70d)',
    west_to_east_tz_jetlag: 'West→East TZ Jetlag',
    shock_gate_weight: 'Shock-Gate Blend Weight',
    qsq_rim_collision_ctr_diff: '2nd-Gen qSQ Rim Collision',
    qsq_ng_zreg_drtg_diff: 'qSQ Non-GT Zone-Reg Def',
    home_return_circadian_net: 'Home Return Circadian Net',
    churn_adj_net_diff: 'Trade-Churn Adj. Net Diff',
    trade_x_darko_gap_diff: 'Trade × DARKO Gap',
    qsq_trans_net_diff: 'qSQ Transition Net Diff',
    series_prev_qsq_3p_luck_fb_diff: 'Series Prev qSQ 3P Luck',
    ref_crew_fta_resid: 'Ref Crew FTA Whistle Resid',
  }
  if (map[key]) return map[key]
  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

export function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val))
}

export function fmtSigmaRegime(
  sigmaMargin?: number | null,
  sigmaRatio?: number | null,
): { label: string; tone: 'low' | 'normal' | 'high' } {
  const ratio =
    typeof sigmaRatio === 'number' && !Number.isNaN(sigmaRatio)
      ? sigmaRatio
      : typeof sigmaMargin === 'number' && !Number.isNaN(sigmaMargin)
        ? sigmaMargin / 13.52
        : 1.0
  if (ratio <= 0.965) return { label: 'Low Volatility', tone: 'low' }
  if (ratio >= 1.035) return { label: 'High Volatility', tone: 'high' }
  return { label: 'Normal Volatility', tone: 'normal' }
}

function fmtHomeVegasLine(homeMargin: number): string {
  if (Math.abs(homeMargin) < 0.05) return 'PK'
  const line = -homeMargin
  return `${line > 0 ? '+' : ''}${line.toFixed(1)}`
}

export function fmtDkLineMove(
  openHomeMargin?: number | null,
  closeHomeMargin?: number | null,
  homeAbbr?: string,
  awayAbbr?: string,
): { text: string; moved: boolean; deltaPts: number | null } | null {
  const hasOpen = typeof openHomeMargin === 'number' && !Number.isNaN(openHomeMargin)
  const hasClose = typeof closeHomeMargin === 'number' && !Number.isNaN(closeHomeMargin)
  if (!hasOpen && !hasClose) return null
  if (hasOpen && hasClose) {
    const delta = closeHomeMargin - openHomeMargin
    if (Math.abs(delta) >= 0.25) {
      const prefix = homeAbbr ? `${homeAbbr} ` : ''
      return {
        text: `${prefix}${fmtHomeVegasLine(openHomeMargin)} → ${fmtHomeVegasLine(closeHomeMargin)}`,
        moved: true,
        deltaPts: delta,
      }
    }
    return {
      text: fmtSpread(closeHomeMargin, homeAbbr, awayAbbr),
      moved: false,
      deltaPts: 0,
    }
  }
  const single = (hasClose ? closeHomeMargin : openHomeMargin) as number
  return {
    text: fmtSpread(single, homeAbbr, awayAbbr),
    moved: false,
    deltaPts: null,
  }
}

export function fmtRestTag(restDays?: number | null, isB2b?: boolean): string | null {
  if (isB2b || restDays === 0) return 'B2B'
  if (typeof restDays === 'number' && !Number.isNaN(restDays)) {
    return restDays >= 3 ? '3d+' : `${restDays}d`
  }
  return null
}
