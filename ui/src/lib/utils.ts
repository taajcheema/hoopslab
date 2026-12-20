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
    drtg_diff: 'Adj. Defense Diff',
    playoff_top8_diff: 'Playoff Top-8 Rotation',
    top8_diff: 'Playoff Top-8 Rotation',
    injury_par_diff: 'Active Injury PAR',
    injury_diff: 'Active Injury PAR',
    rest_diff: 'Rest & B2B Fatigue',
    rest_travel_diff: 'Rest & Travel',
    travel_diff: 'Travel & Altitude',
    altitude_diff: 'Arena Altitude',
    last10_diff: 'Recent 10g Form',
    form_diff: 'Recent Form',
    hca: 'Home Court Advantage',
    home_court: 'Home Court Advantage',
    elo_diff: 'Elo Differential',
    star_top2_diff: 'Top-2 Star Talent',
    experience_diff: 'Playoff Experience',
    zigzag: 'Series Zig-Zag',
    pace_mismatch: 'Pace / Matchup Fit',
    efg_diff: 'Effective FG% Diff',
    tov_diff: 'Turnover Rate Diff',
    orb_diff: 'Off. Rebound Diff',
    ftr_diff: 'Free Throw Rate Diff',
  }
  if (map[key]) return map[key]
  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

export function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val))
}
