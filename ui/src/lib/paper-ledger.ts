export type PaperOddsFormat = 'kalshi_cents' | 'american'
export type PaperBetStatus = 'pending' | 'win' | 'loss' | 'push'

export interface PaperBetEntry {
  id: string
  created_at: string
  event_id: string
  game_date: string
  home_abbr: string
  away_abbr: string
  market: string
  pick_team: string
  pick_label: string
  line: number | null
  odds_format: PaperOddsFormat
  fill_price: number
  stake_dollars: number
  model_ev_pct: number
  venue: string
  status: PaperBetStatus
  pnl_dollars: number | null
  clv_value: number | null
  clv_unit: string | null
  final_score_label: string | null
}

export interface PaperLedgerState {
  start_bankroll: number
  bets: PaperBetEntry[]
}

export interface PaperLedgerStats {
  startBankroll: number
  currentBankroll: number
  pendingExposure: number
  availableCash: number
  realizedPnl: number
  totalStakedSettled: number
  roiPct: number | null
  wins: number
  losses: number
  pushes: number
  pendingCount: number
  settledCount: number
  avgClvPts: number | null
  avgClvPp: number | null
  maxDdPct: number
  circuitBreakerTripped: boolean
  graduationPct: number
  graduationPassed: boolean
}

const STORAGE_KEY = 'hoopslab_paper_ledger_v1'
export const DEFAULT_PAPER_BANKROLL = 1000

export function loadPaperLedger(): PaperLedgerState {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return { start_bankroll: DEFAULT_PAPER_BANKROLL, bets: [] }
    const parsed = JSON.parse(raw) as Partial<PaperLedgerState>
    return {
      start_bankroll:
        typeof parsed.start_bankroll === 'number' && parsed.start_bankroll >= 10
          ? parsed.start_bankroll
          : DEFAULT_PAPER_BANKROLL,
      bets: Array.isArray(parsed.bets) ? parsed.bets : [],
    }
  } catch {
    return { start_bankroll: DEFAULT_PAPER_BANKROLL, bets: [] }
  }
}

export function savePaperLedger(state: PaperLedgerState): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // ignore storage quota errors
  }
}

export function computePaperStats(state: PaperLedgerState): PaperLedgerStats {
  const start = state.start_bankroll || DEFAULT_PAPER_BANKROLL
  let wins = 0
  let losses = 0
  let pushes = 0
  let pendingCount = 0
  let pendingExposure = 0
  let realizedPnl = 0
  let totalStakedSettled = 0
  const clvPts: number[] = []
  const clvPp: number[] = []

  // Chronological drawdown calculation
  const chronological = [...state.bets].sort((a, b) =>
    a.created_at.localeCompare(b.created_at),
  )
  let eq = start
  let peak = start
  let maxDd = 0

  for (const b of chronological) {
    if (b.status === 'pending') {
      pendingCount += 1
      pendingExposure += b.stake_dollars
      continue
    }
    const pnl = b.pnl_dollars ?? 0
    realizedPnl += pnl
    eq += pnl
    if (eq > peak) peak = eq
    const dd = peak > 0 ? ((peak - eq) / peak) * 100 : 0
    if (dd > maxDd) maxDd = dd

    if (b.status === 'win') {
      wins += 1
      totalStakedSettled += b.stake_dollars
    } else if (b.status === 'loss') {
      losses += 1
      totalStakedSettled += b.stake_dollars
    } else if (b.status === 'push') {
      pushes += 1
    }

    if (typeof b.clv_value === 'number' && Number.isFinite(b.clv_value)) {
      if (b.clv_unit === 'pp') clvPp.push(b.clv_value)
      else clvPts.push(b.clv_value)
    }
  }

  const settledCount = wins + losses
  const currentBankroll = Math.round((start + realizedPnl) * 100) / 100
  const roiPct =
    totalStakedSettled > 0 ? Math.round((realizedPnl / totalStakedSettled) * 1000) / 10 : null
  const avgClvPts =
    clvPts.length > 0
      ? Math.round((clvPts.reduce((s, v) => s + v, 0) / clvPts.length) * 100) / 100
      : null
  const avgClvPp =
    clvPp.length > 0
      ? Math.round((clvPp.reduce((s, v) => s + v, 0) / clvPp.length) * 100) / 100
      : null

  const drawdownFromStart = start > 0 ? ((start - currentBankroll) / start) * 100 : 0
  const circuitBreakerTripped = drawdownFromStart >= 20
  const graduationPct = Math.min(100, Math.round((settledCount / 50) * 100))
  const clvPositive =
    (avgClvPts !== null && avgClvPts > 0) || (avgClvPp !== null && avgClvPp > 0)
  const graduationPassed =
    settledCount >= 50 && (roiPct ?? -1) > 0 && clvPositive && !circuitBreakerTripped

  return {
    startBankroll: start,
    currentBankroll,
    pendingExposure: Math.round(pendingExposure * 100) / 100,
    availableCash: Math.round(Math.max(0, currentBankroll - pendingExposure) * 100) / 100,
    realizedPnl: Math.round(realizedPnl * 100) / 100,
    totalStakedSettled: Math.round(totalStakedSettled * 100) / 100,
    roiPct,
    wins,
    losses,
    pushes,
    pendingCount,
    settledCount,
    avgClvPts,
    avgClvPp,
    maxDdPct: Math.round(maxDd * 10) / 10,
    circuitBreakerTripped,
    graduationPct,
    graduationPassed,
  }
}

export function inferDefaultFill(
  market: string,
  pickLabel: string,
  venueHint: string,
): { oddsFormat: PaperOddsFormat; fillPrice: number; line: number | null; venue: string } {
  const m = market.toUpperCase()
  const centsMatch = pickLabel.match(/(\d{1,2})c\b/i)
  if (centsMatch) {
    return {
      oddsFormat: 'kalshi_cents',
      fillPrice: Number(centsMatch[1]),
      line: null,
      venue: 'Kalshi Limit',
    }
  }
  if (m === 'MONEYLINE' || m === 'LIVE_48M') {
    const mlMatch = pickLabel.match(/([+-]\d{3,4})/)
    if (mlMatch) {
      const ml = Number(mlMatch[1])
      if (venueHint.toLowerCase().includes('kalshi')) {
        const imp = ml > 0 ? 100 / (ml + 100) : Math.abs(ml) / (Math.abs(ml) + 100)
        return {
          oddsFormat: 'kalshi_cents',
          fillPrice: Math.max(2, Math.min(98, Math.round(imp * 100))),
          line: null,
          venue: 'Kalshi Limit',
        }
      }
      return { oddsFormat: 'american', fillPrice: ml, line: null, venue: venueHint || 'DK ML' }
    }
    return { oddsFormat: 'kalshi_cents', fillPrice: 40, line: null, venue: 'Kalshi Limit' }
  }
  const numMatch = pickLabel.match(/([+-]?\d+(?:\.\d+)?)/)
  const line = numMatch ? Number(numMatch[1]) : null
  return { oddsFormat: 'american', fillPrice: -110, line, venue: venueHint || 'DK -110' }
}
