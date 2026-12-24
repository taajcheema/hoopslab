export type BetMarketType = 'TOTALS_OU' | 'MONEYLINE' | 'SPREAD_ATS' | 'LIVE_48M' | 'SECOND_HALF'

export interface BetSignal {
  signal_id: string
  event_id: string
  state: 'pre' | 'in' | 'post' | string
  status_detail: string
  start_time?: string | null
  home_team: string
  away_team: string
  home_abbr: string
  away_abbr: string
  home_color?: string
  away_color?: string
  combined_missing_par: number
  props_auto_applied?: boolean
  props_soft_scratches?: number
  props_minutes_caps?: number
  decision_tier?: string | null
  market: BetMarketType | string
  pocket: string
  action: 'BET' | 'LEAN' | string
  pick_team: string
  pick_label: string
  model_line: string
  market_line: string
  edge_value: number
  edge_display: string
  win_prob_pick: number
  ev_pct: number
  kelly_units: number
  stake_dollars: number
  timing: string
  venue_hint: string
  oot_proof: string
  rationale: string
}

export interface PassedBetGame {
  event_id: string
  state: string
  status_detail: string
  home_team: string
  away_team: string
  home_abbr: string
  away_abbr: string
  home_color?: string
  away_color?: string
  v10_prob_home: number
  v10m_spread_home: number
  dk_close_spread?: number | null
  predicted_total?: number | null
  dk_over_under?: number | null
  combined_missing_par: number
  decision_tier?: string | null
  has_lean?: boolean
  skip_reasons: string[]
}

export interface BettingLedgerSummary {
  combined?: {
    decided_bets: number
    profit_units_1u: number
    roi_pct?: number | null
    avg_clv_pts?: number | null
  }
  [key: string]: unknown
}

export interface BetCardResponse {
  season: number
  date: string
  as_of_date: string
  apply_props_oracle: boolean
  bankroll: number
  kelly_fraction: number
  slate_games_count: number
  bets_count: number
  leans_count: number
  passed_count: number
  avg_bet_ev_pct: number
  total_recommended_units: number
  total_recommended_dollars: number
  bets: BetSignal[]
  leans: BetSignal[]
  passed_games: PassedBetGame[]
  ledger_summary?: BettingLedgerSummary | null
  guardrails?: Record<string, number>
}
