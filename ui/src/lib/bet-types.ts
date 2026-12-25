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

export interface GradedBetRecord {
  event_id?: string | null
  game_date?: string | null
  home_team?: string | null
  away_team?: string | null
  home_score?: number | null
  away_score?: number | null
  pocket: string
  pick?: string | null
  edge?: number | null
  result?: string | null
  profit_1u?: number | null
  clv_pts?: number | null
}

export interface BacktestPocketRow {
  key: string
  label: string
  scope: string
  venue: string
  bets: number
  record: string
  hit_rate_pct?: number | null
  flat_units?: number | null
  roi_pct?: number | null
  avg_clv_pts?: number | null
  status: string
}

export interface BacktestPortfolioStats {
  n_bets: number
  decided: number
  wins: number
  losses: number
  hit_rate_pct: number
  flat_units: number
  flat_roi_pct: number
  start_bankroll: number
  terminal_bankroll: number
  total_return_pct: number
  cagr_pct: number
  sharpe_ann: number
  max_dd_pct: number
  max_loss_streak: number
  monte_carlo?: {
    trials: number
    p5_terminal: number
    p50_terminal: number
    p95_terminal: number
    prob_profitable_pct: number
    p95_max_dd_pct: number
  }
}

export interface BacktestYearRow {
  season: number
  totals_open_ge4: { bets: number; roi_pct?: number | null; avg_clv_pts?: number | null }
  totals_close_ge5: { bets: number; roi_pct?: number | null }
  ml_kalshi_1pct: { bets: number; roi_pct?: number | null }
  ml_book_45pct: { bets: number; roi_pct?: number | null }
  ats_v10m_ge2: { bets: number; roi_pct?: number | null }
  ats_v10m_ge3: { bets: number; roi_pct?: number | null }
}

export interface BacktestSummaryPayload {
  generated_at?: string
  headline_pockets: BacktestPocketRow[]
  year_by_year: BacktestYearRow[]
  portfolios: Record<string, BacktestPortfolioStats>
}

export interface AutoPaperTradeRow {
  id: string
  signal_id?: string
  created_at: string
  event_id: string
  game_date: string
  home_abbr: string
  away_abbr: string
  market: string
  pocket?: string
  pick_team: string
  pick_label: string
  line: number | null
  odds_format: 'kalshi_cents' | 'american' | string
  fill_price: number
  stake_dollars: number
  model_ev_pct: number
  venue: string
  kalshi_ticker?: string | null
  bid_cents?: number | null
  ask_cents?: number | null
  spread_cents?: number | null
  fill_assumption?: string | null
  status: 'pending' | 'win' | 'loss' | 'push' | string
  pnl_dollars: number | null
  clv_value: number | null
  clv_unit: string | null
  final_score_label: string | null
}

export interface AutoPaperSummary {
  updated_at?: string
  start_bankroll: number
  current_bankroll: number
  pending_exposure: number
  available_cash: number
  realized_pnl: number
  total_staked_settled: number
  roi_pct: number | null
  total_trades: number
  wins: number
  losses: number
  pushes: number
  pending_count: number
  settled_count: number
  avg_clv_pts: number | null
  avg_clv_pp: number | null
  max_dd_pct: number
  circuit_breaker_tripped: boolean
  graduation_pct: number
  graduation_passed: boolean
}

export interface AutoPaperLedgerPayload {
  summary: AutoPaperSummary
  trades: AutoPaperTradeRow[]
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
  recent_graded_bets?: GradedBetRecord[]
  backtest_summary?: BacktestSummaryPayload | null
  auto_paper_ledger?: AutoPaperLedgerPayload | null
  guardrails?: Record<string, number>
}
