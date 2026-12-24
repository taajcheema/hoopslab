export type ModeType = 'regseason' | 'playoffs'
export type ConferenceType = 'East' | 'West'
export type InjuryStatus = 'Active' | 'Probable' | 'Questionable' | 'Doubtful' | 'Out'
export type SteamSeverity = 'none' | 'watch' | 'high' | 'critical'

export interface PlayerImpactRow {
  player_id: string
  name: string
  team_id: string
  position?: string | null
  mpg: number
  gp: number
  bpm_pit: number
  par_pts: number
  injury_status: InjuryStatus
  injury_note?: string | null
}

export interface TeamRankingRow {
  rank: number
  team_id: string
  name: string
  short: string
  abbr: string
  conf: ConferenceType
  div: string
  color: string
  wins: number
  losses: number
  conf_rank: number
  adj_ortg: number
  adj_drtg: number
  adj_net: number
  pace: number
  playoff_top8_net: number
  active_par: number
  missing_par: number
  last10_net: number
  champ_pct?: number | null
  kalshi_champ_pct?: number | null
}

export interface RankingsResponse {
  season: number
  as_of_date: string
  updated_at: string
  model_version: string
  rankings: TeamRankingRow[]
}

export interface SteamSignal {
  has_alert: boolean
  severity: SteamSeverity
  market_home_prob?: number | null
  opening_home_prob?: number | null
  delta_pp?: number | null
  snapshots_count: number
  ticker?: string | null
  updated_at?: string | null
}

export interface DecisionTier {
  tier:
    | 'ULTRA_90'
    | 'LOCK_85'
    | 'TRUST_80'
    | 'STRONG_74'
    | 'LEAN_66'
    | 'PASS'
    | 'elite_lock_90'
    | 'lock_85'
    | 'high_conviction_80'
    | string
  label: string
  pick_team?: string
  pick_side?: string
  confidence?: number
  win_prob_pick?: number
  expected_oot_acc_pct?: number
  track?: 'fundamental' | 'pure_fundamental' | 'market_aware' | 'playoff_series' | string
  tree_prob?: number | null
  tree_p_correct?: number | null
  trap_flags?: string[]
  downgrade_reasons?: string[]
  guards?: Record<string, boolean>
  sigma_i?: number | null
  sigma_ratio?: number | null
  volatility_label?: string | null
  leaf_id?: number | null
  rule_path?: string | null
  agreement?: string
  description?: string
}

export interface FourFactorsMov {
  home_ff_skill_mov: number
  away_ff_skill_mov: number
  ff_skill_mov_diff: number
  home_non_gt_ortg: number
  away_non_gt_ortg: number
  home_luck_resid: number
  away_luck_resid: number
  thesis_weights_pct: {
    efg: number
    tov: number
    orb: number
    ftf: number
  }
  home_factors?: Record<string, number> | null
  away_factors?: Record<string, number> | null
}

export interface DarkoReplacement {
  home_team_repl_bpm: number
  away_team_repl_bpm: number
  home_repl_savings_pts: number
  away_repl_savings_pts: number
  repl_savings_diff: number
  b2b_q_prob_home: number
  b2b_q_prob_away: number
}

export interface PeriodPrediction {
  win_prob_home: number
  win_prob_away: number
  fair_margin_home: number
  sigma_margin: number
  tie_prob_est?: number | null
  tier?: string | null
  pick_team?: string | null
  model_version?: string | null
}

export interface V8Context {
  clinched_seed_lock_diff?: number | null
  playin_cutline_urgency_diff?: number | null
  both_meaningless_net_diff?: number | null
  home_churn_drtg?: number | null
  away_churn_drtg?: number | null
  departed_darko_70d_diff?: number | null
  west_to_east_tz_jetlag?: number | null
  shock_gate_weight?: number | null
  nov_jan_ev_flag?: boolean | null
}

export interface TotalsPrediction {
  predicted_total: number
  sigma_total: number
  market_ou?: number | null
  open_ou?: number | null
  dk_over_under?: number | null
  market_hybrid_total?: number | null
  over_prob?: number | null
  under_prob?: number | null
  edge_vs_market?: number | null
  ou_pick?: 'OVER' | 'UNDER' | 'PASS' | string | null
  ou_tier?: string | null
  ref_crew_fta_resid?: number | null
  model_version?: string | null
}

export interface QsqProfile {
  home_qsq_off_pps?: number | null
  away_qsq_off_pps?: number | null
  home_qsq_def_pps?: number | null
  away_qsq_def_pps?: number | null
  home_qsq_net?: number | null
  away_qsq_net?: number | null
  qsq_rim_collision?: number | null
  home_return_circadian_net?: number | null
  source?: string | null
}

export interface PropsOracleSoftScratch {
  event_id?: string
  matchup?: string
  team_id?: string
  player_id?: string
  name: string
  injury_status?: string
  season_mpg?: number | null
  par_pts?: number | null
  team_posted_pts_props?: number | null
  suggested_miss_prob?: number | null
  soft_scratch_par_delta?: number | null
}

export interface PropsOracleMinutesRestriction {
  event_id?: string
  matchup?: string
  team_id?: string
  player_id?: string
  name: string
  injury_status?: string
  season_mpg?: number | null
  implied_minutes?: number | null
  minutes_ratio?: number | null
  prop_pts?: number | null
  prop_pra?: number | null
  par_pts?: number | null
  minutes_par_delta?: number | null
}

export interface PropsOracleUsageBump {
  event_id?: string
  matchup?: string
  team_id?: string
  player_id?: string
  name: string
  injury_status?: string
  season_mpg?: number | null
  implied_minutes?: number | null
  minutes_ratio?: number | null
  prop_pts?: number | null
  prop_pra?: number | null
  par_pts?: number | null
}

export interface PropsOracle {
  available?: boolean
  props_count?: number | null
  props_par_adjustment_pts?: number | null
  props_implied_total_signal?: number | null
  soft_scratches?: PropsOracleSoftScratch[]
  minutes_restrictions?: PropsOracleMinutesRestriction[]
  usage_bumps?: PropsOracleUsageBump[]
}

export interface SecondHalfRequest {
  home_team: string
  away_team: string
  margin_1h: number
  neutral?: boolean
  home_rest_days?: number | null
  away_rest_days?: number | null
  home_b2b?: boolean | null
  away_b2b?: boolean | null
  home_out_players?: string[]
  away_out_players?: string[]
  is_national_tv?: boolean
  ht_3p_luck_diff?: number
  ht_xefg_qual_diff?: number
  ht_orb_diff?: number
  ht_q3_poss_home?: number
  ht_ft_luck_diff?: number
  ht_foul_trouble_diff?: number
  ht_total_pts_pace?: number
}

export interface SecondHalfResponse {
  home_team?: string
  away_team?: string
  neutral?: boolean
  win_prob_2h_home: number
  win_prob_2h_away: number
  fair_margin_2h_home: number
  sigma_2h: number
  tie_prob_2h?: number | null
  tier_2h?: string | null
  pick_2h_team?: string | null
  full_game_win_prob_home?: number | null
  full_game_win_prob_away?: number | null
  full_game_fair_margin_home?: number | null
  model_version?: string | null
  regression_alert?: LiveRegressionAlert | null
}

export type LiveRegressionAlertTier =
  | 'REGRESSION_BUY'
  | 'STRONG_LIVE_EDGE'
  | 'WATCH'
  | 'NONE'

export interface LiveRegressionAlert {
  tier: LiveRegressionAlertTier | string
  label?: string | null
  edge_side?: 'home' | 'away' | string | null
  edge_team?: string | null
  edge_pp?: number | null
  is_trailing_fav?: boolean | null
  opp_hot_shooting?: boolean | null
  reason?: string | null
  expected_oot_edge_pp?: number | null
}

export interface PredictionRequest {
  home_team: string
  away_team: string
  mode?: ModeType
  model_version?: string
  neutral?: boolean
  is_national_tv?: boolean
  home_rest_days?: number | null
  away_rest_days?: number | null
  home_b2b?: boolean | null
  away_b2b?: boolean | null
  home_out_players?: string[]
  away_out_players?: string[]
  series_home_wins?: number
  series_away_wins?: number
  apply_props_oracle?: boolean
}

export interface PredictionResponse {
  home_team: string
  away_team: string
  mode: ModeType
  neutral: boolean
  model_version: string
  win_prob_home: number
  win_prob_away: number
  fair_spread_home: number
  sigma_margin: number
  sigma_band_68?: [number, number] | number[] | null
  sigma_ratio?: number | null
  injury_adj_pts: number
  rest_travel_adj_pts: number
  hca_pts: number
  feature_contributions: Record<string, number>
  home_injuries: PlayerImpactRow[]
  away_injuries: PlayerImpactRow[]
  steam?: SteamSignal | null
  decision_tier?: DecisionTier | null
  four_factors_mov?: FourFactorsMov | null
  darko_replacement?: DarkoReplacement | null
  first_half?: PeriodPrediction | null
  first_quarter?: PeriodPrediction | null
  v8_context?: V8Context | null
  totals?: TotalsPrediction | null
  qsq_profile?: QsqProfile | null
  props_oracle?: PropsOracle | null
}

export interface SlateGameRow {
  game_id?: string
  game_date?: string
  state?: 'pre' | 'in' | 'post'
  status_detail?: string
  start_time?: string | null
  home_team: string
  away_team: string
  home_abbr?: string
  away_abbr?: string
  home_name?: string
  away_name?: string
  home_color?: string
  away_color?: string
  win_prob_home: number
  win_prob_away: number
  fair_spread_home: number
  sigma_margin?: number | null
  home_b2b?: boolean
  away_b2b?: boolean
  home_rest_days?: number | null
  away_rest_days?: number | null
  is_national_tv?: boolean
  dk_open_spread?: number | null
  dk_close_spread?: number | null
  dk_implied_home_prob?: number | null
  pretip_locked?: boolean
  officials?: string[]
  confirmed_starters_home?: string[]
  confirmed_starters_away?: string[]
  home_out_count?: number
  away_out_count?: number
  injury_adj_pts?: number
  steam?: SteamSignal | null
  decision_tier?: DecisionTier | null
  model_version?: string
  first_half_prob_home?: number | null
  first_half_margin_home?: number | null
  first_half_tier?: string | null
  first_quarter_prob_home?: number | null
  first_quarter_margin_home?: number | null
  first_half?: PeriodPrediction | null
  first_quarter?: PeriodPrediction | null
  predicted_total?: number | null
  dk_over_under?: number | null
  ou_pick?: string | null
  ou_edge_pts?: number | null
  props_soft_scratch_count?: number | null
  props_restriction_count?: number | null
  props_par_adj_pts?: number | null
  totals?: TotalsPrediction | null
  props_oracle?: PropsOracle | null
  bet_action?: string | null
  bet_market?: string | null
  bet_pick_label?: string | null
  bet_ev_pct?: number | null
}

export type {
  BetCardResponse,
  BetMarketType,
  BetSignal,
  BettingLedgerSummary,
  PassedBetGame,
} from './bet-types'

export interface SlateResponse {
  as_of_date?: string
  games: SlateGameRow[]
}

export interface SeriesPredictRequest {
  higher_seed: string
  lower_seed: string
  higher_wins?: number
  lower_wins?: number
  higher_out_players?: string[]
  lower_out_players?: string[]
  use_zigzag?: boolean
  model_version?: string
}

export interface SeriesGameSlot {
  game_num: number
  host: 'higher' | 'lower'
  home_team: string
  away_team: string
  prob_higher: number
  fair_spread_higher: number
}

export interface SeriesPredictResponse {
  higher_seed: string
  lower_seed: string
  higher_wins: number
  lower_wins: number
  series_win_prob_higher: number
  series_win_prob_lower: number
  expected_games: number
  length_probs: Record<string, number>
  games: SeriesGameSlot[]
  model_version: string
  decision_tier?: DecisionTier | null
  regression_alert?: LiveRegressionAlert | null
  second_half?: SecondHalfResponse | null
}

export interface PlayoffTeamOdds {
  team_id: string
  name: string
  abbr: string
  conf: ConferenceType
  color: string
  current_wins: number
  current_losses: number
  proj_wins: number
  proj_losses: number
  avg_seed: number
  make_playin_pct: number
  make_playoffs_pct: number
  top4_pct: number
  conf_semis_pct: number
  conf_finals_pct: number
  finals_pct: number
  champ_pct: number
  kalshi_champ_pct?: number | null
  champ_edge_pp?: number | null
}

export interface BracketSlot {
  slot?: string
  label?: string
  high_seed?: number
  low_seed?: number
  high_team?: string
  low_team?: string
  high_abbr?: string
  low_abbr?: string
  high_name?: string
  low_name?: string
  high_win_prob?: number
  prob_high?: number
  expected_games?: number
}

export interface PlayoffSimResponse {
  season: number
  as_of_date: string
  n_sims: number
  seed: number
  model_version: string
  team_odds: PlayoffTeamOdds[]
  projected_playin: Record<string, Record<string, unknown>[]>
  projected_r1: Record<string, Record<string, unknown>[]>
}

export interface LiveCalculateRequest {
  pregame_spread_home: number
  score_diff_home: number
  period: number
  seconds_left_in_period: number
  pace_sum?: number
  live_3p_pct_home?: number | null
  live_3pa_home?: number
  pre_3p_pct_home?: number
  live_3p_pct_away?: number | null
  live_3pa_away?: number
  pre_3p_pct_away?: number
  live_orb_diff?: number
  live_tov_diff?: number
  live_fta_diff?: number
  home_foul_trouble_par?: number
  away_foul_trouble_par?: number
  home_in_bonus?: boolean
  away_in_bonus?: boolean
  oncourt_bpm_vs_exp?: number
  live_xefg_qual_diff?: number
  run_4m_diff?: number
  live_fga_home?: number
  live_fga_away?: number
  home_xefg_luck?: number
  away_xefg_luck?: number
  home_abbr?: string | null
  away_abbr?: string | null
  model_version?: string
}

export interface LiveProbOutput {
  win_prob_home: number
  win_prob_away: number
  brownian_win_prob: number
  expected_final_margin: number
  sigma_remaining: number
  tau: number
  seconds_remaining: number
  shooting_regression_pts: number
  repeatable_edge_pts: number
  foul_trouble_pts: number
  live_signal: string
  model_tag: string
  regression_alert?: LiveRegressionAlert | null
}

export interface LiveTeamSnapshot {
  team_id?: string
  abbr?: string
  name?: string
  short?: string
  color?: string
  score?: number
  record?: string
  fg3m?: number
  fg3a?: number
  fg3_pct?: number
  fgm?: number
  fga?: number
  ftm?: number
  fta?: number
  orb?: number
  reb?: number
  tov?: number
  fouls?: number
  in_bonus?: boolean
  foul_trouble_par?: number
  leaders?: Array<{ name?: string; stat?: string; pts?: number; fouls?: number }>
  [key: string]: unknown
}

export interface LiveGameRow {
  event_id: string
  state: 'pre' | 'in' | 'post'
  status_detail: string
  period: number
  display_clock: string
  start_time?: string | null
  home: LiveTeamSnapshot
  away: LiveTeamSnapshot
  pregame_spread_home: number
  pregame_prob_home: number
  live: LiveProbOutput
  steam?: SteamSignal | null
  pretip_locked?: boolean
  pretip_source?: string | null
  dk_open_spread?: number | null
  dk_close_spread?: number | null
  decision_tier?: DecisionTier | null
  regression_alert?: LiveRegressionAlert | null
  second_half?: SecondHalfResponse | null
}

export interface LiveGamesResponse {
  updated_at?: string
  source?: string
  games: LiveGameRow[]
}

export interface ScorecardRow {
  key: string
  label: string
  is_benchmark: boolean
  n_games: number
  accuracy_pct: number
  log_loss: number
  brier: number
  delta_ll_vs_bench?: number | null
}

export interface LivePretipModelStats {
  n_games: number
  su_wins: number
  su_losses: number
  su_accuracy_pct?: number | null
  ats_wins?: number
  ats_losses?: number
  ats_pushes?: number
  ats_win_pct?: number | null
  log_loss?: number | null
  brier?: number | null
  margin_mae?: number | null
}

export interface LivePretipTierBucket {
  n_games: number
  wins: number
  losses: number
  accuracy_pct?: number | null
}

export interface LivePretipSummary {
  schema_version?: number
  season?: number
  updated_at?: string
  n_games_graded: number
  dates_covered?: string[]
  models?: Record<string, LivePretipModelStats>
  decision_tiers?: Record<
    string,
    {
      exclusive?: Record<string, LivePretipTierBucket>
      cumulative?: Record<string, LivePretipTierBucket>
    }
  >
}

export interface LivePretipGradeModelEntry {
  win_prob_home?: number | null
  fair_spread_home?: number | null
  su_pick?: string | null
  su_correct?: boolean | null
  log_loss?: number | null
  brier?: number | null
  margin_abs_error?: number | null
  ats_pick?: string | null
  ats_result?: string | null
}

export interface LivePretipGradeTierEntry {
  tier?: string
  pick_side?: string
  pick_team?: string
  confidence?: number | null
  correct?: boolean | null
}

export interface LivePretipGradeRow {
  event_id: string
  season?: number
  game_date: string
  home_team: string
  away_team: string
  home_abbr?: string
  away_abbr?: string
  home_score: number
  away_score: number
  actual_margin_home?: number
  actual_home_win?: number
  dk_close_spread?: number | null
  pretip_locked?: boolean
  frozen_at?: string | null
  graded_at?: string | null
  models?: Record<string, LivePretipGradeModelEntry | null | undefined>
  decision_tiers?: Record<string, LivePretipGradeTierEntry | null | undefined>
}

export interface ScorecardResponse {
  status: string
  as_of_date: string
  integrity: Record<string, boolean>
  regseason_holdout_2026: ScorecardRow[]
  playoffs_holdout_2026: ScorecardRow[]
  playoffs_pooled: ScorecardRow[]
  forward_2027_oos: ScorecardRow[]
  live_48m_holdout_2026: ScorecardRow[]
  live_pretip_summary?: LivePretipSummary | null
  recent_pretip_grades?: LivePretipGradeRow[] | null
  latest_pretip_slate?: Record<string, unknown> | null
}

export interface TeamScheduleGame {
  game_id?: string
  game_date: string
  opponent: string
  opponent_abbr?: string
  opponent_name?: string
  is_home: boolean
  completed?: boolean
  team_score?: number | null
  opp_score?: number | null
  win_prob?: number | null
}

export interface TeamDetailResponse {
  team: TeamRankingRow
  arena?: string | null
  city?: string | null
  elev_ft?: number | null
  roster: PlayerImpactRow[]
  injuries: PlayerImpactRow[]
  schedule: TeamScheduleGame[]
  playoff_odds?: PlayoffTeamOdds | null
}

export interface LiveGameDetailResponse {
  updated_at?: string
  game: LiveGameRow
  home_box: Array<Record<string, unknown>>
  away_box: Array<Record<string, unknown>>
  foul_trouble_par: Record<string, number>
}

export * from './arena-types'
