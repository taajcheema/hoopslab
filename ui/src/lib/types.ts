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
  agreement?: string
  description?: string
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
  injury_adj_pts: number
  rest_travel_adj_pts: number
  hca_pts: number
  feature_contributions: Record<string, number>
  home_injuries: PlayerImpactRow[]
  away_injuries: PlayerImpactRow[]
  steam?: SteamSignal | null
  decision_tier?: DecisionTier | null
}

export interface SlateGameRow {
  game_id?: string
  game_date?: string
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
  home_b2b?: boolean
  away_b2b?: boolean
  home_out_count?: number
  away_out_count?: number
  injury_adj_pts?: number
  steam?: SteamSignal | null
  decision_tier?: DecisionTier | null
  model_version?: string
}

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

export interface ScorecardResponse {
  status: string
  as_of_date: string
  integrity: Record<string, boolean>
  regseason_holdout_2026: ScorecardRow[]
  playoffs_holdout_2026: ScorecardRow[]
  playoffs_pooled: ScorecardRow[]
  forward_2027_oos: ScorecardRow[]
  live_48m_holdout_2026: ScorecardRow[]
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

export interface ArenaVersionOption {
  id: string
  label: string
  is_default?: boolean
  description?: string
}

export interface ArenaRegSeasonRow {
  key: string
  label: string
  is_benchmark?: boolean
  cv_ll?: number | null
  cv_acc?: number | null
  cv_auc?: number | null
  val25_ll?: number | null
  ho26_ll?: number | null
  ho26_acc?: number | null
  oos27_ll?: number | null
  oos27_acc?: number | null
  pooled_ll?: number | null
  pooled_acc?: number | null
  delta_vs_v1?: number | null
}

export interface ArenaLayer1Row {
  key: string
  label: string
  cv_ll?: number | null
  cv_acc?: number | null
  cv_auc?: number | null
  val25_ll?: number | null
  ho26_ll?: number | null
  ho26_acc?: number | null
  oos27_ll?: number | null
  oos27_acc?: number | null
  pooled_ll?: number | null
  pooled_acc?: number | null
}

export interface ArenaPlayoffsRow {
  key: string
  label: string
  is_benchmark?: boolean
  cv_ll?: number | null
  cv_acc?: number | null
  ho26_ll?: number | null
  ho26_acc?: number | null
  pooled_ll?: number | null
  pooled_acc?: number | null
  series_ll?: number | null
  series_acc?: number | null
  series_len_nll?: number | null
}

export interface ArenaLiveRow {
  key: string
  label: string
  is_benchmark?: boolean
  val25_std5?: number | null
  ho26_std5?: number | null
  ho26_acc?: number | null
  ho26_d23?: number | null
  oos27_std5?: number | null
  oos27_acc?: number | null
}

export interface ArenaDecisionTierSplit {
  acc_pct?: number | null
  accuracy_pct?: number | null
  cov_pct?: number | null
  coverage_pct?: number | null
  n?: number | null
  n_games?: number | null
  n_series?: number | null
}

export interface ArenaDecisionTierRow {
  tier: string
  label?: string
  description?: string
  rule?: string
  cv_acc?: number | null
  cv_acc_pct?: number | null
  cv_cov?: number | null
  cv_cov_pct?: number | null
  cv_n?: number | null
  ho26_acc?: number | null
  ho26_acc_pct?: number | null
  ho26_cov?: number | null
  ho26_cov_pct?: number | null
  ho26_n?: number | null
  oos27_acc?: number | null
  oos27_acc_pct?: number | null
  oos27_cov?: number | null
  oos27_cov_pct?: number | null
  oos27_n?: number | null
  pooled_acc?: number | null
  pooled_acc_pct?: number | null
  pooled_cov?: number | null
  pooled_cov_pct?: number | null
  pooled_n?: number | null
  cv?: ArenaDecisionTierSplit | null
  oot_cv?: ArenaDecisionTierSplit | null
  holdout_2026?: ArenaDecisionTierSplit | null
  ho26?: ArenaDecisionTierSplit | null
  oos_2027?: ArenaDecisionTierSplit | null
  oos27?: ArenaDecisionTierSplit | null
  pooled?: ArenaDecisionTierSplit | null
  [key: string]: unknown
}

export interface ArenaEspnBpiRow {
  rank?: number
  bpi_rank?: number
  team_id: string
  name?: string
  abbr: string
  bpi: number
  bpi_champ_pct: number
  hoopslab_net?: number | null
  hoopslab_champ_pct?: number | null
  kalshi_champ_pct?: number | null
  wins?: number
  losses?: number
  color?: string
}

export interface ArenaResponse {
  as_of_date: string
  active_champions: {
    regseason: string
    regseason_market?: string
    playoffs: string
    live_48m: string
  }
  available_versions: {
    regseason: ArenaVersionOption[]
    playoffs: ArenaVersionOption[]
    live_48m: ArenaVersionOption[]
  }
  regseason_ladder: ArenaRegSeasonRow[]
  layer1_families: ArenaLayer1Row[]
  playoffs_ladder: ArenaPlayoffsRow[]
  live_48m_ladder: ArenaLiveRow[]
  decision_tiers: {
    fundamental_rs: ArenaDecisionTierRow[]
    market_aware_rs: ArenaDecisionTierRow[]
    playoff_series: ArenaDecisionTierRow[]
  }
  espn_bpi_top10: ArenaEspnBpiRow[]
}
