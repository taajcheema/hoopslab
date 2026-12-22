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
  cv_mae?: number | null
  cv_rmse?: number | null
  val25_ll?: number | null
  ho26_ll?: number | null
  ho26_acc?: number | null
  ho26_mae?: number | null
  oos27_ll?: number | null
  oos27_acc?: number | null
  oos27_mae?: number | null
  pooled_ll?: number | null
  pooled_acc?: number | null
  pooled_correct?: number | null
  pooled_total?: number | null
  pooled_record?: string | null
  pooled_mae?: number | null
  pooled_rmse?: number | null
  margin_mae?: number | null
  margin_rmse?: number | null
  delta_vs_v1?: number | null
  note?: string | null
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
  margin_mae?: number | null
  margin_rmse?: number | null
  pooled_mae?: number | null
  pooled_rmse?: number | null
  series_ll?: number | null
  series_acc?: number | null
  series_len_nll?: number | null
  note?: string | null
}

export interface ArenaLiveRow {
  key: string
  label: string
  is_benchmark?: boolean
  is_held?: boolean
  status?: string | null
  note?: string | null
  val25_std5?: number | null
  ho26_std5?: number | null
  ho26_acc?: number | null
  ho26_d23?: number | null
  oos27_std5?: number | null
  oos27_acc?: number | null
  oos27_d23?: number | null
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

export interface ArenaBacktestAtsBucket {
  wins: number
  losses: number
  pushes?: number
  n_bets: number
  win_pct: number
}

export interface ArenaBacktestModelSplit {
  correct: number
  total: number
  record?: string
  accuracy_pct: number
  log_loss: number
  brier?: number | null
  roc_auc?: number | null
  ece?: number | null
  margin_mae?: number | null
  margin_rmse?: number | null
  ats_vs_vegas?: {
    all_edges?: ArenaBacktestAtsBucket
    edge_ge_1pt?: ArenaBacktestAtsBucket
    edge_ge_2pt?: ArenaBacktestAtsBucket
    edge_ge_3pt?: ArenaBacktestAtsBucket
  } | null
}

export interface ArenaBacktestFlipPair {
  n_flips: number
  cand_wins: number
  ref_wins: number
  net_games: number
  cand_win_pct: number
}

export interface ArenaBacktestFlipConsensus {
  n_games: number
  v7_vs_v6_flips?: {
    n_flips: number
    v7_wins: number
    v6_wins: number
    net_games_gained: number
    v7_flip_win_pct: number
  } | null
  panel_v2_to_v7_consensus?: {
    unanimous_n: number
    unanimous_coverage_pct: number
    unanimous_correct: number
    unanimous_accuracy_pct: number
    split_n: number
    split_v7_correct: number
    split_v7_accuracy_pct: number
  } | null
  v7_vs_vegas_divergence?: {
    side_disagreements_n: number
    v7_wins: number
    vegas_wins: number
    v7_win_pct: number
  } | null
  v8_vs_v7_flips?: ArenaBacktestFlipPair | null
  v8_market_vs_v7_market_flips?: ArenaBacktestFlipPair | null
  v8_market_vs_vegas_flips?: ArenaBacktestFlipPair | null
  v8_vs_vegas_flips?: ArenaBacktestFlipPair | null
  v10_vs_v8_flips?: ArenaBacktestFlipPair | null
  v10_vs_vegas_flips?: ArenaBacktestFlipPair | null
  v10_market_vs_v8_market_flips?: ArenaBacktestFlipPair | null
  v10_market_vs_vegas_flips?: ArenaBacktestFlipPair | null
}

export interface ArenaBacktestLeafSplit {
  correct: number
  n_games: number
  accuracy_pct: number
}

export interface ArenaBacktestLeafRow {
  leaf_id: number
  rule_path: string
  path_clauses?: string[]
  cv_2021_2025?: ArenaBacktestLeafSplit | null
  holdout_2026?: ArenaBacktestLeafSplit | null
  forward_2027?: ArenaBacktestLeafSplit | null
  pooled_2021_2027?: ArenaBacktestLeafSplit | null
}

export interface ArenaLalDenAudit {
  matchup?: string
  vegas_closing_den_prob?: number
  v6_den_prob?: number
  v6_fair_spread_den?: number
  v7_den_prob?: number
  v7_fair_spread_den?: number
  lal_team_repl_bpm?: number
  lal_repl_savings_shrunk_damped?: number
  star_out_b2b_stack?: number
  ff_asym_skill_mov_diff_den_minus_lal?: number
  sigma_i?: number
  dt_v2_pure_fundamental?: {
    tier?: string
    downgrade_reasons?: string[]
    guards?: Record<string, boolean>
  }
  dt_v2_market_aware?: {
    tier?: string
    downgrade_reasons?: string[]
    guards?: Record<string, boolean>
  }
}

export interface ArenaBacktest20252027 {
  schema_version?: number
  generated_at?: string
  protocol?: string
  models?: string[]
  splits?: Record<string, Record<string, ArenaBacktestModelSplit>>
  flip_and_consensus_analysis?: Record<string, ArenaBacktestFlipConsensus>
  decision_tree_v2_leaf_oot_table?: {
    pure_fundamental?: ArenaBacktestLeafRow[]
    market_aware?: ArenaBacktestLeafRow[]
  }
  decision_tree_v2_metrics?: Record<
    string,
    Record<
      string,
      {
        cumulative_tiers?: Record<
          string,
          { n_games?: number; coverage_pct?: number; accuracy_pct?: number; correct?: number }
        >
        exclusive_tiers?: Record<
          string,
          { n_games?: number; coverage_pct?: number; accuracy_pct?: number; correct?: number }
        >
      }
    >
  >
  lal_den_dec19_audit?: ArenaLalDenAudit | null
}

export interface ArenaPeriodModelRow {
  key?: string
  segment?: string
  label: string
  is_benchmark?: boolean
  cv_ll?: number | null
  ho26_ll?: number | null
  oos27_ll?: number | null
  pooled_ll?: number | null
  bench_pooled_ll?: number | null
  delta_bps?: number | null
  delta_bps_vs_scaled_v7?: number | null
  delta_wins?: number | null
  delta_wins_vs_scaled_v7?: number | null
  wins_correct?: number | null
  n_decided?: number | null
  pooled_acc?: number | null
  accuracy_pct?: number | null
  margin_mae?: number | null
  pooled_mae?: number | null
  margin_rmse?: number | null
  trust_80_acc?: number | null
  trust_80_cov?: number | null
  trust_80_n?: number | null
  [key: string]: unknown
}

export interface ArenaTotalsRow {
  key?: string
  label: string
  is_benchmark?: boolean
  cv_mae?: number | null
  cv_rmse?: number | null
  val25_mae?: number | null
  ho26_mae?: number | null
  oos27_mae?: number | null
  pooled_mae?: number | null
  pooled_rmse?: number | null
  delta_mae_vs_vegas?: number | null
  ou_ge5_close_pct?: number | null
  ou_ge5_open_pct?: number | null
  ou_ge5_open_roi_pct?: number | null
  note?: string | null
  [key: string]: unknown
}

export interface ArenaResponse {
  as_of_date: string
  active_champions: {
    regseason: string
    regseason_market?: string
    playoffs: string
    live_48m: string
    first_half?: string
    first_quarter?: string
    second_half?: string
    totals?: string
    totals_market?: string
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
  live_48m_hold_note?: string | null
  decision_tiers: {
    fundamental_rs: ArenaDecisionTierRow[]
    market_aware_rs: ArenaDecisionTierRow[]
    playoff_series: ArenaDecisionTierRow[]
  }
  backtest_2025_2027?: ArenaBacktest20252027 | null
  period_models_ladder?: ArenaPeriodModelRow[] | Record<string, unknown> | null
  totals_ladder?: ArenaTotalsRow[] | Record<string, unknown> | null
  props_oracle_summary?: Record<string, unknown> | null
  live_regression_arb?: Record<string, unknown> | null
  market_ev_pockets?: Record<string, unknown> | null
  nonlinear_reject_audit?: Record<string, unknown> | null
  espn_bpi_top10: ArenaEspnBpiRow[]
}
