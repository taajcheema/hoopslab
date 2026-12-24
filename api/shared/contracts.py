"""Shared frozen contracts between pipelines/, ml/, api/, and ui/.

All pure-JSON model artifacts and API endpoints conform to these schemas so
parallel swarm workers can build independently without interface drift.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_serializer

SCHEMA_VERSION = 1

ModeType = Literal["regseason", "playoffs"]
ConferenceType = Literal["East", "West"]
InjuryStatus = Literal["Active", "Probable", "Questionable", "Doubtful", "Out"]
LinkType = Literal["logit", "probit", "t20", "t10"]


class CalibrationBlock(BaseModel):
    temp: float = 1.0
    intercept: float = 0.0


class LinearBlock(BaseModel):
    features: List[str]
    coef: List[float]
    mean: List[float]
    std: List[float]
    intercept: float = 0.0


class ModelArtifact(BaseModel):
    schema_version: int = SCHEMA_VERSION
    kind: Literal[
        "nba_regseason_v1",
        "nba_playoffs_v1",
        "nba_live_48m_v1",
        "nba_regseason_v2",
        "nba_playoffs_v2",
        "nba_live_48m_v2",
        "nba_regseason_v3",
        "nba_regseason_v4",
        "nba_regseason_v5",
        "nba_regseason_v6",
        "nba_regseason_v6_market",
        "nba_regseason_v7",
        "nba_regseason_v7_market",
        "nba_regseason_v8",
        "nba_regseason_v8_market",
        "nba_regseason_v10",
        "nba_regseason_v10_market",
        "nba_first_half_v1",
        "nba_first_half_v2",
        "nba_first_quarter_v1",
        "nba_second_half_v1",
        "nba_totals_v1",
        "nba_totals_v1_market",
        "nba_playoffs_v3",
        "nba_playoffs_v4",
        "nba_playoffs_v5",
        "nba_live_48m_v3",
    ]
    version: str = "1.0.0"
    trained_at: str
    train_seasons: List[int]
    val_seasons: List[int]
    holdout_seasons: List[int]
    link: LinkType = "logit"
    sigma_margin: float = 12.2
    linear: LinearBlock
    margin_linear: Optional[LinearBlock] = None
    sigma_linear: Optional[Dict[str, Any]] = None
    calibration: Dict[str, CalibrationBlock] = Field(
        default_factory=lambda: {
            "home": CalibrationBlock(temp=1.0, intercept=0.0),
            "neutral": CalibrationBlock(temp=1.0, intercept=0.0),
        }
    )
    metrics: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    sha256: Optional[str] = None

    @model_serializer(mode="wrap")
    def _serialize_model_artifact(self, handler: Any) -> Dict[str, Any]:
        data = handler(self)
        if isinstance(data, dict) and data.get("sigma_linear") is None:
            data.pop("sigma_linear", None)
        return data


class PlayerImpactRow(BaseModel):
    player_id: str
    name: str
    team_id: str
    position: Optional[str] = None
    mpg: float = 0.0
    gp: int = 0
    bpm_pit: float = 0.0
    par_pts: float = 0.0
    injury_status: InjuryStatus = "Active"
    injury_note: Optional[str] = None


class TeamRankingRow(BaseModel):
    rank: int
    team_id: str
    name: str
    short: str
    abbr: str
    conf: ConferenceType
    div: str
    color: str
    wins: int = 0
    losses: int = 0
    conf_rank: int = 0
    adj_ortg: float = 114.0
    adj_drtg: float = 114.0
    adj_net: float = 0.0
    pace: float = 99.0
    playoff_top8_net: float = 0.0
    active_par: float = 0.0
    missing_par: float = 0.0
    last10_net: float = 0.0
    champ_pct: Optional[float] = None
    kalshi_champ_pct: Optional[float] = None


class RankingsResponse(BaseModel):
    season: int
    as_of_date: str
    updated_at: str
    model_version: str
    rankings: List[TeamRankingRow]


class PredictionRequest(BaseModel):
    home_team: str
    away_team: str
    mode: ModeType = "regseason"
    neutral: bool = False
    home_rest_days: Optional[int] = None
    away_rest_days: Optional[int] = None
    home_b2b: Optional[bool] = None
    away_b2b: Optional[bool] = None
    home_out_players: List[str] = Field(default_factory=list)
    away_out_players: List[str] = Field(default_factory=list)
    series_home_wins: int = 0
    series_away_wins: int = 0
    prev_winner_home: float = 0.0
    prior_round_games_diff: float = 0.0
    series_prev_3p_lg_luck_diff: float = 0.0
    series_prev_qsq_3p_luck_fb_diff: float = 0.0
    model_version: Optional[str] = None
    is_national_tv: bool = False
    market_ou: Optional[float] = None
    open_ou: Optional[float] = None
    officials: List[str] = Field(default_factory=list)
    apply_props_oracle: bool = False


class SteamSignal(BaseModel):
    has_alert: bool = False
    severity: Literal["none", "watch", "high", "critical"] = "none"
    market_home_prob: Optional[float] = None
    opening_home_prob: Optional[float] = None
    delta_pp: Optional[float] = None
    snapshots_count: int = 0
    ticker: Optional[str] = None
    updated_at: Optional[str] = None


class PredictionResponse(BaseModel):
    home_team: str
    away_team: str
    mode: ModeType
    neutral: bool
    model_version: str
    win_prob_home: float
    win_prob_away: float
    fair_spread_home: float
    sigma_margin: float
    sigma_band_68: Optional[List[float]] = None
    sigma_ratio: Optional[float] = None
    injury_adj_pts: float = 0.0
    rest_travel_adj_pts: float = 0.0
    hca_pts: float = 0.0
    feature_contributions: Dict[str, float] = Field(default_factory=dict)
    home_injuries: List[PlayerImpactRow] = Field(default_factory=list)
    away_injuries: List[PlayerImpactRow] = Field(default_factory=list)
    steam: Optional[SteamSignal] = None
    decision_tier: Optional[Dict[str, Any]] = None
    four_factors_mov: Optional[Dict[str, Any]] = None
    darko_replacement: Optional[Dict[str, Any]] = None
    first_half: Optional[Dict[str, Any]] = None
    first_quarter: Optional[Dict[str, Any]] = None
    v8_context: Optional[Dict[str, Any]] = None
    totals: Optional[Dict[str, Any]] = None
    qsq_profile: Optional[Dict[str, Any]] = None
    props_oracle: Optional[Dict[str, Any]] = None


class SeriesPredictRequest(BaseModel):
    higher_seed: str
    lower_seed: str
    higher_wins: int = Field(default=0, ge=0, le=3)
    lower_wins: int = Field(default=0, ge=0, le=3)
    higher_out_players: List[str] = Field(default_factory=list)
    lower_out_players: List[str] = Field(default_factory=list)
    use_zigzag: bool = True
    model_version: Optional[str] = None


class SeriesGameSlot(BaseModel):
    game_num: int
    host: Literal["higher", "lower"]
    home_team: str
    away_team: str
    prob_higher: float
    fair_spread_higher: float


class SeriesPredictResponse(BaseModel):
    higher_seed: str
    lower_seed: str
    higher_wins: int
    lower_wins: int
    series_win_prob_higher: float
    series_win_prob_lower: float
    expected_games: float
    length_probs: Dict[str, float]
    games: List[SeriesGameSlot]
    model_version: str
    decision_tier: Optional[Dict[str, Any]] = None


class PlayoffTeamOdds(BaseModel):
    team_id: str
    name: str
    abbr: str
    conf: ConferenceType
    color: str
    current_wins: int
    current_losses: int
    proj_wins: float
    proj_losses: float
    avg_seed: float
    make_playin_pct: float
    make_playoffs_pct: float
    top4_pct: float
    conf_semis_pct: float
    conf_finals_pct: float
    finals_pct: float
    champ_pct: float
    kalshi_champ_pct: Optional[float] = None
    champ_edge_pp: Optional[float] = None


class PlayoffSimResponse(BaseModel):
    season: int
    as_of_date: str
    n_sims: int
    seed: int
    model_version: str
    team_odds: List[PlayoffTeamOdds]
    projected_playin: Dict[str, List[Dict[str, object]]] = Field(default_factory=dict)
    projected_r1: Dict[str, List[Dict[str, object]]] = Field(default_factory=dict)


class LiveCalculateRequest(BaseModel):
    pregame_spread_home: float
    score_diff_home: float
    period: int = Field(default=1, ge=1, le=10)
    seconds_left_in_period: float = Field(default=720.0, ge=0.0, le=720.0)
    pace_sum: float = 198.0
    live_3p_pct_home: Optional[float] = None
    live_3pa_home: int = 0
    pre_3p_pct_home: float = 0.365
    live_3p_pct_away: Optional[float] = None
    live_3pa_away: int = 0
    pre_3p_pct_away: float = 0.365
    live_orb_diff: float = 0.0
    live_tov_diff: float = 0.0
    live_fta_diff: float = 0.0
    home_foul_trouble_par: float = 0.0
    away_foul_trouble_par: float = 0.0
    home_in_bonus: bool = False
    away_in_bonus: bool = False
    possession_home: float = 0.0
    next_quarter_poss_home: float = 0.0
    live_ftm_diff: float = 0.0
    live_pf_diff: float = 0.0
    is_playoffs: bool = False
    oncourt_bpm_vs_exp: float = 0.0
    live_xefg_qual_diff: float = 0.0
    run_4m_diff: float = 0.0
    live_fga_home: int = 0
    live_fga_away: int = 0
    home_xefg_luck: float = 0.0
    away_xefg_luck: float = 0.0
    home_abbr: Optional[str] = None
    away_abbr: Optional[str] = None
    model_version: Optional[str] = None


class LiveProbOutput(BaseModel):
    win_prob_home: float
    win_prob_away: float
    brownian_win_prob: float
    expected_final_margin: float
    sigma_remaining: float
    tau: float
    seconds_remaining: float
    shooting_regression_pts: float
    repeatable_edge_pts: float
    foul_trouble_pts: float
    live_signal: str
    model_tag: str
    regression_alert: Optional[Dict[str, Any]] = None


class LiveGameRow(BaseModel):
    event_id: str
    state: Literal["pre", "in", "post"]
    status_detail: str
    period: int
    display_clock: str
    start_time: Optional[str] = None
    home: Dict[str, object]
    away: Dict[str, object]
    pregame_spread_home: float
    pregame_prob_home: float
    live: LiveProbOutput
    steam: Optional[SteamSignal] = None
    second_half: Optional[Dict[str, Any]] = None


class SecondHalfRequest(BaseModel):
    home_team: str
    away_team: str
    margin_1h: float = 0.0
    neutral: bool = False
    home_rest_days: Optional[int] = None
    away_rest_days: Optional[int] = None
    home_b2b: Optional[bool] = None
    away_b2b: Optional[bool] = None
    home_out_players: List[str] = Field(default_factory=list)
    away_out_players: List[str] = Field(default_factory=list)
    is_national_tv: bool = False
    ht_3p_luck_diff: float = 0.0
    ht_xefg_qual_diff: float = 0.0
    ht_orb_diff: float = 0.0
    ht_q3_poss_home: float = 0.0
    ht_ft_luck_diff: float = 0.0
    ht_foul_trouble_diff: float = 0.0
    ht_total_pts_pace: float = 0.0


class SecondHalfResponse(BaseModel):
    home_team: str
    away_team: str
    neutral: bool = False
    win_prob_2h_home: float
    win_prob_2h_away: float
    fair_margin_2h_home: float
    sigma_2h: float
    tie_prob_2h: float
    tier_2h: str
    pick_2h_team: str
    full_game_win_prob_home: float
    full_game_win_prob_away: float
    full_game_fair_margin_home: float
    model_version: str


class ScorecardRow(BaseModel):
    key: str
    label: str
    is_benchmark: bool = False
    n_games: int
    accuracy_pct: float
    log_loss: float
    brier: float
    delta_ll_vs_bench: Optional[float] = None


class ScorecardResponse(BaseModel):
    status: str
    as_of_date: str
    integrity: Dict[str, bool]
    regseason_holdout_2026: List[ScorecardRow] = Field(default_factory=list)
    playoffs_holdout_2026: List[ScorecardRow] = Field(default_factory=list)
    playoffs_pooled: List[ScorecardRow] = Field(default_factory=list)
    forward_2027_oos: List[ScorecardRow] = Field(default_factory=list)
    live_48m_holdout_2026: List[ScorecardRow] = Field(default_factory=list)
    live_pretip_summary: Optional[Dict[str, Any]] = None
    recent_pretip_grades: List[Dict[str, Any]] = Field(default_factory=list)
    latest_pretip_slate: Optional[Dict[str, Any]] = None
