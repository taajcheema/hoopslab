import type {
  ArenaResponse,
  BetCardResponse,
  ConferenceType,
  DecisionTier,
  LiveCalculateRequest,
  LiveGameDetailResponse,
  LiveGameRow,
  LiveGamesResponse,
  LiveProbOutput,
  PlayerImpactRow,
  PlayoffSimResponse,
  PlayoffTeamOdds,
  PredictionRequest,
  PredictionResponse,
  PropsOracle,
  RankingsResponse,
  ScorecardResponse,
  SecondHalfRequest,
  SecondHalfResponse,
  SeriesPredictRequest,
  SeriesPredictResponse,
  SlateGameRow,
  SlateResponse,
  TeamDetailResponse,
  TeamRankingRow,
  TeamScheduleGame,
  TotalsPrediction,
} from './types'

const API_BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
    this.name = 'ApiError'
  }
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  })

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (typeof body?.detail === 'string') detail = body.detail
      else if (typeof body?.message === 'string') detail = body.message
    } catch {
      // keep status text
    }
    throw new ApiError(res.status, detail)
  }

  return res.json() as Promise<T>
}

export async function getRankings(conf?: ConferenceType): Promise<RankingsResponse> {
  const query = conf ? `?conf=${encodeURIComponent(conf)}` : ''
  return fetchJson<RankingsResponse>(`/api/rankings${query}`)
}

export async function getTeams(): Promise<TeamRankingRow[]> {
  const raw = await fetchJson<TeamRankingRow[] | { teams?: TeamRankingRow[]; rankings?: TeamRankingRow[] }>('/api/teams')
  if (Array.isArray(raw)) return raw
  if (Array.isArray(raw.teams)) return raw.teams
  if (Array.isArray(raw.rankings)) return raw.rankings
  return []
}

export async function getTeamDetail(teamId: string): Promise<TeamDetailResponse> {
  const raw = await fetchJson<Record<string, unknown>>(`/api/teams/${encodeURIComponent(teamId)}`)

  // Handle both { team: {...}, roster, injuries, schedule } and flat team response shapes
  const teamObj = (
    raw.team && typeof raw.team === 'object' ? raw.team : raw
  ) as TeamRankingRow

  const rosterRaw = (raw.roster ?? raw.players ?? raw.active_roster ?? []) as PlayerImpactRow[]
  const injuriesRaw = (raw.injuries ?? []) as PlayerImpactRow[]
  const roster = Array.isArray(rosterRaw) ? rosterRaw : []
  const injuries = Array.isArray(injuriesRaw)
    ? injuriesRaw
    : roster.filter((p) => p.injury_status !== 'Active')

  const scheduleRaw = (raw.upcoming_schedule ?? raw.schedule ?? raw.upcoming ?? raw.upcoming_games ?? raw.games ?? []) as Record<string, unknown>[]

  const schedule: TeamScheduleGame[] = Array.isArray(scheduleRaw)
    ? scheduleRaw.map((g) => {
        const homeTeam = String(g.home_team ?? '')
        const awayTeam = String(g.away_team ?? '')
        const isHome =
          typeof g.is_home === 'boolean'
            ? g.is_home
            : homeTeam.toLowerCase() === teamId.toLowerCase()
        const opp = String(g.opponent ?? (isHome ? awayTeam : homeTeam))
        return {
          game_id: g.game_id ? String(g.game_id) : undefined,
          game_date: String(g.game_date ?? g.date ?? ''),
          opponent: opp,
          opponent_abbr: g.opponent_abbr ? String(g.opponent_abbr) : opp.toUpperCase(),
          opponent_name: g.opponent_name ? String(g.opponent_name) : undefined,
          is_home: isHome,
          completed: Boolean(g.completed),
          team_score: typeof g.team_score === 'number' ? g.team_score : null,
          opp_score: typeof g.opp_score === 'number' ? g.opp_score : null,
          win_prob: typeof g.win_prob === 'number' ? g.win_prob : null,
        }
      })
    : []

  return {
    team: teamObj,
    arena: typeof raw.arena === 'string' ? raw.arena : typeof (teamObj as unknown as Record<string, unknown>).arena === 'string' ? String((teamObj as unknown as Record<string, unknown>).arena) : null,
    city: typeof raw.city === 'string' ? raw.city : typeof (teamObj as unknown as Record<string, unknown>).city === 'string' ? String((teamObj as unknown as Record<string, unknown>).city) : null,
    elev_ft: typeof raw.elev_ft === 'number' ? raw.elev_ft : typeof (teamObj as unknown as Record<string, unknown>).elev_ft === 'number' ? Number((teamObj as unknown as Record<string, unknown>).elev_ft) : null,
    roster,
    injuries,
    schedule,
    playoff_odds: (raw.playoff_odds ?? null) as PlayoffTeamOdds | null,
  }
}

export async function postPrediction(req: PredictionRequest): Promise<PredictionResponse> {
  return fetchJson<PredictionResponse>('/api/predictions', {
    method: 'POST',
    body: JSON.stringify(req),
  })
}

export async function getSlate(modelVersion?: string): Promise<SlateResponse> {
  const qs = modelVersion ? `?model_version=${encodeURIComponent(modelVersion)}` : ''
  const raw = await fetchJson<
    | SlateGameRow[]
    | { as_of_date?: string; date?: string; games?: Record<string, unknown>[]; slate?: Record<string, unknown>[] }
  >(`/api/predictions/slate${qs}`)
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray(raw.games)
      ? raw.games
      : Array.isArray(raw.slate)
        ? raw.slate
        : []

  const games: SlateGameRow[] = list.map((item) => {
    const g = item as Record<string, unknown>
    const pred = (g.prediction && typeof g.prediction === 'object' ? g.prediction : g) as Record<string, unknown>
    const homeInj = Array.isArray(pred.home_injuries) ? (pred.home_injuries as PlayerImpactRow[]) : []
    const awayInj = Array.isArray(pred.away_injuries) ? (pred.away_injuries as PlayerImpactRow[]) : []
    const homeOut =
      typeof g.home_out_count === 'number'
        ? g.home_out_count
        : typeof g.home_injury_count === 'number'
          ? g.home_injury_count
          : homeInj.filter((p) => p.injury_status === 'Out' || p.injury_status === 'Doubtful').length
    const awayOut =
      typeof g.away_out_count === 'number'
        ? g.away_out_count
        : typeof g.away_injury_count === 'number'
          ? g.away_injury_count
          : awayInj.filter((p) => p.injury_status === 'Out' || p.injury_status === 'Doubtful').length

    const probHome = typeof pred.win_prob_home === 'number' ? pred.win_prob_home : 0.5
    const probAway = typeof pred.win_prob_away === 'number' ? pred.win_prob_away : 1 - probHome

    const rawState = typeof g.state === 'string' ? g.state : undefined
    const state = rawState === 'pre' || rawState === 'in' || rawState === 'post' ? rawState : undefined

    const strList = (val: unknown): string[] | undefined =>
      Array.isArray(val) ? val.map((v) => String(v)).filter(Boolean) : undefined

    return {
      game_id: g.event_id ? String(g.event_id) : g.game_id ? String(g.game_id) : undefined,
      game_date: g.game_date ? String(g.game_date) : undefined,
      state,
      status_detail: typeof g.status_detail === 'string' ? g.status_detail : undefined,
      start_time: g.start_time ? String(g.start_time) : g.tip_time ? String(g.tip_time) : null,
      home_team: String(pred.home_team ?? g.home_team ?? ''),
      away_team: String(pred.away_team ?? g.away_team ?? ''),
      home_abbr: g.home_abbr ? String(g.home_abbr) : undefined,
      away_abbr: g.away_abbr ? String(g.away_abbr) : undefined,
      home_name: g.home_name ? String(g.home_name) : undefined,
      away_name: g.away_name ? String(g.away_name) : undefined,
      home_color: g.home_color ? String(g.home_color) : undefined,
      away_color: g.away_color ? String(g.away_color) : undefined,
      win_prob_home: probHome,
      win_prob_away: probAway,
      fair_spread_home: typeof pred.fair_spread_home === 'number' ? pred.fair_spread_home : 0,
      sigma_margin:
        typeof pred.sigma_margin === 'number'
          ? pred.sigma_margin
          : typeof g.sigma_margin === 'number'
            ? g.sigma_margin
            : null,
      home_b2b: Boolean(g.home_b2b),
      away_b2b: Boolean(g.away_b2b),
      home_rest_days: typeof g.home_rest_days === 'number' ? g.home_rest_days : null,
      away_rest_days: typeof g.away_rest_days === 'number' ? g.away_rest_days : null,
      is_national_tv: Boolean(g.is_national_tv),
      dk_open_spread: typeof g.dk_open_spread === 'number' ? g.dk_open_spread : null,
      dk_close_spread: typeof g.dk_close_spread === 'number' ? g.dk_close_spread : null,
      dk_implied_home_prob: typeof g.dk_implied_home_prob === 'number' ? g.dk_implied_home_prob : null,
      pretip_locked: Boolean(g.pretip_locked),
      officials: strList(g.officials),
      confirmed_starters_home: strList(g.confirmed_starters_home),
      confirmed_starters_away: strList(g.confirmed_starters_away),
      home_out_count: homeOut,
      away_out_count: awayOut,
      injury_adj_pts: typeof pred.injury_adj_pts === 'number' ? pred.injury_adj_pts : 0,
      steam: (pred.steam ?? g.steam ?? null) as SlateGameRow['steam'],
      decision_tier: (pred.decision_tier ?? g.decision_tier ?? null) as DecisionTier | null,
      model_version:
        typeof pred.model_version === 'string'
          ? pred.model_version
          : typeof g.model_version === 'string'
            ? g.model_version
            : undefined,
      first_half_prob_home:
        typeof g.first_half_prob_home === 'number'
          ? g.first_half_prob_home
          : typeof pred.first_half_prob_home === 'number'
            ? pred.first_half_prob_home
            : typeof (pred.first_half as Record<string, unknown> | undefined)?.win_prob_home === 'number'
              ? Number((pred.first_half as Record<string, unknown>).win_prob_home)
              : null,
      first_half_margin_home:
        typeof g.first_half_margin_home === 'number'
          ? g.first_half_margin_home
          : typeof pred.first_half_margin_home === 'number'
            ? pred.first_half_margin_home
            : typeof (pred.first_half as Record<string, unknown> | undefined)?.fair_margin_home === 'number'
              ? Number((pred.first_half as Record<string, unknown>).fair_margin_home)
              : null,
      first_half_tier:
        typeof g.first_half_tier === 'string'
          ? g.first_half_tier
          : typeof pred.first_half_tier === 'string'
            ? pred.first_half_tier
            : typeof (pred.first_half as Record<string, unknown> | undefined)?.tier === 'string'
              ? String((pred.first_half as Record<string, unknown>).tier)
              : null,
      first_quarter_prob_home:
        typeof g.first_quarter_prob_home === 'number'
          ? g.first_quarter_prob_home
          : typeof pred.first_quarter_prob_home === 'number'
            ? pred.first_quarter_prob_home
            : typeof (pred.first_quarter as Record<string, unknown> | undefined)?.win_prob_home === 'number'
              ? Number((pred.first_quarter as Record<string, unknown>).win_prob_home)
              : null,
      first_quarter_margin_home:
        typeof g.first_quarter_margin_home === 'number'
          ? g.first_quarter_margin_home
          : typeof pred.first_quarter_margin_home === 'number'
            ? pred.first_quarter_margin_home
            : typeof (pred.first_quarter as Record<string, unknown> | undefined)?.fair_margin_home === 'number'
              ? Number((pred.first_quarter as Record<string, unknown>).fair_margin_home)
              : null,
      predicted_total:
        typeof g.predicted_total === 'number'
          ? g.predicted_total
          : typeof pred.predicted_total === 'number'
            ? pred.predicted_total
            : typeof (pred.totals as Record<string, unknown> | undefined)?.predicted_total === 'number'
              ? Number((pred.totals as Record<string, unknown>).predicted_total)
              : null,
      dk_over_under:
        typeof g.dk_over_under === 'number'
          ? g.dk_over_under
          : typeof g.market_ou === 'number'
            ? g.market_ou
            : typeof (pred.totals as Record<string, unknown> | undefined)?.market_ou === 'number'
              ? Number((pred.totals as Record<string, unknown>).market_ou)
              : typeof (pred.totals as Record<string, unknown> | undefined)?.dk_over_under === 'number'
                ? Number((pred.totals as Record<string, unknown>).dk_over_under)
                : null,
      ou_pick:
        typeof g.ou_pick === 'string'
          ? g.ou_pick
          : typeof (pred.totals as Record<string, unknown> | undefined)?.ou_pick === 'string'
            ? String((pred.totals as Record<string, unknown>).ou_pick)
            : null,
      ou_edge_pts:
        typeof g.ou_edge_pts === 'number'
          ? g.ou_edge_pts
          : typeof (pred.totals as Record<string, unknown> | undefined)?.edge_vs_market === 'number'
            ? Number((pred.totals as Record<string, unknown>).edge_vs_market)
            : null,
      props_soft_scratch_count:
        typeof g.props_soft_scratch_count === 'number'
          ? g.props_soft_scratch_count
          : Array.isArray((pred.props_oracle as Record<string, unknown> | undefined)?.soft_scratches)
            ? ((pred.props_oracle as Record<string, unknown>).soft_scratches as unknown[]).length
            : null,
      props_restriction_count:
        typeof g.props_restriction_count === 'number'
          ? g.props_restriction_count
          : Array.isArray((pred.props_oracle as Record<string, unknown> | undefined)?.minutes_restrictions)
            ? ((pred.props_oracle as Record<string, unknown>).minutes_restrictions as unknown[]).length
            : null,
      props_par_adj_pts:
        typeof g.props_par_adj_pts === 'number'
          ? g.props_par_adj_pts
          : typeof (pred.props_oracle as Record<string, unknown> | undefined)?.props_par_adjustment_pts === 'number'
            ? Number((pred.props_oracle as Record<string, unknown>).props_par_adjustment_pts)
            : null,
      totals: (pred.totals ?? g.totals ?? null) as TotalsPrediction | null,
      props_oracle: (pred.props_oracle ?? g.props_oracle ?? null) as PropsOracle | null,
      bet_action: typeof g.bet_action === 'string' ? g.bet_action : null,
      bet_market: typeof g.bet_market === 'string' ? g.bet_market : null,
      bet_pick_label: typeof g.bet_pick_label === 'string' ? g.bet_pick_label : null,
      bet_ev_pct: typeof g.bet_ev_pct === 'number' ? g.bet_ev_pct : null,
    }
  })

  return {
    as_of_date: !Array.isArray(raw) ? (raw.as_of_date ?? raw.date) : undefined,
    games,
  }
}

export async function postSeriesPredict(req: SeriesPredictRequest): Promise<SeriesPredictResponse> {
  return fetchJson<SeriesPredictResponse>('/api/series/predict', {
    method: 'POST',
    body: JSON.stringify(req),
  })
}

export async function getPlayoffSim(nSims = 10000, seed = 42): Promise<PlayoffSimResponse> {
  return fetchJson<PlayoffSimResponse>(
    `/api/playoffs/simulate?n_sims=${encodeURIComponent(nSims)}&seed=${encodeURIComponent(seed)}`,
  )
}

export async function postPlayoffSim(nSims = 10000, seed?: number): Promise<PlayoffSimResponse> {
  return fetchJson<PlayoffSimResponse>('/api/playoffs/simulate', {
    method: 'POST',
    body: JSON.stringify({ n_sims: nSims, ...(seed !== undefined ? { seed } : {}) }),
  })
}

export async function getLiveGames(): Promise<LiveGamesResponse> {
  const raw = await fetchJson<LiveGameRow[] | { games?: LiveGameRow[]; updated_at?: string; source?: string }>('/api/live/games')
  if (Array.isArray(raw)) {
    return { games: raw }
  }
  return {
    updated_at: raw.updated_at,
    source: raw.source,
    games: Array.isArray(raw.games) ? raw.games : [],
  }
}

export async function getLiveGameDetail(eventId: string): Promise<LiveGameDetailResponse> {
  return fetchJson<LiveGameDetailResponse>(`/api/live/games/${encodeURIComponent(eventId)}`)
}

export async function postLiveCalculate(req: LiveCalculateRequest): Promise<LiveProbOutput> {
  return fetchJson<LiveProbOutput>('/api/live/calculate', {
    method: 'POST',
    body: JSON.stringify(req),
  })
}

export async function postSecondHalf(req: SecondHalfRequest): Promise<SecondHalfResponse> {
  return fetchJson<SecondHalfResponse>('/api/live/second-half', {
    method: 'POST',
    body: JSON.stringify(req),
  })
}

export async function getScorecard(): Promise<ScorecardResponse> {
  return fetchJson<ScorecardResponse>('/api/forward/scorecard')
}

export async function fetchArena(): Promise<ArenaResponse> {
  return fetchJson<ArenaResponse>('/api/arena')
}

export async function getBetCard(params?: {
  applyPropsOracle?: boolean
  bankroll?: number
  kellyFraction?: number
}): Promise<BetCardResponse> {
  const sp = new URLSearchParams()
  if (params?.applyPropsOracle !== undefined) {
    sp.set('apply_props_oracle', String(params.applyPropsOracle))
  }
  if (params?.bankroll !== undefined) {
    sp.set('bankroll', String(params.bankroll))
  }
  if (params?.kellyFraction !== undefined) {
    sp.set('kelly_fraction', String(params.kellyFraction))
  }
  const qs = sp.toString() ? `?${sp.toString()}` : ''
  return fetchJson<BetCardResponse>(`/api/bets/card${qs}`)
}

export interface PaperGradeResultRow {
  id: string
  status: 'pending' | 'win' | 'loss' | 'push'
  home_score?: number
  away_score?: number
  pnl_dollars?: number
  clv_value?: number | null
  clv_unit?: string | null
  final_score_label?: string | null
}

export async function postGradePaperBets(
  bets: Array<{
    id: string
    event_id: string
    game_date: string
    home_abbr: string
    away_abbr: string
    market: string
    pick_team: string
    line: number | null
    odds_format: string
    fill_price: number
    stake_dollars: number
  }>,
): Promise<{ graded_count: number; results: PaperGradeResultRow[] }> {
  return fetchJson<{ graded_count: number; results: PaperGradeResultRow[] }>(
    '/api/bets/paper/grade',
    {
      method: 'POST',
      body: JSON.stringify({ bets }),
    },
  )
}
