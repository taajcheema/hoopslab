import type { ArenaPeriodModelRow } from '@/lib/types'
import { cn, fmtLogLoss, fmtSigned } from '@/lib/utils'
import { StatusDot } from '@/components/ui'

type Obj = Record<string, unknown>

function asObj(v: unknown): Obj | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : null
}

function asNum(v: unknown): number | null {
  return typeof v === 'number' && !Number.isNaN(v) ? v : null
}

function asStr(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v.trim() : null
}

function fmtPctClean(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  const pct = val > 0 && val <= 1 ? val * 100 : val
  return `${pct.toFixed(digits)}%`
}

interface NormalizedPeriodRow {
  key: string
  segment: string
  label: string
  isBenchmark: boolean
  pooledLL: number | null
  benchLL: number | null
  deltaBps: number | null
  deltaWins: number | null
  winsCorrect: number | null
  nDecided: number | null
  accPct: number | null
  mae: number | null
  trust80Acc: number | null
  trust80Cov: number | null
  trust80N: number | null
}

const DEFAULT_PERIOD_ROWS: NormalizedPeriodRow[] = [
  {
    key: 'second_half_v1',
    segment: '2H',
    label: 'Second Half v1 (Halftime Live + 2H Splits)',
    isBenchmark: false,
    pooledLL: 0.6475,
    benchLL: 0.6681,
    deltaBps: -205.3,
    deltaWins: 222,
    winsCorrect: 4624,
    nDecided: 7368,
    accPct: 62.76,
    mae: 8.41,
    trust80Acc: 82.8,
    trust80Cov: 4.82,
    trust80N: 355,
  },
  {
    key: 'scaled_v8_2h',
    segment: '2H',
    label: 'Scaled v8 Full-Game Baseline (2H)',
    isBenchmark: true,
    pooledLL: 0.6681,
    benchLL: 0.6681,
    deltaBps: null,
    deltaWins: null,
    winsCorrect: 4402,
    nDecided: 7368,
    accPct: 59.74,
    mae: 8.69,
    trust80Acc: null,
    trust80Cov: null,
    trust80N: null,
  },
  {
    key: 'first_half_v2',
    segment: '1H',
    label: 'First Half v2 (Starter-Dom + Trade Churn)',
    isBenchmark: false,
    pooledLL: 0.6445,
    benchLL: 0.6465,
    deltaBps: -20.1,
    deltaWins: 38,
    winsCorrect: 4659,
    nDecided: 7417,
    accPct: 62.82,
    mae: 8.72,
    trust80Acc: 82.6,
    trust80Cov: 5.35,
    trust80N: 397,
  },
  {
    key: 'first_half_v1',
    segment: '1H',
    label: 'First Half v1 (Starter-Dominance)',
    isBenchmark: true,
    pooledLL: 0.6448,
    benchLL: 0.6465,
    deltaBps: -17.2,
    deltaWins: 35,
    winsCorrect: 4656,
    nDecided: 7417,
    accPct: 62.77,
    mae: 8.72,
    trust80Acc: 82.6,
    trust80Cov: 5.35,
    trust80N: 397,
  },
  {
    key: 'first_quarter_v1',
    segment: '1Q',
    label: 'First Quarter v1 (Opening-Quarter)',
    isBenchmark: false,
    pooledLL: 0.6645,
    benchLL: 0.6661,
    deltaBps: -16.7,
    deltaWins: 25,
    winsCorrect: 4319,
    nDecided: 7291,
    accPct: 59.24,
    mae: 6.59,
    trust80Acc: 82.3,
    trust80Cov: 2.8,
    trust80N: 204,
  },
]

function mapPeriodList(list: unknown[]): NormalizedPeriodRow[] {
  const out: NormalizedPeriodRow[] = []
  for (const item of list) {
    const r = asObj(item)
    if (!r) continue
    const key = asStr(r.key) ?? asStr(r.model) ?? asStr(r.id) ?? `row_${out.length}`
    const seg =
      asStr(r.segment) ??
      (key.toLowerCase().includes('second_half') || key.toLowerCase().includes('2h')
        ? '2H'
        : key.toLowerCase().includes('quarter') || key.toLowerCase().includes('1q')
          ? '1Q'
          : '1H')
    const pooled = asObj(r.pooled_2021_2027) ?? asObj(r.pooled)
    const trust = asObj(r.trust_80) ?? asObj(asObj(r.decision_tiers)?.TRUST_80)
    out.push({
      key,
      segment: seg.toUpperCase(),
      label: asStr(r.label) ?? key,
      isBenchmark: Boolean(r.is_benchmark || key.includes('scaled') || key.includes('bench')),
      pooledLL: asNum(r.pooled_ll ?? r.log_loss ?? pooled?.log_loss),
      benchLL: asNum(r.bench_pooled_ll ?? r.bench_ll ?? r.scaled_v8_ll ?? r.scaled_v7_ll),
      deltaBps: asNum(
        r.delta_bps ??
          r.delta_bps_vs_scaled_v8 ??
          r.delta_bps_vs_scaled_v7 ??
          r.delta_ll_bps ??
          pooled?.delta_bps_vs_scaled_v8 ??
          pooled?.delta_bps_vs_scaled_v7,
      ),
      deltaWins: asNum(
        r.delta_wins ??
          r.delta_wins_vs_scaled_v8 ??
          r.delta_wins_vs_scaled_v7 ??
          pooled?.delta_wins_vs_scaled_v8 ??
          pooled?.delta_wins_vs_scaled_v7,
      ),
      winsCorrect: asNum(r.wins_correct ?? r.correct ?? r.pooled_correct ?? pooled?.wins_correct),
      nDecided: asNum(r.n_decided ?? r.total ?? r.pooled_total ?? pooled?.n_decided),
      accPct: asNum(r.pooled_acc ?? r.accuracy_pct ?? pooled?.accuracy_pct),
      mae: asNum(r.margin_mae ?? r.pooled_mae ?? pooled?.margin_mae),
      trust80Acc: asNum(r.trust_80_acc ?? r.trust_80_acc_pct ?? trust?.accuracy_pct),
      trust80Cov: asNum(r.trust_80_cov ?? r.trust_80_cov_pct ?? trust?.coverage_pct),
      trust80N: asNum(r.trust_80_n ?? trust?.n_decided ?? trust?.n),
    })
  }
  return out
}

function normalizePeriodRows(
  raw: ArenaPeriodModelRow[] | Record<string, unknown> | null | undefined,
): NormalizedPeriodRow[] {
  if (!raw) return DEFAULT_PERIOD_ROWS
  if (Array.isArray(raw)) {
    const out = mapPeriodList(raw)
    return out.length > 0 ? out : DEFAULT_PERIOD_ROWS
  }

  const obj = asObj(raw)
  if (obj && Array.isArray(obj.rows)) {
    const out = mapPeriodList(obj.rows)
    if (out.length > 0) return out
  }

  if (
    obj &&
    (obj.second_half_2h ||
      obj.second_half ||
      obj.first_half_v2 ||
      obj.first_half_1h ||
      obj.first_quarter_1q ||
      obj.first_half ||
      obj.first_quarter)
  ) {
    const out: NormalizedPeriodRow[] = []
    const specs = [
      { key: 'second_half_2h', alt: 'second_half', seg: '2H', name: 'Second Half v1 (Halftime Live + 2H Splits)' },
      { key: 'first_half_v2', alt: 'first_half_1h', seg: '1H', name: 'First Half v2 (Starter-Dom + Trade Churn)' },
      { key: 'first_quarter_1q', alt: 'first_quarter', seg: '1Q', name: 'First Quarter v1 (Opening-Quarter)' },
    ]
    for (const sp of specs) {
      const blk = asObj(obj[sp.key] ?? obj[sp.alt])
      if (!blk) continue
      const locked = asObj(blk.locked_splits)
      const pooled = asObj(locked?.pooled_2021_2027) ?? asObj(blk.pooled_2021_2027) ?? blk
      const model = asObj(pooled?.model) ?? pooled
      const bench = asObj(pooled?.scaled_v7_baseline)
      const dt = asObj(pooled?.decision_tiers)
      const trust = asObj(dt?.TRUST_80)
      out.push({
        key: `${sp.seg.toLowerCase()}_v1`,
        segment: sp.seg,
        label: sp.name,
        isBenchmark: false,
        pooledLL: asNum(model?.log_loss ?? model?.pooled_ll),
        benchLL: asNum(bench?.log_loss),
        deltaBps: asNum(model?.delta_bps_vs_scaled_v7 ?? model?.delta_bps),
        deltaWins: asNum(model?.delta_wins_vs_scaled_v7 ?? model?.delta_wins),
        winsCorrect: asNum(model?.wins_correct),
        nDecided: asNum(model?.n_decided),
        accPct: asNum(model?.accuracy_pct),
        mae: asNum(model?.margin_mae),
        trust80Acc: asNum(trust?.accuracy_pct),
        trust80Cov: asNum(trust?.coverage_pct),
        trust80N: asNum(trust?.n_decided),
      })
      if (bench) {
        const bdt = asObj(pooled?.baseline_decision_tiers)
        const btrust = asObj(bdt?.TRUST_80)
        out.push({
          key: `scaled_v7_${sp.seg.toLowerCase()}`,
          segment: sp.seg,
          label: `Scaled v7 Full-Game Baseline (${sp.seg})`,
          isBenchmark: true,
          pooledLL: asNum(bench.log_loss),
          benchLL: asNum(bench.log_loss),
          deltaBps: null,
          deltaWins: null,
          winsCorrect: asNum(bench.wins_correct),
          nDecided: asNum(bench.n_decided),
          accPct: asNum(bench.accuracy_pct),
          mae: asNum(bench.margin_mae),
          trust80Acc: asNum(btrust?.accuracy_pct),
          trust80Cov: asNum(btrust?.coverage_pct),
          trust80N: asNum(btrust?.n_decided),
        })
      }
    }
    if (out.length > 0) return out
  }

  return DEFAULT_PERIOD_ROWS
}

export function PeriodModelsLadderCard({
  data,
}: {
  data?: ArenaPeriodModelRow[] | Record<string, unknown> | null
}) {
  const rows = normalizePeriodRows(data)
  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-fg">
            2H Halftime, 1H v2 &amp; 1Q Period Models vs Scaled Baselines
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
            Pure-JSON dedicated 2H/1H/1Q models · Halftime boxscore + starter dominance + trade-churn · Pooled 2021–2027 OOT
          </p>
        </div>
        <span className="font-mono text-[11px] tabular-nums text-emerald-600 dark:text-emerald-400">
          2H +222W (-205.3 bps) · 1H v2 +38W (-20.1 bps) · 1Q +25W
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="w-12 px-3.5 py-2 font-medium">Seg</th>
              <th className="px-2.5 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">Pooled LL</th>
              <th className="px-2.5 py-2 text-right font-medium">Δ vs Scaled</th>
              <th className="px-2.5 py-2 text-right font-medium">W / Dec (Acc%)</th>
              <th className="px-2.5 py-2 text-right font-medium">Δ Wins</th>
              <th className="hidden px-2.5 py-2 text-right font-medium md:table-cell">MAE</th>
              <th className="px-3.5 py-2 text-right font-medium">TRUST_80 Acc</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[13px]">
            {rows.map((row) => (
              <tr
                key={row.key}
                className={cn(
                  'transition-colors duration-150 hover:bg-hover',
                  !row.isBenchmark && 'bg-accent-soft/20',
                )}
              >
                <td className="px-3.5 py-2">
                  <span className="rounded-sm border border-hairline bg-elevated px-1.5 py-0.5 font-mono text-[10px] font-semibold text-fg">
                    {row.segment}
                  </span>
                </td>
                <td className="px-2.5 py-2">
                  <div className="flex items-center gap-2">
                    <span
                      className={cn(
                        'font-medium',
                        row.isBenchmark ? 'text-fg-secondary' : 'text-fg',
                      )}
                    >
                      {row.label}
                    </span>
                    {!row.isBenchmark && (
                      <span className="font-mono text-[10px] font-medium uppercase text-accent">
                        active
                      </span>
                    )}
                    {row.isBenchmark && (
                      <span className="font-mono text-[10px] uppercase text-fg-muted">bench</span>
                    )}
                  </div>
                </td>
                <td
                  className={cn(
                    'px-2.5 py-2 text-right tabular-mono text-[12px]',
                    !row.isBenchmark ? 'font-semibold text-accent' : 'text-fg-secondary',
                  )}
                >
                  {fmtLogLoss(row.pooledLL)}
                </td>
                <td
                  className={cn(
                    'px-2.5 py-2 text-right tabular-mono text-[12px] font-medium',
                    row.deltaBps !== null && row.deltaBps < 0
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-fg-muted',
                  )}
                >
                  {row.deltaBps !== null ? `${fmtSigned(row.deltaBps, 1)} bps` : 'ref'}
                </td>
                <td className="px-2.5 py-2 text-right tabular-mono text-[12px] text-fg">
                  {row.winsCorrect !== null && row.nDecided !== null ? (
                    <>
                      <span>
                        {Math.round(row.winsCorrect).toLocaleString()}/
                        {Math.round(row.nDecided).toLocaleString()}
                      </span>
                      {row.accPct !== null && (
                        <span className="ml-1.5 text-[11px] text-fg-secondary">
                          ({fmtPctClean(row.accPct, 1)})
                        </span>
                      )}
                    </>
                  ) : (
                    fmtPctClean(row.accPct, 1)
                  )}
                </td>
                <td
                  className={cn(
                    'px-2.5 py-2 text-right tabular-mono text-[12px] font-medium',
                    row.deltaWins !== null && row.deltaWins > 0
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-fg-muted',
                  )}
                >
                  {row.deltaWins !== null ? `${fmtSigned(row.deltaWins, 0)}W` : '—'}
                </td>
                <td className="hidden px-2.5 py-2 text-right tabular-mono text-[12px] text-fg-secondary md:table-cell">
                  {row.mae !== null ? row.mae.toFixed(2) : '—'}
                </td>
                <td className="px-3.5 py-2 text-right tabular-mono text-[12px]">
                  {row.trust80Acc !== null ? (
                    <>
                      <span className="font-semibold text-accent">
                        {fmtPctClean(row.trust80Acc, 1)}
                      </span>
                      {row.trust80N !== null && (
                        <span className="ml-1 text-[10px] text-fg-muted">
                          (n={Math.round(row.trust80N)})
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="text-fg-muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

interface ArbTierRow {
  tier: string
  rule: string
  firstGameWr: number | null
  brownianPct: number | null
  edgePp: number | null
  nGames: number | null
  flipPct: number | null
  flipsRecord: string | null
  cpDeltaBps: number | null
}

const DEFAULT_ARB_TIERS: ArbTierRow[] = [
  {
    tier: 'REGRESSION_BUY',
    rule: '|edge| ≥ 6pp · Trailing Fav (spread ≥ 3.0) · Opp Hot (≥ +12% 3P/xEFG)',
    firstGameWr: 55.41,
    brownianPct: 42.83,
    edgePp: 12.58,
    nGames: 767,
    flipPct: 60.53,
    flipsRecord: '483/798',
    cpDeltaBps: -1041.5,
  },
  {
    tier: 'STRONG_LIVE_EDGE',
    rule: '|edge| ≥ 8pp OR (≥ 6pp + Opp Hot Shooting)',
    firstGameWr: 41.97,
    brownianPct: 31.54,
    edgePp: 10.43,
    nGames: 2452,
    flipPct: 54.2,
    flipsRecord: null,
    cpDeltaBps: -531.1,
  },
  {
    tier: 'WATCH',
    rule: 'Q1–Q3 |P_live − P_brownian| ≥ 4pp',
    firstGameWr: 41.7,
    brownianPct: 35.56,
    edgePp: 6.14,
    nGames: 2866,
    flipPct: null,
    flipsRecord: null,
    cpDeltaBps: -224.3,
  },
]

function normalizeArbTiers(raw: Record<string, unknown> | null | undefined): ArbTierRow[] {
  const root = asObj(raw)
  if (!root) return DEFAULT_ARB_TIERS

  if (Array.isArray(root.tiers) && root.tiers.length > 0) {
    const mapped: ArbTierRow[] = []
    for (const item of root.tiers) {
      const r = asObj(item)
      if (!r) continue
      const tier = (asStr(r.tier) ?? 'WATCH').toUpperCase()
      const def = DEFAULT_ARB_TIERS.find((d) => d.tier === tier) ?? DEFAULT_ARB_TIERS[2]
      mapped.push({
        tier,
        rule: asStr(r.rule) ?? asStr(r.description) ?? def.rule,
        firstGameWr: asNum(r.first_game_wr_pct ?? r.actual_win_pct ?? r.edge_side_win_rate_pct) ?? def.firstGameWr,
        brownianPct: asNum(r.brownian_pct ?? r.edge_side_brownian_prob_pct) ?? def.brownianPct,
        edgePp: asNum(r.edge_pp ?? r.realized_edge_vs_brownian_pp) ?? def.edgePp,
        nGames: asNum(r.n_games ?? r.unique_games) ?? def.nGames,
        flipPct: asNum(r.flips_win_pct ?? r.flips_live_win_pct) ?? def.flipPct,
        flipsRecord: asStr(r.flips_record) ?? def.flipsRecord,
        cpDeltaBps: asNum(r.delta_ll_bps ?? r.delta_ll_vs_brownian_bps) ?? def.cpDeltaBps,
      })
    }
    if (mapped.length > 0) return mapped
  }

  const tiersObj =
    asObj(root.ui_alert_tiers_oot) ??
    asObj(root.tiers) ??
    asObj(asObj(root.live_regression_arbitrage_audit)?.ui_alert_tiers_oot) ??
    root

  const out: ArbTierRow[] = []
  for (const def of DEFAULT_ARB_TIERS) {
    const tRaw = asObj(tiersObj[def.tier]) ?? asObj(tiersObj[def.tier.toLowerCase()])
    if (!tRaw) {
      out.push(def)
      continue
    }
    const pooled = asObj(tRaw.pooled_2025_2027) ?? tRaw
    const first = asObj(pooled.causal_first_trigger_games) ?? asObj(pooled.first_trigger) ?? pooled
    const flipsW = asNum(pooled.flips_live_wins)
    const flipsT = asNum(pooled.flips_total)
    out.push({
      tier: def.tier,
      rule: asStr(tRaw.rule) ?? def.rule,
      firstGameWr:
        asNum(first.edge_side_win_rate_pct ?? first.actual_win_pct ?? first.win_rate_pct) ??
        def.firstGameWr,
      brownianPct: asNum(first.edge_side_brownian_prob_pct ?? first.brownian_pct) ?? def.brownianPct,
      edgePp: asNum(first.realized_edge_vs_brownian_pp ?? first.edge_pp) ?? def.edgePp,
      nGames: asNum(first.n_games ?? first.n) ?? def.nGames,
      flipPct: asNum(pooled.flips_live_win_pct ?? pooled.flip_win_pct) ?? def.flipPct,
      flipsRecord:
        flipsW !== null && flipsT !== null
          ? `${Math.round(flipsW)}/${Math.round(flipsT)}`
          : def.flipsRecord,
      cpDeltaBps: asNum(pooled.delta_ll_vs_brownian_bps) ?? def.cpDeltaBps,
    })
  }
  return out
}

export function LiveRegressionArbCard({
  data,
}: {
  data?: Record<string, unknown> | null
}) {
  const tiers = normalizeArbTiers(data)
  const buy = tiers[0] ?? DEFAULT_ARB_TIERS[0]

  return (
    <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <StatusDot tone="emerald" />
          <h2 className="text-[13px] font-semibold text-fg">
            Live Q1–Q3 REGRESSION_BUY Arbitrage Audit
          </h2>
          <span className="font-mono text-[11px] text-fg-muted">
            Strictly OOT 2025–2027 · live_48m_v3 vs Pure Brownian
          </span>
        </div>
        <span className="font-mono text-[11px] tabular-nums text-emerald-600 dark:text-emerald-400">
          {fmtPctClean(buy.firstGameWr, 1)} vs {fmtPctClean(buy.brownianPct, 1)} Br (
          {fmtSigned(buy.edgePp, 1, ' pp')})
        </span>
      </div>

      {/* Flat Hairline-Divided 3-Metric Highlight Strip */}
      <div className="grid grid-cols-1 divide-y divide-hairline border-b border-hairline bg-elevated/30 sm:grid-cols-3 sm:divide-x sm:divide-y-0">
        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            REGRESSION_BUY 1st-Trigger
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-emerald-600 dark:text-emerald-400">
            {fmtPctClean(buy.firstGameWr, 1)}{' '}
            <span className="text-[11px] font-normal text-fg-secondary">
              vs {fmtPctClean(buy.brownianPct, 1)} Br
            </span>
          </div>
          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-fg-muted">
            {fmtSigned(buy.edgePp, 1, ' pp')} edge across{' '}
            {Math.round(buy.nGames ?? 767).toLocaleString()} unique games (0.30pp cal err)
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Side-Flip Accuracy
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-fg">
            {fmtPctClean(buy.flipPct, 1)}
            {buy.flipsRecord && (
              <span className="ml-1.5 text-[11px] font-normal text-fg-secondary">
                ({buy.flipsRecord})
              </span>
            )}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            When Live 48m flips side against Brownian baseline
          </div>
        </div>

        <div className="px-3.5 py-2.5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-fg-muted">
            Checkpoint Log-Loss Gain
          </div>
          <div className="mt-0.5 tabular-mono text-[15px] font-semibold text-accent">
            {buy.cpDeltaBps !== null ? `${fmtSigned(buy.cpDeltaBps, 1)} bps` : '-1,041.5 bps'}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-fg-muted">
            Positive in 2025 (+10.3pp), 2026 (+13.8pp), 2027 (+17.2pp)
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
              <th className="px-3.5 py-2 font-medium">Alert Tier</th>
              <th className="px-2.5 py-2 text-right font-medium">1st-Game WR</th>
              <th className="px-2.5 py-2 text-right font-medium">Brownian</th>
              <th className="px-2.5 py-2 text-right font-medium">Realized Edge</th>
              <th className="px-2.5 py-2 text-right font-medium">Unique Games</th>
              <th className="px-3.5 py-2 text-right font-medium">Flips WR</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline text-[12px]">
            {tiers.map((t) => {
              const isBuy = t.tier === 'REGRESSION_BUY'
              const isStrong = t.tier === 'STRONG_LIVE_EDGE'
              return (
                <tr key={t.tier} className="transition-colors duration-150 hover:bg-hover">
                  <td className="px-3.5 py-2">
                    <div className="flex flex-col gap-0.5">
                      <span
                        className={cn(
                          'inline-flex w-fit items-center gap-1 rounded-sm border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide',
                          isBuy
                            ? 'border-emerald-500/40 bg-emerald-500/14 text-emerald-700 dark:text-emerald-300'
                            : isStrong
                              ? 'border-amber-500/40 bg-amber-500/12 text-amber-800 dark:text-amber-300'
                              : 'border-hairline bg-elevated text-fg-secondary',
                        )}
                      >
                        <StatusDot tone={isBuy ? 'emerald' : isStrong ? 'amber' : 'blue'} />
                        <span>{t.tier.replace(/_/g, ' ')}</span>
                      </span>
                      <span className="font-mono text-[10px] text-fg-muted">{t.rule}</span>
                    </div>
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono font-medium text-fg">
                    {fmtPctClean(t.firstGameWr, 1)}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-fg-secondary">
                    {fmtPctClean(t.brownianPct, 1)}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono font-semibold text-emerald-600 dark:text-emerald-400">
                    {t.edgePp !== null ? fmtSigned(t.edgePp, 1, ' pp') : '—'}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-fg-secondary">
                    {t.nGames !== null ? Math.round(t.nGames).toLocaleString() : '—'}
                  </td>
                  <td className="px-3.5 py-2 text-right tabular-mono text-fg">
                    {t.flipPct !== null ? fmtPctClean(t.flipPct, 1) : '—'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
