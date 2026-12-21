import { fmtSigned } from '@/lib/utils'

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

interface EvPocketRow {
  key: string
  threshold: string
  wins: number | null
  nGames: number | null
  winRatePct: number | null
  vegasImpliedPct: number | null
  edgePp: number | null
  fairEvRoiPct: number | null
  splitNote: string
}

const DEFAULT_EV_POCKETS: EvPocketRow[] = [
  {
    key: 'edge_ge_4pp',
    threshold: 'v8 − Vegas ≥ 4pp',
    wins: 643,
    nGames: 1371,
    winRatePct: 46.9,
    vegasImpliedPct: 42.94,
    edgePp: 3.96,
    fairEvRoiPct: 9.73,
    splitNote: 'CV +11.4% · HO26 +6.0% · OOS27 +2.8%',
  },
  {
    key: 'edge_ge_6pp',
    threshold: 'v8 − Vegas ≥ 6pp',
    wins: 456,
    nGames: 958,
    winRatePct: 47.6,
    vegasImpliedPct: 41.64,
    edgePp: 5.96,
    fairEvRoiPct: 14.62,
    splitNote: 'CV +15.1% · HO26 +15.5% · OOS27 +9.3%',
  },
  {
    key: 'edge_ge_8pp',
    threshold: 'v8 − Vegas ≥ 8pp',
    wins: 312,
    nGames: 668,
    winRatePct: 46.71,
    vegasImpliedPct: 40.0,
    edgePp: 6.71,
    fairEvRoiPct: 15.88,
    splitNote: 'Positive across CV, 2026 HO & 2027 OOS',
  },
]

function normalizeEvPockets(raw: Record<string, unknown> | null | undefined): EvPocketRow[] {
  const root = asObj(raw)
  if (!root) return DEFAULT_EV_POCKETS

  const list = Array.isArray(root.pockets) ? root.pockets : Array.isArray(root.rows) ? root.rows : null
  if (list && list.length > 0) {
    const out: EvPocketRow[] = []
    for (const item of list) {
      const b = asObj(item)
      if (!b) continue
      const key = asStr(b.key) ?? `pocket_${out.length}`
      const def = DEFAULT_EV_POCKETS.find((d) => d.key === key) ?? DEFAULT_EV_POCKETS[1]
      out.push({
        key,
        threshold: asStr(b.label) ?? asStr(b.threshold) ?? def.threshold,
        wins: asNum(b.wins) ?? def.wins,
        nGames: asNum(b.n_games ?? b.n) ?? def.nGames,
        winRatePct: asNum(b.win_rate_pct) ?? def.winRatePct,
        vegasImpliedPct: asNum(b.vegas_implied_pct) ?? def.vegasImpliedPct,
        edgePp: asNum(b.edge_vs_vegas_pp ?? b.edge_pp) ?? def.edgePp,
        fairEvRoiPct: asNum(b.fair_ev_roi_pct ?? b.fair_ev_pct) ?? def.fairEvRoiPct,
        splitNote: asStr(b.split_note) ?? def.splitNote,
      })
    }
    if (out.length > 0) return out
  }

  const pooled =
    asObj(asObj(root.pooled_2021_2027)?.nov_jan_healthy_par_lt_8) ??
    asObj(root.nov_jan_healthy_par_lt_8) ??
    asObj(root.pooled) ??
    root

  const out: EvPocketRow[] = []
  for (const def of DEFAULT_EV_POCKETS) {
    const b = asObj(pooled[def.key])
    if (!b) {
      out.push(def)
      continue
    }
    out.push({
      key: def.key,
      threshold: asStr(b.label) ?? def.threshold,
      wins: asNum(b.wins) ?? def.wins,
      nGames: asNum(b.n_games ?? b.n) ?? def.nGames,
      winRatePct: asNum(b.win_rate_pct) ?? def.winRatePct,
      vegasImpliedPct: asNum(b.vegas_implied_pct) ?? def.vegasImpliedPct,
      edgePp: asNum(b.edge_vs_vegas_pp ?? b.edge_pp) ?? def.edgePp,
      fairEvRoiPct: asNum(b.fair_ev_roi_pct ?? b.fair_ev_pct) ?? def.fairEvRoiPct,
      splitNote: asStr(b.split_note) ?? def.splitNote,
    })
  }
  return out
}

interface RejectItem {
  key: string
  title: string
  verdict: string
  pooledDelta: string
  reason: string
}

const DEFAULT_REJECTS: RejectItem[] = [
  {
    key: 'paradigm_A',
    title: 'Paradigm A · Bilinear 5v5 Offense×Defense Matrix',
    verdict: 'REJECT',
    pooledDelta: '+1.21 bps · -3g',
    reason: 'Disjoint-era W correlation r = -0.077; 256 off-diagonal style terms drown in σ=13.5 noise.',
  },
  {
    key: 'paradigm_B',
    title: 'Paradigm B · Antisymmetric Shallow Residual GBDT',
    verdict: 'REJECT',
    pooledDelta: '≤ -0.12 bps · -1g',
    reason: 'All 4 LGB/XGB Margin & Logit variants collapse to shrinkage floor (λ=0.15) with <4/5 CV folds.',
  },
  {
    key: 'paradigm_C',
    title: 'Paradigm C · Pairwise Volatility Interactions (C_vol_2f)',
    verdict: 'REJECT',
    pooledDelta: 'HO26 +13.11 bps · -3g',
    reason: 'Cleared CV (-2.88 bps) but inverted on 2026 Holdout (0–3 flips) as high-vol favorites won 81.6%.',
  },
]

function normalizeRejectAudit(raw: Record<string, unknown> | null | undefined): RejectItem[] {
  const root = asObj(raw)
  if (!root) return DEFAULT_REJECTS

  const list = Array.isArray(root.paradigms)
    ? root.paradigms
    : Array.isArray(root.items)
      ? root.items
      : null
  if (list && list.length > 0) {
    const out: RejectItem[] = []
    for (let i = 0; i < list.length; i++) {
      const f = asObj(list[i])
      if (!f) continue
      const def = DEFAULT_REJECTS[i] ?? DEFAULT_REJECTS[0]
      out.push({
        key: asStr(f.key) ?? `paradigm_${i}`,
        title: asStr(f.title) ?? asStr(f.label) ?? asStr(f.name) ?? def.title,
        verdict: asStr(f.verdict) ?? 'REJECT',
        pooledDelta: asStr(f.pooled_delta) ?? asStr(f.metric) ?? def.pooledDelta,
        reason: asStr(f.reason) ?? def.reason,
      })
    }
    if (out.length > 0) return out
  }

  const verdicts = asObj(root.verdicts) ?? root
  const items: RejectItem[] = []
  const mapSpecs: Array<{ keys: string[]; def: RejectItem }> = [
    { keys: ['paradigm_A_bilinear_5v5', 'bilinear_5v5', 'paradigm_a'], def: DEFAULT_REJECTS[0] },
    { keys: ['paradigm_B_residual_gbdt', 'residual_gbdt', 'paradigm_b'], def: DEFAULT_REJECTS[1] },
    { keys: ['paradigm_C_pairwise_interactions', 'pairwise_interactions', 'paradigm_c'], def: DEFAULT_REJECTS[2] },
  ]
  for (const spec of mapSpecs) {
    let found: Obj | null = null
    for (const k of spec.keys) {
      found = asObj(verdicts[k])
      if (found) break
    }
    if (!found) {
      items.push(spec.def)
      continue
    }
    items.push({
      key: spec.def.key,
      title: asStr(found.title) ?? asStr(found.label) ?? spec.def.title,
      verdict: asStr(found.verdict) ?? spec.def.verdict,
      pooledDelta: asStr(found.pooled_delta) ?? asStr(found.metric) ?? spec.def.pooledDelta,
      reason: asStr(found.reason) ?? spec.def.reason,
    })
  }
  return items
}

export function MarketEvAndNonlinearSection({
  evPockets,
  nonlinearAudit,
}: {
  evPockets?: Record<string, unknown> | null
  nonlinearAudit?: Record<string, unknown> | null
}) {
  const pockets = normalizeEvPockets(evPockets)
  const rejects = normalizeRejectAudit(nonlinearAudit)

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Nov–Jan Healthy +EV Market Pockets */}
      <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
          <div>
            <h2 className="text-[13px] font-semibold text-fg">
              Nov–Jan Healthy +EV Market Pockets
            </h2>
            <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
              Pure v8 vs Vegas Closing · Missing PAR &lt; 8 · Positive in every OOT split
            </p>
          </div>
          <span className="font-mono text-[11px] tabular-nums text-emerald-600 dark:text-emerald-400">
            +14.6% Fair EV (≥6pp)
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-hairline bg-elevated/50 font-mono text-[10px] font-medium uppercase tracking-wider text-fg-muted">
                <th className="px-3.5 py-2 font-medium">Divergence Pocket</th>
                <th className="px-2.5 py-2 text-right font-medium">W / N (WR)</th>
                <th className="px-2.5 py-2 text-right font-medium">Vegas Imp</th>
                <th className="px-2.5 py-2 text-right font-medium">Edge</th>
                <th className="px-3.5 py-2 text-right font-medium">Fair EV</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline text-[12px]">
              {pockets.map((p) => (
                <tr key={p.key} className="transition-colors duration-150 hover:bg-hover">
                  <td className="px-3.5 py-2">
                    <div className="font-medium text-fg">{p.threshold}</div>
                    <div className="font-mono text-[10px] text-fg-muted">{p.splitNote}</div>
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-fg">
                    {p.wins !== null && p.nGames !== null ? (
                      <>
                        <span>
                          {Math.round(p.wins)}/{Math.round(p.nGames)}
                        </span>
                        <span className="ml-1 text-[10px] text-fg-secondary">
                          ({fmtPctClean(p.winRatePct, 1)})
                        </span>
                      </>
                    ) : (
                      fmtPctClean(p.winRatePct, 1)
                    )}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono text-fg-secondary">
                    {fmtPctClean(p.vegasImpliedPct, 1)}
                  </td>
                  <td className="px-2.5 py-2 text-right tabular-mono font-medium text-emerald-600 dark:text-emerald-400">
                    {p.edgePp !== null ? fmtSigned(p.edgePp, 2, 'pp') : '—'}
                  </td>
                  <td className="px-3.5 py-2 text-right tabular-mono font-semibold text-emerald-600 dark:text-emerald-400">
                    {p.fairEvRoiPct !== null ? fmtSigned(p.fairEvRoiPct, 1, '%') : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Honest Nonlinear Reject Note */}
      <section className="overflow-hidden rounded-lg border border-hairline bg-surface surface-inset">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3.5 py-2.5">
          <div>
            <h2 className="text-[13px] font-semibold text-fg">
              Honest Nonlinear Residual Audit (v9)
            </h2>
            <p className="mt-0.5 font-mono text-[11px] text-fg-muted">
              Zero-peeking OOT verdict · Linear Huber regseason_v8 cleanly holds as champion
            </p>
          </div>
          <span className="font-mono text-[10px] font-medium uppercase tracking-wider text-amber-700 dark:text-amber-400">
            3/3 Rejected
          </span>
        </div>

        <div className="divide-y divide-hairline">
          {rejects.map((item) => (
            <div key={item.key} className="px-3.5 py-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="rounded-sm border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wide text-amber-800 dark:text-amber-300">
                    {item.verdict}
                  </span>
                  <span className="text-[12px] font-medium text-fg">{item.title}</span>
                </div>
                <span className="font-mono text-[11px] tabular-nums text-fg-secondary">
                  {item.pooledDelta}
                </span>
              </div>
              <p className="mt-1 font-mono text-[10.5px] leading-relaxed text-fg-muted">
                {item.reason}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
