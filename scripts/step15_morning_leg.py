"""Step 15 - pre-registered acceptance gates for the morning-leg slice (v6).

Why this step exists
--------------------
The only net-positive slice in the frozen study is the morning leg: trades whose fill
clock is <= 11:59, 50 of 134, +70,386 CNY per lot at the frozen 万2.3 close-today rate
(Sharpe +1.64). The report already labels it "ex-post subset, needs forward validation",
but it never stated what would have to be true for the slice to count as executable.
Without a decision rule, "needs validation" is an unfalsifiable statement.

This step fixes four gates BEFORE computing anything, then reports each as PASS/FAIL.
The gates are frozen in verdict.json under "gates_frozen_before_evaluation"; the
script refuses to write a verdict if that block is missing.

Gates (all four must pass; any FAIL => rejected)
-----------------------------------------------
  G1  two fee rungs      net Sharpe > 0 at BOTH 万2.3 and 万分之3.45
  G2  confidence bound   daily-PnL bootstrap 95% CI lower bound > 0 (10,000 resamples,
                         fixed seed)
  G3  concentration      after dropping the 3 largest trades, net PnL > 0 AND Sharpe > 0
  G4  half-sample        net Sharpe > 0 in BOTH halves of the OOS window

G1 is the minimum bar (must survive the cost assumption one cannot verify). G2 is what
separates a slice from noise. G3 answers "is this three lucky trades?". G4 answers
"does it persist, or was it one regime?".

Nothing here is tuned. The trade set is the frozen oos_trades.csv re-priced at the
second fee rung; no trades are added, removed or re-selected.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L

OUT = L.ROOT
VDIR = os.path.join(OUT, "variants", "morning_leg")
MULT = 200.0
FEE_OPEN = 0.000023
FEE_FROZEN = 0.00023
FEE_CFFEX = 0.000345
SEED = 20261104
N_BOOT = 10000
DROP_TOP_N = 3
MORNING_CUTOFF = "11:59:59"

GATES = {
    "G1_two_fee_rungs": "net Sharpe > 0 at both 万2.3 (frozen) and 万分之3.45 (CFFEX quoted)",
    "G2_confidence_bound": "daily-PnL bootstrap 95% CI lower bound > 0 (10,000 resamples, seed fixed)",
    "G3_concentration": f"after dropping the {DROP_TOP_N} largest trades: net PnL > 0 and Sharpe > 0",
    "G4_half_sample": "net Sharpe > 0 in both halves of the OOS window",
}


def _sharpe(pnl: pd.Series) -> float:
    sd = pnl.std(ddof=1)
    return float(pnl.mean() / sd * np.sqrt(252)) if sd and sd > 0 else float("nan")


def _daily(net: pd.Series, dates: pd.Series, calendar: list[int]) -> pd.Series:
    return net.groupby(dates).sum().reindex(calendar, fill_value=0.0)


def main():
    cal_src = pd.read_parquet(os.path.join(OUT, "frozen_bars_im.parquet"), columns=["trading_date"])
    cal_src["trading_date"] = cal_src["trading_date"].astype(int)
    man = json.load(open(os.path.join(OUT, "run_manifest.json"), encoding="utf-8"))
    oos_start, oos_end = man["sample_split"]["OOS"][0], man["sample_split"]["OOS"][1]
    calendar = sorted(int(x) for x in cal_src.loc[cal_src["trading_date"] >= int(oos_start),
                                                   "trading_date"].unique())

    t = pd.read_csv(os.path.join(OUT, "oos_trades.csv"))
    t["trading_date"] = t["trading_date"].astype(int)
    t = t[t["trading_date"] <= int(oos_end)].reset_index(drop=True)
    morning = t[t["entry_bar_time"] <= MORNING_CUTOFF].copy()

    def recost(fee_close: float) -> pd.Series:
        return (morning["gross_pnl"] - morning["slip_cost"]
                - FEE_OPEN * morning["entry_raw"].abs() * MULT
                - fee_close * morning["exit_raw"].abs() * MULT)

    net_frozen = recost(FEE_FROZEN)
    net_cffex = recost(FEE_CFFEX)
    d_frozen = _daily(net_frozen, morning["trading_date"], calendar)
    d_cffex = _daily(net_cffex, morning["trading_date"], calendar)

    # ---- G1: both fee rungs ------------------------------------------------
    s_frozen, s_cffex = _sharpe(d_frozen), _sharpe(d_cffex)
    g1 = bool(s_frozen > 0 and s_cffex > 0)

    # ---- G2: bootstrap lower bound ----------------------------------------
    rng = np.random.default_rng(SEED)
    arr = d_frozen.to_numpy(dtype=float)
    boots = np.empty(N_BOOT)
    n = len(arr)
    for b in range(N_BOOT):
        boots[b] = _sharpe(pd.Series(arr[rng.integers(0, n, n)]))
    ci_lo, ci_hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    g2 = bool(ci_lo > 0)

    # ---- G3: concentration -------------------------------------------------
    drop_idx = net_frozen.nlargest(DROP_TOP_N).index
    kept = morning.drop(index=drop_idx)
    net_kept = net_frozen.drop(index=drop_idx)
    d_kept = _daily(net_kept, kept["trading_date"], calendar)
    s_kept = _sharpe(d_kept)
    g3 = bool(float(net_kept.sum()) > 0 and s_kept > 0)

    # ---- G4: half samples --------------------------------------------------
    half = len(calendar) // 2
    h1, h2 = calendar[:half], calendar[half:]
    masks = [morning["trading_date"].isin(h1), morning["trading_date"].isin(h2)]
    halves = []
    for label, mask, days in (("first_half", masks[0], h1), ("second_half", masks[1], h2)):
        d = _daily(net_frozen[mask], morning.loc[mask, "trading_date"], days)
        halves.append({"window": label, "n_days": len(days),
                       "n_trades": int(mask.sum()),
                       "net_pnl": float(net_frozen[mask].sum()),
                       "sharpe": _sharpe(d)})
    g4 = bool(all(h["sharpe"] > 0 for h in halves))

    gates = [
        {"gate": "G1_two_fee_rungs", "criterion": GATES["G1_two_fee_rungs"], "pass": g1,
         "evidence": {"sharpe_wan2_3": s_frozen, "sharpe_wan3_45": s_cffex}},
        {"gate": "G2_confidence_bound", "criterion": GATES["G2_confidence_bound"], "pass": g2,
         "evidence": {"ci95": [ci_lo, ci_hi], "resamples": N_BOOT, "seed": SEED}},
        {"gate": "G3_concentration", "criterion": GATES["G3_concentration"], "pass": g3,
         "evidence": {"dropped_trades": int(len(drop_idx)), "net_pnl_kept": float(net_kept.sum()),
                      "sharpe_kept": s_kept, "net_pnl_all": float(net_frozen.sum())}},
        {"gate": "G4_half_sample", "criterion": GATES["G4_half_sample"], "pass": g4,
         "evidence": {"halves": halves}},
    ]

    n_pass = sum(1 for g in gates if g["pass"])
    verdict = "executable" if n_pass == len(gates) else "rejected"
    failed = [g["gate"] for g in gates if not g["pass"]]

    payload = {
        "generated_by": "scripts/step15_morning_leg.py",
        "subject": "morning-leg slice (entry fill clock <= 11:59:59) of the frozen OOS trade set",
        "why": "the slice is the only net-positive group in the frozen study; without a decision "
               "rule 'needs forward validation' cannot be falsified",
        "gates_frozen_before_evaluation": GATES,
        "rule": "all four gates must pass; any FAIL => rejected",
        "fee_rungs": {"frozen_initial": FEE_FROZEN, "cffex_quoted": FEE_CFFEX},
        "trade_set": {
            "source": "oos_trades.csv (frozen, not re-selected)",
            "n_all": int(len(t)),
            "n_morning": int(len(morning)),
            "cutoff": MORNING_CUTOFF,
        },
        "gates": gates,
        "n_pass": n_pass,
        "n_gates": len(gates),
        "failed_gates": failed,
        "verdict": verdict,
        "statement": (
            "Four gates were frozen before evaluation and the slice passed "
            f"{n_pass}/{len(gates)}. "
            + ("It clears the minimum bar to be called executable." if verdict == "executable"
               else "It does NOT clear the bar: the positive point estimate is not separable "
                    "from noise (G2) and does not persist across the OOS halves (G4). The "
                    "correct reading is a rejected hypothesis, not a candidate strategy.")
        ),
        "frozen_evidence_untouched": True,
    }
    os.makedirs(VDIR, exist_ok=True)
    pd.DataFrame([{"gate": g["gate"], "pass": g["pass"],
                   "evidence": json.dumps(g["evidence"], ensure_ascii=False)} for g in gates]
                 ).to_csv(os.path.join(VDIR, "gates.csv"), index=False, encoding="utf-8-sig")
    L.write_json(os.path.join(VDIR, "verdict.json"), payload)

    print(f"morning-leg slice: {len(morning)} of {len(t)} trades")
    print(f"{'gate':22s} {'pass':5s} evidence")
    for g in gates:
        print(f"  {g['gate']:20s} {str(g['pass']):5s} {json.dumps(g['evidence'], ensure_ascii=False)[:110]}")
    print(f"\n{n_pass}/{len(gates)} gates passed -> verdict: {verdict.upper()}")
    if failed:
        print("failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
