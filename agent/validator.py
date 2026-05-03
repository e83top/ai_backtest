"""
검증 모듈 — Walk-Forward Analysis + Monte Carlo Simulation
"""
import numpy as np
import pandas as pd
from typing import Optional

from config.settings import (
    WF_TRAIN_RATIO, WF_VALIDATE_RATIO, WF_TEST_RATIO,
    N_MONTE_CARLO, BANKRUPTCY_THRESHOLD, INITIAL_CAPITAL,
)
from strategy.mnq_strategy import MNQStrategy
from backtest.engine import run_backtest
from backtest.metrics import compute_all_metrics


# ─── Walk-Forward Analysis ────────────────────────────────────────────────

def walk_forward_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    데이터를 훈련/검증/테스트 구간으로 순차 분리.
    시계열 순서 엄수 — 미래 데이터 누출(Look-ahead Bias) 차단.
    """
    n = len(df)
    train_end    = int(n * WF_TRAIN_RATIO)
    validate_end = int(n * (WF_TRAIN_RATIO + WF_VALIDATE_RATIO))

    train    = df.iloc[:train_end]
    validate = df.iloc[train_end:validate_end]
    test     = df.iloc[validate_end:]

    print(f"[validator] Walk-Forward 분할:")
    print(f"  훈련:   {len(train):,} 바  ({train.index[0]} ~ {train.index[-1]})")
    print(f"  검증:   {len(validate):,} 바  ({validate.index[0]} ~ {validate.index[-1]})")
    print(f"  테스트: {len(test):,} 바  ({test.index[0]} ~ {test.index[-1]})")

    return train, validate, test


def run_walk_forward(
    df: pd.DataFrame,
    best_params: dict,
) -> dict:
    """
    최적 파라미터로 훈련/검증/테스트 구간 각각 백테스트 후 성과 비교.
    검증 대비 테스트 Sharpe 낙폭이 50% 초과 시 과적합 경고.
    """
    train, validate, test = walk_forward_split(df)
    strategy = MNQStrategy(best_params)

    results = {}
    for name, segment in [("train", train), ("validate", validate), ("test", test)]:
        raw = run_backtest(segment, strategy)
        results[name] = compute_all_metrics(raw)

    # 과적합 판정
    sharpe_validate = results["validate"]["sharpe"]
    sharpe_test     = results["test"]["sharpe"]
    overfit_flag = (
        sharpe_validate > 0 and
        sharpe_test < sharpe_validate * 0.5
    )

    results["overfit_warning"] = overfit_flag
    if overfit_flag:
        print(f"[validator] ⚠️ 과적합 경고: 검증 Sharpe={sharpe_validate:.2f} → 테스트 Sharpe={sharpe_test:.2f}")

    return results


# ─── Monte Carlo Simulation ───────────────────────────────────────────────

def monte_carlo_simulation(
    trades_pnl: pd.Series,
    n_simulations: int = N_MONTE_CARLO,
    capital: float = INITIAL_CAPITAL,
) -> dict:
    """
    거래 PnL을 N회 무작위 셔플하여 파산 확률 및 MDD 분포 산출.

    파산 기준: 자본이 초기 자본의 50% 이하로 감소.
    파산 확률 5% 초과 시 전략 기각 권고.
    """
    if len(trades_pnl) < 5:
        return {"bankruptcy_prob": 1.0, "mdd_p50": 0.0, "mdd_p95": 0.0, "rejected": True}

    pnl_arr       = trades_pnl.values
    bankruptcy_count = 0
    mdd_list      = []

    rng = np.random.default_rng(seed=42)

    for _ in range(n_simulations):
        shuffled = rng.permutation(pnl_arr)
        equity   = capital + np.cumsum(shuffled)

        # 최대 낙폭 계산
        roll_max = np.maximum.accumulate(equity)
        dd       = (equity - roll_max) / (roll_max + 1e-9)
        mdd_sim  = abs(dd.min())
        mdd_list.append(mdd_sim)

        # 파산 판정 (자본 50% 이하)
        if equity.min() <= capital * 0.5:
            bankruptcy_count += 1

    mdd_arr          = np.array(mdd_list)
    bankruptcy_prob  = bankruptcy_count / n_simulations
    rejected         = bankruptcy_prob > BANKRUPTCY_THRESHOLD

    result = {
        "bankruptcy_prob": float(bankruptcy_prob),
        "mdd_p50":         float(np.percentile(mdd_arr, 50)),
        "mdd_p95":         float(np.percentile(mdd_arr, 95)),
        "mdd_p99":         float(np.percentile(mdd_arr, 99)),
        "mdd_mean":        float(mdd_arr.mean()),
        "rejected":        rejected,
        "n_simulations":   n_simulations,
    }

    status = "❌ 기각" if rejected else "✅ 통과"
    print(f"\n[validator] Monte Carlo ({n_simulations:,}회) 결과 {status}")
    print(f"  파산 확률: {bankruptcy_prob*100:.1f}%  (기준: {BANKRUPTCY_THRESHOLD*100:.0f}%)")
    print(f"  MDD P50={result['mdd_p50']*100:.1f}%  P95={result['mdd_p95']*100:.1f}%")

    return result


def full_validation(
    df: pd.DataFrame,
    best_params: dict,
) -> dict:
    """
    Walk-Forward + Monte Carlo를 순차 실행하여 최종 검증 보고서 반환.
    """
    wf_results = run_walk_forward(df, best_params)

    # 테스트 구간 거래 기록으로 Monte Carlo 실행
    strategy = MNQStrategy(best_params)
    _, _, test_df = walk_forward_split(df)
    test_raw   = run_backtest(test_df, strategy)
    trades_pnl = test_raw["trades"]["PnL"] if len(test_raw["trades"]) > 0 else pd.Series(dtype=float)

    mc_results = monte_carlo_simulation(trades_pnl)

    return {
        "walk_forward":  wf_results,
        "monte_carlo":   mc_results,
        "final_verdict": "PASS" if not mc_results["rejected"] and not wf_results["overfit_warning"] else "FAIL",
    }
