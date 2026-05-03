"""
성과 지표 계산 모듈 — Sharpe, MDD, Recovery Factor, 파산 확률 등
"""
import numpy as np
import pandas as pd
from config.settings import INITIAL_CAPITAL


def compute_sharpe(returns: pd.Series, periods_per_year: int = 252 * 390) -> float:
    """
    연율화 Sharpe Ratio 계산 (1분봉 기준 연간 바 수 = 252일 × 390분).
    표준편차 0 방지를 위해 1e-9 추가.
    """
    if len(returns) < 2:
        return 0.0
    mean_r = returns.mean()
    std_r  = returns.std() + 1e-9
    return float((mean_r / std_r) * np.sqrt(periods_per_year))


def compute_max_drawdown(equity: pd.Series) -> float:
    """최대 낙폭(MDD) — 0~1 사이 소수로 반환."""
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / (roll_max + 1e-9)
    return float(abs(drawdown.min()))


def compute_recovery_factor(total_pnl: float, mdd: float, capital: float) -> float:
    """Recovery Factor = 총 수익 / (MDD × 초기 자본)."""
    denominator = mdd * capital + 1e-9
    return float(total_pnl / denominator)


def compute_profit_factor(trades_pnl: pd.Series) -> float:
    """Profit Factor = 총 이익 / 총 손실."""
    gross_profit = trades_pnl[trades_pnl > 0].sum()
    gross_loss   = abs(trades_pnl[trades_pnl < 0].sum()) + 1e-9
    return float(gross_profit / gross_loss)


def compute_win_rate(trades_pnl: pd.Series) -> float:
    if len(trades_pnl) == 0:
        return 0.0
    return float((trades_pnl > 0).mean())


def compute_expectancy(trades_pnl: pd.Series) -> float:
    """기댓값 = 평균 수익 per 거래 ($)."""
    if len(trades_pnl) == 0:
        return 0.0
    return float(trades_pnl.mean())


def compute_all_metrics(result: dict) -> dict:
    """
    run_backtest() 반환 딕셔너리를 받아 추가 지표를 계산하여 병합 반환.
    세션별 성과 비교, 보고서 출력에 사용.
    """
    trades_pnl = result["trades"]["PnL"] if len(result["trades"]) > 0 else pd.Series(dtype=float)

    metrics = {
        "sharpe":          result["sharpe"],
        "mdd":             result["mdd"],
        "recovery_factor": result["recovery_factor"],
        "total_return_pct": result["total_return"] * 100,
        "win_rate_pct":    result["win_rate"] * 100,
        "total_trades":    result["total_trades"],
        "profit_factor":   compute_profit_factor(trades_pnl),
        "expectancy_usd":  compute_expectancy(trades_pnl),
        "gross_profit":    result["gross_profit"],
        "gross_loss":      result["gross_loss"],
    }
    return metrics


# ─── 세션별 성과 분리 집계 ──────────────────────────────────────────────────

def split_metrics_by_session(
    trades_df: pd.DataFrame,
    equity: pd.Series,  # noqa: ARG001 — 향후 equity-curve 기반 세션 분석 예정
) -> dict[str, dict]:
    """
    거래 진입 시각 기준으로 런던/뉴욕 세션 성과를 분리 계산.
    trades_df: engine.py 반환 형식 (EntryTime, PnL 컬럼 사용)
    """
    from datetime import time as dtime

    if "EntryTime" not in trades_df.columns or len(trades_df) == 0:
        return {"london": {}, "ny": {}, "all": {}}

    entry_utc  = pd.to_datetime(trades_df["EntryTime"], utc=True)
    entry_time = entry_utc.dt.time

    london_mask = (entry_time >= dtime(8, 0)) & (entry_time < dtime(13, 30))
    ny_mask     = (entry_time >= dtime(13, 30)) & (entry_time < dtime(21, 0))

    def _metrics_from_trades(pnl: pd.Series) -> dict:
        if len(pnl) == 0:
            return {"total_trades": 0, "win_rate_pct": 0.0,
                    "expectancy_usd": 0.0, "profit_factor": 0.0}
        return {
            "total_trades":   len(pnl),
            "win_rate_pct":   compute_win_rate(pnl) * 100,
            "expectancy_usd": compute_expectancy(pnl),
            "profit_factor":  compute_profit_factor(pnl),
            "gross_pnl":      float(pnl.sum()),
        }

    return {
        "london": _metrics_from_trades(trades_df.loc[london_mask, "PnL"]),
        "ny":     _metrics_from_trades(trades_df.loc[ny_mask, "PnL"]),
        "all":    _metrics_from_trades(trades_df["PnL"]),
    }
