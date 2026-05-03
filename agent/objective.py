"""
Optuna 목적 함수 — Sharpe × Recovery / MDD 극대화
"""
import optuna
import pandas as pd

from config.settings import PARAM_SPACE
from strategy.mnq_strategy import MNQStrategy
from backtest.engine import run_backtest


def build_params(trial: optuna.Trial) -> dict:
    """PARAM_SPACE 정의를 읽어 Trial 파라미터 딕셔너리 생성."""
    params = {}
    for name, spec in PARAM_SPACE.items():
        kind = spec[0]
        if kind == "float":
            kwargs = spec[3] if len(spec) > 3 else {}
            params[name] = trial.suggest_float(name, spec[1], spec[2], **kwargs)
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec[1])
    return params


def objective(trial: optuna.Trial, df: pd.DataFrame) -> float:
    """
    목적 함수: Reward = (Sharpe × Recovery Factor) / MDD

    조기 종료 조건:
      - 거래 수 10 미만: 샘플 부족 → -inf
      - MDD 0: 실질 거래 없음 → -inf
    """
    params   = build_params(trial)
    strategy = MNQStrategy(params)
    result   = run_backtest(df, strategy)

    # 유효하지 않은 결과 처리
    if result["total_trades"] < 5:
        raise optuna.exceptions.TrialPruned()
    if result["mdd"] < 1e-6:
        return float("-inf")

    reward = (result["sharpe"] * result["recovery_factor"]) / result["mdd"]

    # Pruner에 중간 성과 보고 (30거래 기준으로 평가)
    trial.report(reward, step=result["total_trades"])
    if trial.should_prune():
        raise optuna.exceptions.TrialPruned()

    return reward
