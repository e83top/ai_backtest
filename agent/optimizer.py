"""
Optuna 최적화 엔진 — TPESampler + MedianPruner
"""
import optuna
import pandas as pd
from functools import partial
from typing import Optional

from config.settings import N_TRIALS
from agent.objective import objective


def create_study(study_name: str = "mnq_backtest") -> optuna.Study:
    """
    TPESampler(베이지안) + MedianPruner(조기종료) 조합 Study 생성.
    파라미터 간 상관관계 학습을 위해 multivariate=True 사용.
    """
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=50,       # 첫 50 trial은 랜덤 탐색 (공간 커버리지 확보)
        multivariate=True,         # 파라미터 간 상관관계 반영
        constant_liar=True,        # 병렬 Trial 시 중복 탐색 방지
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=20,       # 첫 20 trial은 pruning 면제
        n_warmup_steps=30,         # 최소 30 거래 후 판정 시작
        interval_steps=10,         # 10 거래마다 재평가
    )
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )
    return study


def run_optimization(
    df: pd.DataFrame,
    n_trials: int = N_TRIALS,
    n_jobs: int = 1,
    study: Optional[optuna.Study] = None,
    show_progress: bool = True,
) -> optuna.Study:
    """
    최적화 실행 후 완료된 Study 반환.

    Args:
        df:            지표 계산 완료된 데이터프레임
        n_trials:      최적화 반복 횟수
        n_jobs:        병렬 실행 수 (-1 = CPU 코어 전부 사용)
        study:         기존 Study 이어서 실행할 경우 전달
        show_progress: tqdm 진행 바 표시 여부
    """
    if study is None:
        study = create_study()

    obj_fn = partial(objective, df=df)

    optuna.logging.set_verbosity(
        optuna.logging.INFO if show_progress else optuna.logging.WARNING
    )

    study.optimize(
        obj_fn,
        n_trials=n_trials,
        n_jobs=n_jobs,
        show_progress_bar=show_progress,
        catch=(Exception,),           # 개별 Trial 오류가 전체를 멈추지 않도록
    )

    return study


def get_best_params(study: optuna.Study) -> dict:
    """최적 파라미터 딕셔너리 반환 (완료 Trial이 없으면 빈 딕셔너리)."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return {}
    return study.best_params


def print_optimization_summary(study: optuna.Study) -> None:
    """최적화 결과 요약 출력."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]

    print("\n" + "="*50)
    print("  Optuna 최적화 결과 요약")
    print("="*50)
    print(f"  완료 Trial : {len(completed)}")
    print(f"  Pruned     : {len(pruned)}")
    if completed:
        print(f"  최고 보상  : {study.best_value:.4f}")
        print(f"  최적 파라미터:")
        for k, v in study.best_params.items():
            print(f"    {k:20s} = {v}")
    print("="*50 + "\n")
