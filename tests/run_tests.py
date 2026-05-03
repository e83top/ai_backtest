# -*- coding: utf-8 -*-
"""
MNQ 백테스팅 에이전트 - 전체 통합 테스트 러너
실행: python tests/run_tests.py
"""
import sys
import io
import traceback
import time
from pathlib import Path

# Windows 터미널 UTF-8 출력 강제
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# 프로젝트 루트를 sys.path에 추가
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from tests.make_dummy_data import make_mnq_dummy

# ─── 테스트 유틸 ────────────────────────────────────────────
PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️  WARN"
results = []

def test(name: str):
    """테스트 데코레이터."""
    def decorator(fn):
        def wrapper():
            start = time.time()
            try:
                fn()
                elapsed = time.time() - start
                results.append((PASS, name, f"{elapsed:.2f}s", ""))
                print(f"  {PASS}  {name}  ({elapsed:.2f}s)")
            except AssertionError as e:
                results.append((FAIL, name, "", str(e)))
                print(f"  {FAIL}  {name}")
                print(f"         → {e}")
            except Exception as e:
                results.append((FAIL, name, "", f"{type(e).__name__}: {e}"))
                print(f"  {FAIL}  {name}")
                print(f"         → {type(e).__name__}: {e}")
                traceback.print_exc()
        return wrapper
    return decorator


# ─── 가상 데이터 준비 ────────────────────────────────────────
print("\n[사전작업] 가상 MNQ 데이터 생성 중...")
dummy_df = make_mnq_dummy(n_bars=3000, save_csv=True, save_parquet=True)
CSV_PATH = ROOT / "data" / "raw" / "MNQ_TEST_1min.csv"
PQ_PATH  = ROOT / "data" / "raw" / "MNQ_TEST_1min.parquet"
print(f"         생성 완료: {len(dummy_df):,} 바\n")


# ════════════════════════════════════════════════════════════
print("=" * 55)
print("  T1. config/settings.py — 상수 및 파라미터 공간")
print("=" * 55)

@test("settings: MNQ 상수 정확성")
def t1_constants():
    from config.settings import MNQ_TICK_SIZE, MNQ_TICK_VALUE, MNQ_POINT_VALUE
    assert MNQ_TICK_SIZE  == 0.25, f"tick_size={MNQ_TICK_SIZE}"
    assert MNQ_TICK_VALUE == 0.50, f"tick_value={MNQ_TICK_VALUE}"
    assert MNQ_POINT_VALUE == 2.00

@test("settings: PARAM_SPACE 7개 파라미터 존재")
def t1_param_space():
    from config.settings import PARAM_SPACE
    expected = ["strategy_bias","enable_pyramiding","pyramid_trigger",
                "stop_ticks","exit_mode","adx_threshold","atr_adx_ratio"]
    for k in expected:
        assert k in PARAM_SPACE, f"누락: {k}"

@test("settings: 세션 UTC 시간 형식 검증")
def t1_sessions():
    from config.settings import SESSION_LONDON_START, SESSION_LONDON_END
    assert SESSION_LONDON_START == "08:00"
    assert SESSION_LONDON_END   == "13:30"

t1_constants(); t1_param_space(); t1_sessions()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T2. data/fetcher.py — 데이터 로드 및 DST 처리")
print("=" * 55)

@test("fetcher: CSV 로드 성공")
def t2_csv_load():
    from data.fetcher import load_nt8_data
    df = load_nt8_data(CSV_PATH, fmt="csv")
    assert len(df) == 3000, f"행수={len(df)}"
    assert df.index.tz is not None, "UTC 변환 누락"
    assert str(df.index.tz) == "UTC"

@test("fetcher: Parquet 로드 성공")
def t2_parquet_load():
    from data.fetcher import load_nt8_data
    df = load_nt8_data(PQ_PATH, fmt="parquet")
    assert len(df) == 3000

@test("fetcher: 필수 컬럼 존재 확인")
def t2_columns():
    from data.fetcher import load_nt8_data
    df = load_nt8_data(CSV_PATH, fmt="csv")
    for col in ["Open","High","Low","Close","Volume","RawMid26","RawMid52"]:
        assert col in df.columns, f"컬럼 누락: {col}"

@test("fetcher: 세션 분리 (london/ny/all)")
def t2_sessions():
    from data.fetcher import load_nt8_data, split_sessions
    df = load_nt8_data(CSV_PATH, fmt="csv")
    sessions = split_sessions(df)
    assert "london" in sessions
    assert "ny" in sessions
    assert len(sessions["all"]) == len(df)
    assert len(sessions["london"]) + len(sessions["ny"]) <= len(df)

@test("fetcher: 잘못된 파일 경로 → FileNotFoundError")
def t2_missing_file():
    from data.fetcher import load_nt8_data
    try:
        load_nt8_data("nonexistent.csv", fmt="csv")
        assert False, "예외 미발생"
    except FileNotFoundError:
        pass  # 예상된 동작

t2_csv_load(); t2_parquet_load(); t2_columns(); t2_sessions(); t2_missing_file()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T3. data/preprocessor.py — 지표 계산 및 시그널")
print("=" * 55)

@test("preprocessor: 지표 컬럼 생성 (ema_fast/slow, atr, adx)")
def t3_indicators():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    for col in ["ema_fast","ema_slow","atr","adx"]:
        assert col in df.columns, f"컬럼 누락: {col}"
    assert df["ema_fast"].isna().sum() == 0, "NaN 존재"

@test("preprocessor: shift(1) 적용 — Look-ahead Bias 차단")
def t3_no_lookahead():
    import pandas_ta as ta
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from config.settings import EMA_FAST_PERIOD, MNQ_TICK_SIZE
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    # shift 없는 원본 EMA 계산
    raw_ema = ta.ema(raw["Close"], length=EMA_FAST_PERIOD)
    # df의 ema_fast는 raw_ema.shift(1)과 같아야 함
    aligned = raw_ema.shift(1).reindex(df.index)
    diff = (df["ema_fast"] - aligned).abs().max()
    assert diff < 0.01, f"Look-ahead Bias 의심: max_diff={diff:.4f}"

@test("preprocessor: 변동성 필터 — bool Series 반환")
def t3_vol_filter():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators, apply_volatility_filter
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    mask = apply_volatility_filter(df, atr_adx_ratio=0.3, adx_threshold=20)
    assert mask.dtype == bool, f"dtype={mask.dtype}"
    assert 0 < mask.sum() < len(mask), "필터가 전체를 막거나 전부 통과"

@test("preprocessor: 시그널 생성 — long_entry/short_entry 컬럼")
def t3_signals():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators, generate_signals
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    out = generate_signals(df, strategy_bias=0.7, atr_adx_ratio=0.3, adx_threshold=20)
    assert "long_entry"  in out.columns
    assert "short_entry" in out.columns
    assert out["long_entry"].sum()  >= 0
    assert out["short_entry"].sum() >= 0

t3_indicators(); t3_no_lookahead(); t3_vol_filter(); t3_signals()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T4. strategy/mnq_strategy.py — 파라미터 검증")
print("=" * 55)

SAMPLE_PARAMS = {
    "strategy_bias": 0.7, "enable_pyramiding": True,
    "pyramid_trigger": 30, "stop_ticks": 80,
    "exit_mode": "ScaleOut", "adx_threshold": 22, "atr_adx_ratio": 0.4,
}

@test("strategy: validate_params 정상 통과")
def t4_valid():
    from strategy.mnq_strategy import MNQStrategy
    s = MNQStrategy(SAMPLE_PARAMS)
    s.validate_params()

@test("strategy: 필수 파라미터 누락 → ValueError")
def t4_missing():
    from strategy.mnq_strategy import MNQStrategy
    bad = {k: v for k, v in SAMPLE_PARAMS.items() if k != "stop_ticks"}
    try:
        MNQStrategy(bad).validate_params()
        assert False, "예외 미발생"
    except ValueError:
        pass

@test("strategy: get_exit_config 키 구조 검증")
def t4_exit_config():
    from strategy.mnq_strategy import MNQStrategy
    for mode in ["Ticks", "RR", "ScaleOut", "Trailing"]:
        p = {**SAMPLE_PARAMS, "exit_mode": mode}
        cfg = MNQStrategy(p).get_exit_config()
        assert "mode" in cfg and "stop_pts" in cfg

@test("strategy: get_pyramid_config 구조 검증")
def t4_pyramid():
    from strategy.mnq_strategy import MNQStrategy
    cfg = MNQStrategy(SAMPLE_PARAMS).get_pyramid_config()
    assert "enabled" in cfg and "trigger_pts" in cfg
    assert cfg["enabled"] is True

t4_valid(); t4_missing(); t4_exit_config(); t4_pyramid()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T5. backtest/engine.py — 백테스트 실행")
print("=" * 55)

@test("engine: run_backtest 정상 실행 및 반환 키 검증")
def t5_run():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from strategy.mnq_strategy import MNQStrategy
    from backtest.engine import run_backtest
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    result = run_backtest(df, MNQStrategy(SAMPLE_PARAMS))
    for key in ["sharpe","total_return","mdd","recovery_factor",
                "win_rate","total_trades","equity_curve","trades"]:
        assert key in result, f"키 누락: {key}"

@test("engine: 수익/손실 float 타입 반환")
def t5_types():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from strategy.mnq_strategy import MNQStrategy
    from backtest.engine import run_backtest
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    r = run_backtest(df, MNQStrategy(SAMPLE_PARAMS))
    assert isinstance(r["sharpe"],       float)
    assert isinstance(r["mdd"],          float)
    assert isinstance(r["total_trades"], int)

@test("engine: equity_curve 길이 > 0")
def t5_equity():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from strategy.mnq_strategy import MNQStrategy
    from backtest.engine import run_backtest
    import pandas as pd
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    r   = run_backtest(df, MNQStrategy(SAMPLE_PARAMS))
    assert isinstance(r["equity_curve"], pd.Series)
    assert len(r["equity_curve"]) > 0

t5_run(); t5_types(); t5_equity()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T6. backtest/metrics.py — 지표 계산")
print("=" * 55)

@test("metrics: Sharpe Ratio 계산 (float 반환 + 유한값)")
def t6_sharpe():
    import pandas as pd
    import numpy as np
    import math
    from backtest.metrics import compute_sharpe
    # 1분봉 연율화(252*390)로 인해 절댓값이 클 수 있음 — 유한값 여부만 검증
    returns = pd.Series(np.random.normal(0.0001, 0.001, 1000))
    s = compute_sharpe(returns)
    assert isinstance(s, float), f"type={type(s)}"
    assert math.isfinite(s),     f"비유한값 Sharpe: {s}"

@test("metrics: MDD 계산 (0~1 범위)")
def t6_mdd():
    import pandas as pd
    from backtest.metrics import compute_max_drawdown
    equity = pd.Series([10000, 11000, 9500, 10500, 9000, 11000])
    mdd = compute_max_drawdown(equity)
    assert 0 < mdd <= 1, f"MDD={mdd}"
    assert abs(mdd - (11000-9000)/11000) < 0.01

@test("metrics: 세션별 분리 집계 키 구조")
def t6_session_split():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from strategy.mnq_strategy import MNQStrategy
    from backtest.engine import run_backtest
    from backtest.metrics import split_metrics_by_session
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    r   = run_backtest(df, MNQStrategy(SAMPLE_PARAMS))
    sm  = split_metrics_by_session(r["trades"], r["equity_curve"])
    for sess in ["london", "ny", "all"]:
        assert sess in sm, f"세션 키 누락: {sess}"

t6_sharpe(); t6_mdd(); t6_session_split()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T7. agent/optimizer.py — Optuna 소규모 최적화")
print("=" * 55)

@test("optimizer: 20 Trial 최적화 완료 (완료 trial > 0)")
def t7_optimize():
    import optuna
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from agent.optimizer import run_optimization, get_best_params
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    study = run_optimization(df, n_trials=20, show_progress=False)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(completed) > 0, f"완료 Trial 없음"
    best = get_best_params(study)
    assert len(best) == 7, f"파라미터 수={len(best)}"

t7_optimize()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T8. agent/validator.py — Walk-Forward + Monte Carlo")
print("=" * 55)

@test("validator: Walk-Forward 3구간 분할 검증")
def t8_wf_split():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from agent.validator import walk_forward_split
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    tr, va, te = walk_forward_split(df)
    total = len(tr) + len(va) + len(te)
    assert abs(total - len(df)) <= 2, f"분할 합계 오차: {total} vs {len(df)}"
    assert tr.index[-1] < va.index[0], "훈련 > 검증 시간 역전"
    assert va.index[-1] < te.index[0], "검증 > 테스트 시간 역전"

@test("validator: Monte Carlo 파산확률 0~1 범위")
def t8_mc():
    import pandas as pd
    import numpy as np
    from agent.validator import monte_carlo_simulation
    fake_pnl = pd.Series(np.random.normal(5, 50, 200))
    res = monte_carlo_simulation(fake_pnl, n_simulations=200)
    assert 0 <= res["bankruptcy_prob"] <= 1
    assert "mdd_p50" in res and "mdd_p95" in res

@test("validator: full_validation 최종 판정 PASS/FAIL 반환")
def t8_full():
    from data.fetcher import load_nt8_data
    from data.preprocessor import calculate_indicators
    from agent.validator import full_validation
    raw = load_nt8_data(CSV_PATH, fmt="csv")
    df  = calculate_indicators(raw)
    res = full_validation(df, SAMPLE_PARAMS)
    assert res["final_verdict"] in ("PASS", "FAIL"), f"verdict={res['final_verdict']}"
    assert "walk_forward" in res and "monte_carlo" in res

t8_wf_split(); t8_mc(); t8_full()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  T9. main.py — E2E 파이프라인 (--trials 10)")
print("=" * 55)

@test("main: CLI 전체 파이프라인 정상 완료")
def t9_e2e():
    import subprocess
    cmd = [
        sys.executable, "-X", "utf8", str(ROOT / "main.py"),
        "--data", str(PQ_PATH),
        "--fmt", "parquet",
        "--trials", "10",
        "--no-export",
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=str(ROOT), env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    output = stdout + stderr
    assert proc.returncode == 0, f"종료코드={proc.returncode}\n{output[-1500:]}"
    assert "운영 마스터 리포트" in output, f"리포트 출력 누락\n{output[-500:]}"

t9_e2e()


# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  최종 결과 요약")
print("=" * 55)
passed = [r for r in results if r[0] == PASS]
failed = [r for r in results if r[0] == FAIL]

print(f"\n  전체: {len(results)}건  |  통과: {len(passed)}건  |  실패: {len(failed)}건\n")
if failed:
    print("  ─── 실패 목록 ───")
    for _, name, _, msg in failed:
        print(f"  ❌  {name}")
        print(f"      → {msg}")
print("=" * 55)
sys.exit(0 if not failed else 1)
