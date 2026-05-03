"""
MNQ 백테스트 그리드 탐색기 v3.0 — 테스트 계획서 Phase A~D 지원
==============================================================
Phase A: 세션 × 전략 적합도  (7 케이스)
Phase B: SL × TP 매트릭스   (18 케이스)
Phase C: 불타기 트리거 최적화 (4 케이스)
Phase D: 변동성 필터 최적화  (4 케이스)
FULL   : 전체 전수 탐색

실행:
    python grid_search.py --data data/raw/MNQ_06-26_0401_0428_1min.parquet --phase A
    python grid_search.py --data data/raw/MNQ_06-26_0401_0428_1min.parquet --phase B --session S1 --strategy TrendMACD
    python grid_search.py --data data/raw/MNQ_06-26_0401_0428_1min.parquet --phase FULL --workers 4
"""
import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

# ─── 전체 파라미터 공간 (FULL 모드) ─────────────────────────────────────────
STRATEGIES       = ["TrendMACD", "CloudBB", "Reversal", "ALL"]
CONTRACTS        = [1, 2]
SL_TICKS         = [40, 60, 80, 100, 120]              # SL-A~E
RR_RATIOS        = [1.0, 2.0, 3.0]                     # ×SL = TP틱
EXIT_MODES       = ["Ticks", "RR", "ScaleOut", "Trailing"]
SESSIONS         = ["S1", "S2", "S3", "S4"]
FILTER_RATIOS    = [0.3, 0.5, 0.7, 1.0]               # F1~F4
PYRAMID_TRIGGERS = [0, 30, 40, 50]                     # 0=OFF, else=ON(틱)

# ─── Phase별 고정 파라미터 ────────────────────────────────────────────────────
PHASE_CONFIGS = {
    # Phase A: 세션 × 전략 (SL/TP/필터/불타기 고정)
    "A": dict(
        strategies=["TrendMACD", "CloudBB", "Reversal"],
        contracts=[1], sl_ticks=[60], rr_ratios=[2.0],
        exit_modes=["ScaleOut"], sessions=["S1", "S2", "S3", "S4"],
        filter_ratios=[0.5], pyramid_triggers=[0],
    ),
    # Phase B: SL × TP 매트릭스 (세션/전략은 --session/--strategy로 지정)
    "B": dict(
        strategies=["TrendMACD", "CloudBB", "Reversal"],
        contracts=[1], sl_ticks=[40, 60, 80], rr_ratios=[1.0, 2.0, 3.0],
        exit_modes=["Ticks", "RR", "ScaleOut", "Trailing"],
        sessions=["S1", "S2"],
        filter_ratios=[0.5], pyramid_triggers=[0],
    ),
    # Phase C: 불타기 트리거 — Phase B 최적값(SL=80, 전략별 exit 모드) 고정
    "C": dict(
        strategies=["TrendMACD", "CloudBB", "Reversal"],
        contracts=[1], sl_ticks=[80], rr_ratios=[2.0, 3.0],
        exit_modes=["ScaleOut", "Trailing"],
        sessions=["S1", "S2"],
        filter_ratios=[0.5], pyramid_triggers=[0, 30, 40, 50],
    ),
    # Phase D: 변동성 필터 — Phase C 최적값 고정 (SL=80, 전략별 pyramid 트리거)
    "D": dict(
        strategies=["TrendMACD", "CloudBB", "Reversal"],
        contracts=[1], sl_ticks=[80], rr_ratios=[2.0, 3.0],
        exit_modes=["ScaleOut", "Trailing"],
        sessions=["S2"],
        filter_ratios=[0.3, 0.5, 0.7, 1.0],
        pyramid_triggers=[30, 50],   # CloudBB=30, TrendMACD=50 커버
    ),
    # FULL: 전수 탐색
    "FULL": dict(
        strategies=STRATEGIES, contracts=CONTRACTS, sl_ticks=SL_TICKS,
        rr_ratios=RR_RATIOS, exit_modes=EXIT_MODES, sessions=SESSIONS,
        filter_ratios=[0.5], pyramid_triggers=[0],
    ),
    # TF: 타임프레임별 전략 적합도 (--timeframe 으로 TF 지정, SL은 TF에 비례 자동 스케일)
    "TF": dict(
        strategies=["TrendMACD", "CloudBB", "Reversal"],
        contracts=[1], sl_ticks=[60, 80, 120, 160, 240],  # TF별 스케일 커버
        rr_ratios=[2.0, 3.0],
        exit_modes=["ScaleOut", "Trailing"],
        sessions=["S1", "S2"],
        filter_ratios=[0.5], pyramid_triggers=[0],
    ),
}

# ─── 타임프레임별 SL 스케일 가이드 ───────────────────────────────────────────
TF_SL_GUIDE = {
    1:  [40, 60, 80],          # 1분봉 (Phase B 확정)
    2:  [60, 80, 100, 120],    # √2 ≈ 1.41 × 80 ≈ 113
    3:  [80, 100, 120, 160],   # √3 ≈ 1.73 × 80 ≈ 138
    5:  [100, 140, 200, 240],  # √5 ≈ 2.24 × 80 ≈ 179
    10: [140, 200, 300],       # √10 ≈ 3.16 × 80 ≈ 253
    15: [160, 240, 360],       # √15 ≈ 3.87 × 80 ≈ 310
}

# ─── 필터 기준 ────────────────────────────────────────────────────────────────
MIN_TRADES   = 15
MIN_SHARPE   = 0.8
MAX_MDD      = 0.20
MIN_RETURN   = 0.0
ADX_THRESHOLD = 18   # 무추세 구간 차단 임계치

RESULT_PATH  = Path("report/grid_results.csv")
RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)


# ─── 단일 조합 실행 함수 (멀티프로세싱용 최상위 함수) ─────────────────────
def _run_one(args_tuple) -> dict | None:
    """단일 파라미터 조합 백테스트 실행. None = 유효 결과 없음."""
    (strategy_name, contracts, sl_ticks, rr_ratio, exit_mode, session,
     filter_ratio, pyramid_trigger, data_path, tf_minutes) = args_tuple

    try:
        from data.fetcher       import load_nt8_data, filter_session
        from data.preprocessor  import (calculate_indicators, apply_volatility_filter,
                                         resample_ohlcv)
        from backtest.engine    import run_backtest
        from strategy.mnq_strategy_v2 import (
            StrategyConfig, StrategyMode, ExitConfig, generate_signals
        )

        # ── 데이터 로드 + 타임프레임 리샘플링 ────────────────────────────
        df = load_nt8_data(data_path, fmt="parquet")
        if tf_minutes > 1:
            df = resample_ohlcv(df, tf_minutes)   # 1분봉 → N분봉
        df = calculate_indicators(df)
        df = filter_session(df, session)

        if len(df) < 200:
            return None

        # ── ExitConfig 생성 ────────────────────────────────────────────
        tp_ticks   = int(sl_ticks * rr_ratio)
        trail_dist = max(10, int(tp_ticks * 0.25))
        trail_act  = sl_ticks
        pyr_on     = pyramid_trigger > 0

        ecfg = ExitConfig(
            exit_mode               = exit_mode,
            stop_ticks              = sl_ticks,
            target_ticks            = tp_ticks,
            trailing_ticks          = trail_dist,
            trailing_activate_ticks = trail_act,
            pyramid_enabled         = pyr_on,
            pyramid_trigger_ticks   = pyramid_trigger if pyr_on else 30,
            base_contracts          = contracts,
        )

        # ── StrategyConfig ─────────────────────────────────────────────
        mode_map = {
            "TrendMACD": StrategyMode.TREND_MACD,
            "CloudBB":   StrategyMode.CLOUD_BB,
            "Reversal":  StrategyMode.REVERSAL,
            "ALL":       StrategyMode.ALL,
        }
        cfg = StrategyConfig(mode=mode_map[strategy_name])
        cfg.trend_macd = cfg.cloud_bb = cfg.reversal = ecfg

        # ── 신호 생성 ───────────────────────────────────────────────────
        df = generate_signals(df, cfg)

        # ── 변동성 필터 적용 (filter_ratio < 1.0 일 때만) ──────────────
        raw_signal_count = int((df["signal_final"].abs() > 0).sum())
        if filter_ratio < 1.0:
            tradeable = apply_volatility_filter(df, filter_ratio, ADX_THRESHOLD)
            df = df.copy()
            df.loc[~tradeable, "signal_final"] = 0
            for col in ("signal_A", "signal_B", "signal_C"):
                if col in df.columns:
                    df.loc[~tradeable, col] = 0
        filtered_signal_count = int((df["signal_final"].abs() > 0).sum())
        filter_pct = round(
            1 - filtered_signal_count / max(raw_signal_count, 1), 4
        )

        # ── 백테스트 실행 ──────────────────────────────────────────────
        result = run_backtest(df, cfg)

        n_trades  = result["total_trades"]
        win_rate  = result["win_rate"]
        sharpe    = result["sharpe"]
        mdd       = result["mdd"]
        total_ret = result["total_return"]

        if n_trades < MIN_TRADES:
            return None

        # ── 기대값 계산 ────────────────────────────────────────────────
        trades_df = result["trades"]
        avg_win  = float(trades_df.loc[trades_df["PnL"] > 0, "PnL"].mean()) if (trades_df["PnL"] > 0).any() else 0.0
        avg_loss = float(abs(trades_df.loc[trades_df["PnL"] < 0, "PnL"].mean())) if (trades_df["PnL"] < 0).any() else 0.0
        ev       = round(win_rate * avg_win - (1 - win_rate) * avg_loss, 4)

        # 틱 단위 평균 수익/손실 (1틱=$0.50)
        from config.settings import MNQ_TICK_VALUE
        avg_win_ticks  = round(avg_win  / MNQ_TICK_VALUE, 2)
        avg_loss_ticks = round(avg_loss / MNQ_TICK_VALUE, 2)

        # 연속 손실 최대
        if len(trades_df) > 0:
            is_loss  = (trades_df["PnL"] < 0).astype(int)
            consec   = is_loss * (is_loss.groupby((is_loss != is_loss.shift()).cumsum()).cumcount() + 1)
            max_consec_loss = int(consec.max())
        else:
            max_consec_loss = 0

        passed = (
            sharpe >= MIN_SHARPE and
            mdd    <= MAX_MDD    and
            win_rate >= 0.45
        )

        return {
            "timeframe":        tf_minutes,
            "strategy":         strategy_name,
            "session":          session,
            "contracts":        contracts,
            "sl_ticks":         sl_ticks,
            "rr_ratio":         rr_ratio,
            "exit_mode":        exit_mode,
            "filter_ratio":     filter_ratio,
            "pyramid_trigger":  pyramid_trigger,
            "win_rate":         round(win_rate,   4),
            "sharpe":           round(sharpe,     4),
            "mdd":              round(mdd,        4),
            "total_return":     round(total_ret,  4),
            "recovery_factor":  round(result["recovery_factor"], 4),
            "total_trades":     n_trades,
            "avg_win_ticks":    avg_win_ticks,
            "avg_loss_ticks":   avg_loss_ticks,
            "expected_value":   ev,
            "max_consec_loss":  max_consec_loss,
            "gross_profit":     round(result["gross_profit"], 2),
            "gross_loss":       round(result["gross_loss"],   2),
            "filter_pct":       filter_pct,
            "passed_filter":    int(passed),
        }

    except Exception:
        return None


# ─── 그리드 탐색 메인 ────────────────────────────────────────────────────────
def run_grid(
    data_path: str,
    phase: str = "FULL",
    workers: int = 1,
    override: dict | None = None,
    timeframes: list[int] | None = None,
    label: str = "",
) -> pd.DataFrame:
    """
    Phase 기반 그리드 탐색.
    phase: A / B / C / D / FULL
    override: Phase 기본값을 덮어쓸 파라미터 딕셔너리
              예) {"sessions": ["S1"], "strategies": ["TrendMACD"]}
    """
    p = dict(PHASE_CONFIGS.get(phase, PHASE_CONFIGS["FULL"]))
    if override:
        p.update(override)

    tfs = timeframes if timeframes else [1]

    combos = list(itertools.product(
        p["strategies"], p["contracts"], p["sl_ticks"],
        p["rr_ratios"],  p["exit_modes"], p["sessions"],
        p["filter_ratios"], p["pyramid_triggers"], tfs,
    ))
    total = len(combos)
    tf_label = f"TF={tfs}" if tfs != [1] else "TF=1min"
    print(f"\n[Phase {phase} | {tf_label}] 탐색 시작 -- 총 {total:,} 조합 | workers={workers}")
    print(f"   데이터: {data_path}\n")

    # 각 combo 끝에 data_path 삽입 (tf_minutes 는 combo 마지막 위치)
    args_list = [
        (strat, cont, sl, rr, ex, sess, fr, pyr, data_path, tf)
        for strat, cont, sl, rr, ex, sess, fr, pyr, tf in combos
    ]
    results: list[dict] = []
    done = 0
    t0   = time.time()

    if workers == 1:
        for a in args_list:
            row = _run_one(a)
            done += 1
            if row:
                results.append(row)
            if done % 20 == 0 or done == total:
                elapsed = time.time() - t0
                pct = done / total * 100
                eta = (elapsed / done) * (total - done) if done else 0
                print(f"  [{pct:5.1f}%] {done}/{total}  "
                      f"유효={len(results)}  경과={elapsed:.0f}s  ETA={eta:.0f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, a): i for i, a in enumerate(args_list)}
            for fut in as_completed(futures):
                row = fut.result()
                done += 1
                if row:
                    results.append(row)
                if done % 20 == 0 or done == total:
                    elapsed = time.time() - t0
                    pct = done / total * 100
                    eta = (elapsed / done) * (total - done) if done else 0
                    print(f"  [{pct:5.1f}%] {done}/{total}  "
                          f"유효={len(results)}  경과={elapsed:.0f}s  ETA={eta:.0f}s")

    df = pd.DataFrame(results)
    if df.empty:
        print("\n[경고] 유효한 결과가 없습니다.")
        return df

    df = df.sort_values(["timeframe", "win_rate"], ascending=[True, False]).reset_index(drop=True)

    # 저장: 타임프레임/레이블 지정 시 접미사에 포함
    tf_suffix    = f"_tf{'_'.join(str(t) for t in tfs)}" if tfs != [1] else ""
    phase_suffix = f"_{phase}" if phase != "FULL" else ""
    label_suffix = f"_{label}" if label else ""
    out_path = Path(f"report/grid_results{phase_suffix}{tf_suffix}{label_suffix}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[완료] 총 {len(df):,}개 유효 결과 -> {out_path}")

    return df


# ─── CLI ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="MNQ 그리드 탐색기 v3.0 (Phase A~D)")
    parser.add_argument("--data", required=True,
        help="parquet 경로 (예: data/raw/MNQ_06-26_0401_0428_1min.parquet)")
    parser.add_argument("--phase", default="FULL",
        choices=["A", "B", "C", "D", "FULL"],
        help="실행 Phase (기본=FULL). A~D는 계획서 단계별 파라미터 고정")
    parser.add_argument("--workers", type=int, default=1,
        help="병렬 프로세스 수 (기본=1, 멀티코어=4 권장)")
    parser.add_argument("--report", action="store_true",
        help="탐색 완료 후 즉시 리포트 생성")
    # Phase B/C/D에서 Phase A 결과 기반으로 세션/전략 좁히기
    parser.add_argument("--session",
        help="세션 override (S1/S2/S3/S4, 콤마 구분 다중 가능)")
    parser.add_argument("--strategy",
        help="전략 override (TrendMACD/CloudBB/Reversal/ALL, 콤마 구분 다중 가능)")
    parser.add_argument("--sl",   type=int, help="SL 틱 단일 고정값 (Phase B/C/D override)")
    parser.add_argument("--exit", help="청산모드 단일 고정값 (Phase C/D override)")
    parser.add_argument("--timeframe",
        help="타임프레임(분) 콤마 구분 다중 (예: 1,2,3,5). 기본=1",
        default="1")
    parser.add_argument("--label",
        help="출력 파일 접미사 (예: tick500 -> grid_results_A_tick500.csv)",
        default="")
    args = parser.parse_args()

    override = {}
    if args.session:
        override["sessions"]    = [s.strip() for s in args.session.split(",")]
    if args.strategy:
        override["strategies"]  = [s.strip() for s in args.strategy.split(",")]
    if args.sl:
        override["sl_ticks"]    = [args.sl]
    if args.exit:
        override["exit_modes"]  = [args.exit]

    tfs = [int(t.strip()) for t in args.timeframe.split(",")]

    df = run_grid(args.data, phase=args.phase, workers=args.workers,
                  override=override if override else None,
                  timeframes=tfs, label=args.label)

    if args.report and not df.empty:
        from report_generator import build_report
        build_report(df, phase=args.phase)


if __name__ == "__main__":
    main()
