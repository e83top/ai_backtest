"""
MNQ AI 백테스팅 에이전트 — 메인 진입점
실행: python main.py --data data/raw/MNQ_20240101_1min.parquet
"""
import argparse
import sys
from pathlib import Path

from data.fetcher import load_nt8_data, split_sessions
from data.preprocessor import calculate_indicators
from agent.optimizer import run_optimization, get_best_params, print_optimization_summary
from agent.validator import full_validation
from backtest.engine import run_backtest
from backtest.metrics import compute_all_metrics, split_metrics_by_session
from report.visualizer import build_full_dashboard
from report.exporter import export_results
from config.settings import N_TRIALS
from strategy.mnq_strategy import MNQStrategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNQ AI 백테스팅 에이전트")
    parser.add_argument("--data",    required=True,  help="NT8 데이터 파일 경로 (.parquet 또는 .csv)")
    parser.add_argument("--fmt",     default="parquet", choices=["parquet", "csv"])
    parser.add_argument("--trials",  type=int, default=N_TRIALS, help="Optuna Trial 수")
    parser.add_argument("--session", default="all", choices=["all", "london", "ny"],
                        help="최적화에 사용할 세션 필터")
    parser.add_argument("--jobs",    type=int, default=1, help="병렬 실행 수 (-1=전체 코어)")
    parser.add_argument("--no-export", action="store_true", help="Google Sheets 내보내기 건너뜀")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── [1] 데이터 로드 & 지표 계산 ────────────────────────
    print(f"\n[1/4] 데이터 로드: {args.data}")
    raw_df = load_nt8_data(args.data, fmt=args.fmt)
    df     = calculate_indicators(raw_df)

    sessions = split_sessions(df)
    opt_df   = sessions[args.session]
    print(f"     세션 '{args.session}': {len(opt_df):,} 바 로드 완료")

    # ── [2] AI 최적화 ────────────────────────────────────
    print(f"\n[2/4] Optuna 최적화 시작 ({args.trials} Trials)")
    study       = run_optimization(opt_df, n_trials=args.trials, n_jobs=args.jobs)
    best_params = get_best_params(study)
    print_optimization_summary(study)

    if not best_params:
        print("❌ 유효한 Trial 없음 — 데이터 또는 파라미터 공간 확인 필요")
        sys.exit(1)

    # ── [3] Walk-Forward + Monte Carlo 검증 ──────────────
    print("\n[3/4] 검증 실행 (Walk-Forward + Monte Carlo)")
    validation = full_validation(df, best_params)

    # 전체 데이터 최종 백테스트 (보고서용)
    final_strategy = MNQStrategy(best_params)
    final_result   = run_backtest(df, final_strategy)
    metrics        = compute_all_metrics(final_result)
    session_metrics = split_metrics_by_session(final_result["trades"], final_result["equity_curve"])

    # ── [4] 보고서 생성 ──────────────────────────────────
    print("\n[4/4] 보고서 생성")
    trades_pnl = final_result["trades"]["PnL"] if len(final_result["trades"]) > 0 else None

    if trades_pnl is not None:
        build_full_dashboard(
            equity          = final_result["equity_curve"],
            session_metrics = session_metrics,
            mc_result       = validation["monte_carlo"],
            trades_pnl      = trades_pnl,
            study           = study,
            output_path     = "report/dashboard.html",
        )

    if not args.no_export:
        export_results(metrics, best_params, validation, session_metrics)

    # ── 최종 요약 출력 ────────────────────────────────────
    _print_final_summary(metrics, best_params, validation, session_metrics)


def _print_final_summary(metrics, best_params, validation, session_metrics) -> None:
    mc      = validation["monte_carlo"]
    wf_test = validation["walk_forward"].get("test", {})
    verdict = validation["final_verdict"]

    print("\n" + "="*55)
    print("  🏆 운영 마스터 리포트")
    print("="*55)
    print(f"  최종 판정     : {'✅ PASS' if verdict == 'PASS' else '❌ FAIL'}")
    print(f"  Sharpe Ratio  : {metrics['sharpe']:.3f}")
    print(f"  MDD           : {metrics['mdd']*100:.1f}%")
    print(f"  Recovery Fact : {metrics['recovery_factor']:.2f}")
    print(f"  총 수익       : {metrics['total_return_pct']:.1f}%")
    print(f"  승률          : {metrics['win_rate_pct']:.1f}%")
    print(f"  거래 수       : {metrics['total_trades']}")
    print("-"*55)
    print(f"  런던장 승률   : {session_metrics['london'].get('win_rate_pct', 0):.1f}%")
    print(f"  뉴욕장 승률   : {session_metrics['ny'].get('win_rate_pct', 0):.1f}%")
    print("-"*55)
    print(f"  파산 확률     : {mc['bankruptcy_prob']*100:.1f}%")
    print(f"  MDD P95       : {mc['mdd_p95']*100:.1f}%")
    print(f"  WF 테스트 Sharpe: {wf_test.get('sharpe', 0):.3f}")
    print("-"*55)
    print("  최적 파라미터:")
    for k, v in best_params.items():
        print(f"    {k:20s} = {v}")
    print("="*55)
    print("  보고서: report/dashboard.html")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
