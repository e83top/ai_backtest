"""
MNQ 백테스트 리포트 생성기 v2.0
=================================
grid_search.py 결과(report/grid_results.csv)를 읽어
계획서 §6 항목 전체를 리포트.md 로 작성.

실행:
    python report_generator.py                    # 기본 경로 사용
    python report_generator.py --csv report/grid_results.csv
"""
import argparse
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd


# ─── 상수 ────────────────────────────────────────────────────────────────────
CSV_PATH    = Path("report/grid_results.csv")
REPORT_PATH = Path("report/리포트.md")
MNQ_TICK_VALUE = 0.50   # 1틱 = $0.50
INITIAL_CAPITAL = 10_000.0

# ─── 유틸리티 ────────────────────────────────────────────────────────────────

def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"

def _dollar(ticks: int, contracts: int = 1) -> str:
    return f"${ticks * MNQ_TICK_VALUE * contracts:.0f}"

def _load(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        print(f"[오류] 결과 파일 없음: {csv_path}")
        print("   먼저 grid_search.py 를 실행하세요.")
        sys.exit(1)
    df = pd.read_csv(csv_path)
    print(f"[로드] {len(df):,}개 결과 로드 완료 ({csv_path})")
    return df


# ─── 섹션 빌더 ───────────────────────────────────────────────────────────────

def _sec1_top5(df: pd.DataFrame) -> str:
    """전략별 최적 파라미터 TOP 5 (승률 순)"""
    lines = ["## 1. 전략별 최적 파라미터 TOP 5 (승률 순)\n"]

    for strat in ["TrendMACD", "CloudBB", "Reversal", "ALL"]:
        sub = df[df["strategy"] == strat].nlargest(5, "win_rate")
        lines.append(f"### 전략 {strat}\n")
        if sub.empty:
            lines.append("*결과 없음*\n")
            continue
        lines.append("| # | 계약 | SL틱 | R:R | 청산모드 | 세션 | **승률** | Sharpe | MDD | 수익률 | 거래수 |")
        lines.append("|---|------|------|-----|----------|------|---------|--------|-----|--------|--------|")
        for rank, (_, r) in enumerate(sub.iterrows(), 1):
            lines.append(
                f"| {rank} | {r.contracts}계약 | {r.sl_ticks}틱 | 1:{r.rr_ratio} "
                f"| {r.exit_mode} | {r.session} "
                f"| **{_pct(r.win_rate)}** | {r.sharpe:.2f} | {_pct(r.mdd)} "
                f"| {_pct(r.total_return)} | {r.total_trades} |"
            )
        lines.append("")
    return "\n".join(lines)


def _sec2_session(df: pd.DataFrame) -> str:
    """세션별 성과 비교 (S1~S4 + 구세션 ID 자동 감지)"""
    lines = ["## 2. 세션별 성과 비교\n"]

    SESSION_LABELS = {
        "S1": "S1 런던 (03:00~09:30 ET)",
        "S2": "S2 뉴욕 고변동성 (09:30~11:30 ET)",
        "S3": "S3 런던+뉴욕 복합",
        "S4": "S4 뉴욕 오픈 30분",
        "london": "런던 (구버전)",
        "ny":     "뉴욕 (구버전)",
        "all":    "전체",
    }
    sessions_in_data = [s for s in SESSION_LABELS if s in df["session"].values]

    ev_col = "expected_value" in df.columns

    header = "| 세션 | 시간(ET) | 평균 승률 | 평균 손익비 | 평균 기대값 | 평균 Sharpe | 평균 MDD | 평균 수익률 | 건수 |"
    sep    = "|------|---------|-----------|------------|------------|------------|---------|------------|------|"
    lines.append(header)
    lines.append(sep)

    time_map = {
        "S1": "03:00~09:30", "S2": "09:30~11:30",
        "S3": "03:00~11:30", "S4": "09:30~10:00",
        "london": "03:00~09:30", "ny": "09:30~11:30", "all": "전체",
    }

    for sess in sessions_in_data:
        sub = df[df["session"] == sess]
        if sub.empty:
            continue
        rr_avg = (sub.avg_win_ticks / sub.avg_loss_ticks.replace(0, float("nan"))).mean() \
                 if "avg_win_ticks" in sub.columns else float("nan")
        ev_avg = sub.expected_value.mean() if ev_col else float("nan")
        lines.append(
            f"| **{sess}** | {time_map.get(sess,'—')} "
            f"| {_pct(sub.win_rate.mean())} "
            f"| {rr_avg:.2f} "
            f"| ${ev_avg:+.2f} "
            f"| {sub.sharpe.mean():.2f} "
            f"| {_pct(sub.mdd.mean())} "
            f"| {_pct(sub.total_return.mean())} "
            f"| {len(sub):,} |"
        )

    lines.append("\n### 세션 × 전략 적합도 매트릭스 (Phase A 판정)\n")
    lines.append("| 전략 | S1 승률 | S2 승률 | S3 승률 | S4 승률 | 최적 세션 |")
    lines.append("|------|---------|---------|---------|---------|----------|")

    for strat in ["TrendMACD", "CloudBB", "Reversal", "ALL"]:
        sub_s = df[df["strategy"] == strat]
        if sub_s.empty:
            continue
        sess_wr = {}
        for s in ["S1", "S2", "S3", "S4"]:
            v = sub_s[sub_s["session"] == s]["win_rate"]
            sess_wr[s] = f"{_pct(v.mean())}" if not v.empty else "—"
        best_s = sub_s.loc[sub_s["win_rate"].idxmax(), "session"] if not sub_s.empty else "—"
        lines.append(
            f"| {strat} | {sess_wr.get('S1','—')} | {sess_wr.get('S2','—')} "
            f"| {sess_wr.get('S3','—')} | {sess_wr.get('S4','—')} | **{best_s}** |"
        )

    lines.append("\n### 세션별 최고 기대값 조합\n")
    for sess in sessions_in_data:
        sub = df[df["session"] == sess]
        if sub.empty:
            continue
        if ev_col and sub["expected_value"].notna().any():
            best = sub.nlargest(1, "expected_value").iloc[0]
            ev_str = f"기대값 ${best.expected_value:+.2f}"
        else:
            best = sub.nlargest(1, "win_rate").iloc[0]
            ev_str = f"승률 {_pct(best.win_rate)}"
        lines.append(
            f"- **{sess}** 최고: {ev_str} "
            f"← {best.strategy} / SL {best.sl_ticks}틱 / {best.exit_mode} "
            f"/ 필터 {best.filter_ratio if 'filter_ratio' in best else '—'}"
        )
    lines.append("")
    return "\n".join(lines)


def _sec3_contracts(df: pd.DataFrame) -> str:
    """계약 수별 수익 비교"""
    lines = ["## 3. 계약 수별 성과 비교\n"]
    lines.append("| 계약 수 | 평균 승률 | 평균 Sharpe | 평균 MDD | 평균 수익률 | 평균 총 수익($) | 유효 수 |")
    lines.append("|---------|-----------|------------|---------|------------|---------------|---------|")

    for c in [1, 2, 3]:
        sub = df[df["contracts"] == c]
        if sub.empty:
            lines.append(f"| {c}계약 | — | — | — | — | — | 0 |")
            continue
        avg_dollar = sub.total_return.mean() * INITIAL_CAPITAL
        lines.append(
            f"| **{c}계약** | {_pct(sub.win_rate.mean())} "
            f"| {sub.sharpe.mean():.2f} "
            f"| {_pct(sub.mdd.mean())} "
            f"| {_pct(sub.total_return.mean())} "
            f"| ${avg_dollar:,.0f} "
            f"| {len(sub):,} |"
        )
    lines.append("")
    return "\n".join(lines)


def _sec4_heatmap(df: pd.DataFrame) -> str:
    """SL·TP 히트맵 (R:R vs SL 크기) — 마크다운 테이블 형태"""
    lines = ["## 4. SL·TP 히트맵 (R:R vs SL 크기, 평균 승률)\n"]

    pivot = df.pivot_table(
        values="win_rate", index="sl_ticks", columns="rr_ratio",
        aggfunc="mean"
    )

    # 헤더
    rr_cols = sorted(pivot.columns)
    header  = "| SL틱 | " + " | ".join(f"R:R 1:{r}" for r in rr_cols) + " |"
    sep     = "|------|" + "|".join(["------"] * len(rr_cols)) + "|"
    lines.append(header)
    lines.append(sep)

    for sl in sorted(pivot.index):
        row = f"| **{sl}틱** |"
        for rr in rr_cols:
            val = pivot.loc[sl, rr] if (sl in pivot.index and rr in pivot.columns) else float("nan")
            if pd.isna(val):
                row += " — |"
            else:
                row += f" {_pct(val)} |"
        lines.append(row)

    # 최적 셀 표기
    best_idx = df.groupby(["sl_ticks", "rr_ratio"])["win_rate"].mean().idxmax()
    lines.append(f"\n> 🏆 **최고 평균 승률 구간**: SL {best_idx[0]}틱 × R:R 1:{best_idx[1]}")
    lines.append("")
    return "\n".join(lines)


def _sec5_exit_mode(df: pd.DataFrame) -> str:
    """청산모드별 승률·수익률 비교"""
    lines = ["## 5. 청산모드별 성과 비교\n"]
    lines.append("| 청산모드 | 평균 승률 | 평균 기대값 | 평균 Sharpe | 평균 MDD | 평균 수익률 | 건수 |")
    lines.append("|----------|-----------|------------|------------|---------|------------|------|")

    ev_col = "expected_value" in df.columns
    for mode in ["Ticks", "RR", "ScaleOut", "Trailing"]:
        sub = df[df["exit_mode"] == mode]
        if sub.empty:
            continue
        ev_str = f"${sub.expected_value.mean():+.2f}" if ev_col else "—"
        lines.append(
            f"| **{mode}** | {_pct(sub.win_rate.mean())} "
            f"| {ev_str} "
            f"| {sub.sharpe.mean():.2f} "
            f"| {_pct(sub.mdd.mean())} "
            f"| {_pct(sub.total_return.mean())} "
            f"| {len(sub):,} |"
        )

    lines.append("\n### 청산모드별 최고 기대값 조합\n")
    sort_col = "expected_value" if ev_col else "win_rate"
    for mode in ["Ticks", "RR", "ScaleOut", "Trailing"]:
        sub = df[df["exit_mode"] == mode]
        if sub.empty:
            continue
        best = sub.nlargest(1, sort_col).iloc[0]
        ev_info = f"기대값 ${best.expected_value:+.2f} / " if ev_col else ""
        lines.append(
            f"- **{mode}**: {ev_info}승률 {_pct(best.win_rate)} "
            f"← {best.strategy} / SL {best.sl_ticks}틱 / R:R 1:{best.rr_ratio} / 세션 {best.session}"
        )
    lines.append("")
    return "\n".join(lines)


def _sec7_filter(df: pd.DataFrame) -> str:
    """변동성 필터(atr_adx_ratio) 효과 분석 — Phase D 결과"""
    if "filter_ratio" not in df.columns:
        return ""
    lines = ["## 7. 변동성 필터 효과 분석 (Phase D)\n"]
    lines.append("| 필터 ID | ratio | 신호 제외율 | 평균 승률 | 평균 기대값 | 평균 Sharpe | 평균 MDD | 건수 |")
    lines.append("|---------|-------|------------|-----------|------------|------------|---------|------|")

    fid = {1.0: "F4(무필터)", 0.7: "F3(완화)", 0.5: "F2(표준)", 0.3: "F1(엄격)"}
    ev_col  = "expected_value" in df.columns
    has_fp  = "filter_pct" in df.columns

    for ratio in sorted(df["filter_ratio"].unique(), reverse=True):
        sub = df[df["filter_ratio"] == ratio]
        if sub.empty:
            continue
        fp_str = f"{_pct(sub['filter_pct'].mean())}" if has_fp else "—"
        ev_str = f"${sub.expected_value.mean():+.2f}" if ev_col else "—"
        lines.append(
            f"| {fid.get(ratio, str(ratio))} | {ratio} "
            f"| {fp_str} "
            f"| {_pct(sub.win_rate.mean())} "
            f"| {ev_str} "
            f"| {sub.sharpe.mean():.2f} "
            f"| {_pct(sub.mdd.mean())} "
            f"| {len(sub):,} |"
        )

    lines.append("\n### 필터별 최고 기대값 조합\n")
    sort_col = "expected_value" if ev_col else "win_rate"
    for ratio in sorted(df["filter_ratio"].unique(), reverse=True):
        sub = df[df["filter_ratio"] == ratio]
        if sub.empty:
            continue
        best = sub.nlargest(1, sort_col).iloc[0]
        ev_info = f"기대값 ${best.expected_value:+.2f} / " if ev_col else ""
        lines.append(
            f"- **ratio={ratio}** ({fid.get(ratio,'')}): {ev_info}승률 {_pct(best.win_rate)} "
            f"← {best.strategy} / {best.session} / SL {best.sl_ticks}틱 / {best.exit_mode}"
        )
    lines.append("")
    return "\n".join(lines)


def _sec8_pyramid(df: pd.DataFrame) -> str:
    """불타기 트리거 효과 분석 — Phase C 결과"""
    if "pyramid_trigger" not in df.columns:
        return ""
    lines = ["## 8. 불타기 트리거 효과 분석 (Phase C)\n"]
    lines.append("| 비중 ID | 트리거 | 평균 승률 | 평균 기대값 | 평균 Sharpe | 평균 MDD | 건수 |")
    lines.append("|---------|--------|-----------|------------|------------|---------|------|")

    ev_col = "expected_value" in df.columns
    pid    = {0: "P3(OFF)", 30: "P4(30틱)", 40: "P5(40틱)", 50: "P6(50틱)"}

    for trigger in sorted(df["pyramid_trigger"].unique()):
        sub = df[df["pyramid_trigger"] == trigger]
        if sub.empty:
            continue
        ev_str = f"${sub.expected_value.mean():+.2f}" if ev_col else "—"
        lines.append(
            f"| {pid.get(trigger, str(trigger))} | {'OFF' if trigger==0 else f'{trigger}틱'} "
            f"| {_pct(sub.win_rate.mean())} "
            f"| {ev_str} "
            f"| {sub.sharpe.mean():.2f} "
            f"| {_pct(sub.mdd.mean())} "
            f"| {len(sub):,} |"
        )

    # P3(OFF) 대비 개선율
    base = df[df["pyramid_trigger"] == 0]
    if not base.empty and ev_col:
        base_ev = base["expected_value"].mean()
        lines.append("\n### P3(OFF) 대비 기대값 개선율\n")
        for trigger in sorted(df["pyramid_trigger"].unique()):
            if trigger == 0:
                continue
            sub = df[df["pyramid_trigger"] == trigger]
            if sub.empty:
                continue
            delta = sub["expected_value"].mean() - base_ev
            mark = "✅ 합격" if delta / max(abs(base_ev), 1e-6) >= 0.10 else "❌ 미달"
            lines.append(
                f"- **{trigger}틱 트리거**: 기대값 Δ${delta:+.2f} "
                f"(개선율 {delta/max(abs(base_ev),1e-6)*100:+.1f}%) → {mark}"
            )
    lines.append("")
    return "\n".join(lines)


def _sec6_recommendation(df: pd.DataFrame) -> str:
    """종합 최적 설정 권고"""
    lines = ["## 6. 종합 최적 설정 권고\n"]

    # 필터 통과 결과
    filtered = df[df["passed_filter"] == 1] if "passed_filter" in df.columns else df
    pool     = filtered if not filtered.empty else df
    top      = pool.nlargest(10, "win_rate")

    if top.empty:
        lines.append("*필터 통과 결과 없음 — 조건 완화 후 재탐색 권장*")
        return "\n".join(lines)

    best = top.iloc[0]

    lines.append("### ✅ 1순위 권고 설정\n")
    lines.append(f"| 항목 | 값 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 전략 | **{best.strategy}** |")
    lines.append(f"| 계약 수 | **{best.contracts}계약** |")
    lines.append(f"| SL 크기 | **{best.sl_ticks}틱** (${best.sl_ticks * MNQ_TICK_VALUE * best.contracts:.0f}) |")
    lines.append(f"| R:R | **1:{best.rr_ratio}** (TP = {int(best.sl_ticks * best.rr_ratio)}틱) |")
    lines.append(f"| 청산모드 | **{best.exit_mode}** |")
    lines.append(f"| 세션 | **{best.session}** |")
    lines.append(f"| 승률 | **{_pct(best.win_rate)}** |")
    lines.append(f"| Sharpe | **{best.sharpe:.2f}** |")
    lines.append(f"| MDD | **{_pct(best.mdd)}** |")
    lines.append(f"| 총 수익률 | **{_pct(best.total_return)}** |")
    lines.append(f"| 거래 수 | **{best.total_trades}** |")

    lines.append("\n### TOP 10 조합 (승률 순)\n")
    lines.append("| 순위 | 전략 | 계약 | SL | R:R | 청산 | 세션 | 승률 | Sharpe | MDD | 수익률 |")
    lines.append("|------|------|------|-----|-----|------|------|------|--------|-----|--------|")
    for rank, (_, r) in enumerate(top.iterrows(), 1):
        marker = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else f"{rank}"))
        lines.append(
            f"| {marker} | {r.strategy} | {r.contracts}계약 | {r.sl_ticks}틱 "
            f"| 1:{r.rr_ratio} | {r.exit_mode} | {r.session} "
            f"| {_pct(r.win_rate)} | {r.sharpe:.2f} | {_pct(r.mdd)} | {_pct(r.total_return)} |"
        )

    lines.append("\n### 설정 적용 방법 (Python)\n")
    lines.append("```python")
    lines.append("from strategy.mnq_strategy_v2 import StrategyConfig, StrategyMode, ExitConfig")
    lines.append("")
    lines.append(f"cfg = StrategyConfig(mode=StrategyMode.{best.strategy.upper().replace('-','_')})")
    ecfg_str = (
        f"ExitConfig(\n"
        f"    exit_mode               = \"{best.exit_mode}\",\n"
        f"    stop_ticks              = {best.sl_ticks},\n"
        f"    target_ticks            = {int(best.sl_ticks * best.rr_ratio)},\n"
        f"    trailing_ticks          = {max(10, int(best.sl_ticks * best.rr_ratio * 0.25))},\n"
        f"    trailing_activate_ticks = {best.sl_ticks},\n"
        f"    base_contracts          = {best.contracts},\n"
        f")"
    )
    lines.append(f"ecfg = {ecfg_str}")
    lines.append("cfg.trend_macd = cfg.cloud_bb = cfg.reversal = ecfg")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


# ─── 메인 리포트 빌더 ────────────────────────────────────────────────────────

def build_report(
    df: pd.DataFrame | None = None,
    csv_path: Path = CSV_PATH,
    phase: str = "FULL",
) -> None:
    if df is None:
        suffix   = f"_{phase}" if phase != "FULL" else ""
        csv_path = Path(f"report/grid_results{suffix}.csv")
        df = _load(csv_path)

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    phase_labels = {
        "A": "Phase A — 세션 × 전략 적합도",
        "B": "Phase B — SL × TP 매트릭스",
        "C": "Phase C — 불타기 트리거 최적화",
        "D": "Phase D — 변동성 필터 최적화",
        "FULL": "FULL — 전수 탐색",
    }

    header = f"""# MNQ 백테스트 리포트 v3.0
> 생성일시: {now}
> 실행 단계: **{phase_labels.get(phase, phase)}**
> 유효 결과: {len(df):,}개

## 평가 기준 (KPI)
| 지표 | 최소 기준 | 목표 |
|------|---------|------|
| 승률 | ≥ 45% | ≥ 55% |
| 손익비 | ≥ 1.5 | ≥ 2.0 |
| 기대값 | ≥ +$2.50 | ≥ +$5.00 |
| MDD | ≤ 15% | ≤ 10% |
| Sharpe | ≥ 0.8 | ≥ 1.5 |
| 연속 손실 | ≤ 8회 | ≤ 5회 |

---
"""

    # Phase별 필요 섹션 결정
    sec7 = _sec7_filter(df)
    sec8 = _sec8_pyramid(df)

    sections = [header, _sec1_top5(df), "---\n", _sec2_session(df), "---\n",
                _sec3_contracts(df), "---\n", _sec4_heatmap(df), "---\n",
                _sec5_exit_mode(df), "---\n"]
    if sec8:
        sections += [sec8, "---\n"]
    if sec7:
        sections += [sec7, "---\n"]
    sections.append(_sec6_recommendation(df))

    # Phase별 파일 저장 (append 방식 — 덮어쓰기 금지)
    out_path = Path(f"report/리포트_{phase}.md") if phase != "FULL" else REPORT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"\n[완료] 리포트 생성 완료: {out_path.resolve()}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MNQ 리포트 생성기 v3.0")
    parser.add_argument("--csv", default=str(CSV_PATH),
        help=f"그리드 탐색 결과 CSV 경로 (기본: {CSV_PATH})")
    parser.add_argument("--phase", default="FULL",
        choices=["A", "B", "C", "D", "FULL"],
        help="Phase 지정 (기본=FULL)")
    args = parser.parse_args()
    build_report(csv_path=Path(args.csv), phase=args.phase)


if __name__ == "__main__":
    main()
