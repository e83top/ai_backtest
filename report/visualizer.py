"""
Plotly 인터랙티브 대시보드 — 세션별/로직별 성과 시각화
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_equity_curve(
    equity: pd.Series,
    title: str = "Equity Curve — MNQ 백테스트",
) -> go.Figure:
    """자본 곡선 단독 차트."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        mode="lines", name="자본",
        line=dict(color="#00bfff", width=1.5),
    ))
    fig.update_layout(
        title=title, xaxis_title="날짜", yaxis_title="자본 ($)",
        template="plotly_dark", height=400,
    )
    return fig


def plot_session_comparison(session_metrics: dict) -> go.Figure:
    """
    런던 / 뉴욕 / 전체 세션 성과 비교 바 차트.
    session_metrics: {"london": {...}, "ny": {...}, "all": {...}}
    """
    sessions = ["london", "ny", "all"]
    labels   = ["런던장 (03:00~09:30 ET)", "뉴욕장 (09:30~17:00 ET)", "전체"]
    metrics  = ["win_rate_pct", "expectancy_usd", "profit_factor"]
    m_labels = ["승률 (%)", "기댓값 ($)", "Profit Factor"]

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=m_labels,
    )

    colors = ["#4ec9b0", "#ce9178", "#dcdcaa"]

    for col_idx, (metric, m_label) in enumerate(zip(metrics, m_labels), start=1):
        values = [session_metrics.get(s, {}).get(metric, 0) for s in sessions]
        fig.add_trace(
            go.Bar(x=labels, y=values, marker_color=colors,
                   name=m_label, showlegend=False),
            row=1, col=col_idx,
        )

    fig.update_layout(
        title="세션별 성과 비교",
        template="plotly_dark", height=400,
    )
    return fig


def plot_monte_carlo(mc_result: dict, trades_pnl: pd.Series, n_show: int = 200) -> go.Figure:
    """
    Monte Carlo 시뮬레이션 경로 시각화.
    n_show개 무작위 경로 + P50/P95 선 표시.
    """
    from config.settings import INITIAL_CAPITAL
    import numpy as np

    pnl_arr = trades_pnl.values
    rng     = np.random.default_rng(seed=0)
    n_steps = len(pnl_arr)

    fig = go.Figure()

    paths = []
    for _ in range(min(n_show, 500)):
        path = INITIAL_CAPITAL + np.cumsum(rng.permutation(pnl_arr))
        paths.append(path)
        fig.add_trace(go.Scatter(
            y=path, mode="lines",
            line=dict(color="rgba(100,149,237,0.08)", width=1),
            showlegend=False,
        ))

    path_arr = np.array(paths)
    p50 = np.percentile(path_arr, 50, axis=0)
    p05 = np.percentile(path_arr, 5,  axis=0)

    fig.add_trace(go.Scatter(y=p50, mode="lines", name="중앙값 (P50)",
                             line=dict(color="#00bfff", width=2)))
    fig.add_trace(go.Scatter(y=p05, mode="lines", name="하위 5% (P5)",
                             line=dict(color="#ff4444", width=2, dash="dash")))

    fig.update_layout(
        title=f"Monte Carlo — 파산 확률 {mc_result['bankruptcy_prob']*100:.1f}%",
        xaxis_title="거래 번호", yaxis_title="자본 ($)",
        template="plotly_dark", height=450,
    )
    return fig


def plot_optimization_history(study) -> go.Figure:
    """Optuna 최적화 진행 이력 시각화."""
    import optuna.visualization as ov
    return ov.plot_optimization_history(study)


def plot_param_importances(study) -> go.Figure:
    """파라미터 중요도 차트 — 어떤 파라미터가 보상에 영향을 많이 미쳤는가."""
    import optuna.visualization as ov
    return ov.plot_param_importances(study)


def build_full_dashboard(
    equity: pd.Series,
    session_metrics: dict,
    mc_result: dict,
    trades_pnl: pd.Series,
    study=None,
    output_path: str = "report/dashboard.html",
) -> None:
    """
    전체 분석 결과를 단일 HTML 파일로 저장.
    브라우저에서 바로 열 수 있는 인터랙티브 보고서.
    """
    from plotly.io import write_html

    figs = [
        plot_equity_curve(equity),
        plot_session_comparison(session_metrics),
        plot_monte_carlo(mc_result, trades_pnl),
    ]
    if study is not None:
        figs.append(plot_optimization_history(study))
        figs.append(plot_param_importances(study))

    # 모든 차트를 세로로 연결하여 단일 HTML 저장
    combined = make_subplots(rows=len(figs), cols=1,
                             subplot_titles=[f.layout.title.text for f in figs])
    for i, f in enumerate(figs, start=1):
        for trace in f.data:
            combined.add_trace(trace, row=i, col=1)

    combined.update_layout(template="plotly_dark", height=500 * len(figs))
    write_html(combined, output_path, auto_open=False)
    print(f"[visualizer] 대시보드 저장: {output_path}")
