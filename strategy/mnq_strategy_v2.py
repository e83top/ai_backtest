"""
MNQ 전략 v2.0
전략 구성: TrendMACD / CloudBB / Reversal (전환매매)
"""

import numpy as np
import pandas as pd
from enum import Enum
from dataclasses import dataclass, field


# ─────────────────────────────────────────
# 전략 선택 모드
# ─────────────────────────────────────────
class StrategyMode(Enum):
    TREND_MACD  = "TrendMACD"   # 전략 A: MACD 크로스 + EMA8 돌파
    CLOUD_BB    = "CloudBB"     # 전략 B: BB 구름대 수렴 + EMA8 안착
    REVERSAL    = "Reversal"    # 전략 C: 전환매매 (추세 소진 반전)
    ALL         = "ALL"         # 전략 A+B+C 동시 활성


# ─────────────────────────────────────────
# 전략별 손절/익절 설정 (config에서 개별 지정)
# ─────────────────────────────────────────
@dataclass
class ExitConfig:
    exit_mode:               str   = "ScaleOut"  # Ticks | RR | ScaleOut | Trailing
    stop_ticks:              int   = 80           # Phase B 결과: 80틱 우위
    rr_ratio:                float = 3.0          # 백테스트 확정 RR
    target_ticks:            int   = 160          # 160틱 TP (RR 기준 조정값)
    scale_out_pct:           float = 0.5          # ScaleOut 1차 청산 비율
    trailing_ticks:          int   = 40    # 트레일링 거리 틱
    trailing_activate_ticks: int   = 80    # 트레일링 활성화 최소 수익 틱
    pyramid_enabled:         bool  = True         # Phase C: EV 70~150% 향상
    pyramid_trigger_ticks:   int   = 50           # 통일 기본값
    base_contracts:          int   = 1     # 기본 계약 수 (1/2/3)


@dataclass
class StrategyConfig:
    mode: StrategyMode = StrategyMode.ALL

    # 정배열 판정 (EMA8 제외 — EMA200 + 기준선26/52만)
    # 정배열: EMA200 < Mid52 < Mid26
    # 역배열: EMA200 > Mid52 > Mid26

    # 전략 A — TrendMACD (5분봉 / S1 런던 최적)
    trend_macd: ExitConfig = field(default_factory=lambda: ExitConfig(
        exit_mode="ScaleOut", stop_ticks=80, rr_ratio=3.0, target_ticks=160,
        scale_out_pct=0.5, trailing_ticks=40, trailing_activate_ticks=80,
        pyramid_enabled=True, pyramid_trigger_ticks=50,
    ))

    # 전략 B — CloudBB (1분봉 / S1·S2 최적)
    cloud_bb: ExitConfig = field(default_factory=lambda: ExitConfig(
        exit_mode="ScaleOut", stop_ticks=80, rr_ratio=3.0, target_ticks=160,
        scale_out_pct=0.5, trailing_ticks=40, trailing_activate_ticks=80,
        pyramid_enabled=True, pyramid_trigger_ticks=30,
    ))

    # 전략 C — Reversal (2분봉 / S2 뉴욕 최적)
    reversal: ExitConfig = field(default_factory=lambda: ExitConfig(
        exit_mode="ScaleOut", stop_ticks=80, rr_ratio=3.0, target_ticks=160,
        scale_out_pct=0.5, trailing_ticks=40, trailing_activate_ticks=80,
        pyramid_enabled=True, pyramid_trigger_ticks=50,
    ))

    # 전환매매 추세 소진 기준
    reversal_min_ticks:  int = 900    # 소진 판정 최소 틱
    reversal_max_ticks:  int = 1000   # 소진 판정 최대 틱 (경계 표시용)
    swing_window:        int = 200    # 스윙 고/저점 탐지 롤링 윈도우 (봉 수)

    # BB 파라미터
    bb_period: int = 20
    bb_std:    float = 2.0

    # MACD 파라미터
    macd_fast:   int = 5
    macd_slow:   int = 10
    macd_signal: int = 10

    # MNQ 상수
    tick_size: float = 0.25


# ─────────────────────────────────────────
# 신호 결과 컨테이너
# ─────────────────────────────────────────
@dataclass
class Signal:
    direction: int        # +1 LONG / -1 SHORT / 0 없음
    strategy:  str        # "TrendMACD" / "CloudBB" / "Reversal"
    bar_index: int


# ─────────────────────────────────────────
# 공통 유틸리티
# ─────────────────────────────────────────
def _bullish_alignment(ema200: pd.Series, mid52: pd.Series, mid26: pd.Series) -> pd.Series:
    """정배열: EMA200 < Mid52 < Mid26"""
    return (ema200 < mid52) & (mid52 < mid26)


def _bearish_alignment(ema200: pd.Series, mid52: pd.Series, mid26: pd.Series) -> pd.Series:
    """역배열: EMA200 > Mid52 > Mid26"""
    return (ema200 > mid52) & (mid52 > mid26)


def _macd_golden_cross(macd_line: pd.Series, signal_line: pd.Series) -> pd.Series:
    """MACD 골드크로스: 이전 봉 below → 현재 봉 above"""
    prev_below = macd_line.shift(1) < signal_line.shift(1)
    curr_above = macd_line >= signal_line
    return prev_below & curr_above


def _macd_dead_cross(macd_line: pd.Series, signal_line: pd.Series) -> pd.Series:
    """MACD 데드크로스: 이전 봉 above → 현재 봉 below"""
    prev_above = macd_line.shift(1) >= signal_line.shift(1)
    curr_below = macd_line < signal_line
    return prev_above & curr_below


def _macd_bullish_zone(macd_line: pd.Series, signal_line: pd.Series) -> pd.Series:
    """MACD 골드크로스 이후 다음 데드크로스 전까지 True"""
    gold  = _macd_golden_cross(macd_line, signal_line)
    dead  = _macd_dead_cross(macd_line, signal_line)
    zone  = np.zeros(len(macd_line), dtype=bool)
    state = False
    for i in range(len(macd_line)):
        if gold.iloc[i]:
            state = True
        if dead.iloc[i]:
            state = False
        zone[i] = state
    return pd.Series(zone, index=macd_line.index)


def _macd_bearish_zone(macd_line: pd.Series, signal_line: pd.Series) -> pd.Series:
    """MACD 데드크로스 이후 다음 골드크로스 전까지 True"""
    gold  = _macd_golden_cross(macd_line, signal_line)
    dead  = _macd_dead_cross(macd_line, signal_line)
    zone  = np.zeros(len(macd_line), dtype=bool)
    state = False
    for i in range(len(macd_line)):
        if dead.iloc[i]:
            state = True
        if gold.iloc[i]:
            state = False
        zone[i] = state
    return pd.Series(zone, index=macd_line.index)


# ─────────────────────────────────────────
# 전략 A — TrendMACD
# ─────────────────────────────────────────
def signal_trend_macd(
    close: pd.Series,
    open_: pd.Series,
    ema8: pd.Series,
    ema200: pd.Series,
    mid26: pd.Series,
    mid52: pd.Series,
    macd_line: pd.Series,
    signal_line: pd.Series,
) -> pd.Series:
    """
    LONG: 정배열 + MACD 골드존 + 캔들 몸통 중간값 > EMA8 or Close > EMA8
    SHORT: 역배열 + MACD 베어존 + 대칭 조건
    반환: +1 LONG / -1 SHORT / 0 없음
    """
    bull_align = _bullish_alignment(ema200, mid52, mid26)
    bear_align = _bearish_alignment(ema200, mid52, mid26)

    macd_bull = _macd_bullish_zone(macd_line, signal_line)
    macd_bear = _macd_bearish_zone(macd_line, signal_line)

    # 캔들 몸통 중간값 (look-ahead 방지: 현재 봉 open/close 사용)
    body_mid = (open_ + close) / 2

    long_entry  = bull_align & macd_bull & ((body_mid > ema8) | (close > ema8))
    short_entry = bear_align & macd_bear & ((body_mid < ema8) | (close < ema8))

    result = pd.Series(0, index=close.index)
    result[long_entry]  =  1
    result[short_entry] = -1
    return result


# ─────────────────────────────────────────
# 전략 B — CloudBB
# ─────────────────────────────────────────
def signal_cloud_bb(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    ema8: pd.Series,
    ema200: pd.Series,
    mid26: pd.Series,
    mid52: pd.Series,
    bb_upper: pd.Series,
    bb_lower: pd.Series,
    bb_mid: pd.Series,       # BB 중심선 (SMA20)
) -> pd.Series:
    """
    주 진입: 정/역배열 + BB 수렴(상하단 중 하나) + BB 터치 후 EMA8 돌파
    대체 진입: BB 중심선이 구름대 안 + EMA8 안착 (1봉 종가)
    반환: +1 LONG / -1 SHORT / 0 없음
    """
    bull_align = _bullish_alignment(ema200, mid52, mid26)
    bear_align = _bearish_alignment(ema200, mid52, mid26)

    # 구름대 범위
    cloud_top    = mid26   # 정배열 기준 (Mid26 > Mid52)
    cloud_bottom = mid52

    # BB 수렴: 상단 또는 하단 중 하나라도 구름대 안
    bb_upper_in_cloud = bb_upper <= cloud_top
    bb_lower_in_cloud = bb_lower >= cloud_bottom
    bb_converged = bb_upper_in_cloud | bb_lower_in_cloud

    # BB 터치 (이전 봉 터치 → 현재 봉 EMA8 돌파)
    # bb_lower/upper는 preprocessor에서 이미 shift(1) 적용됨
    # 이전 봉 저/고가와 비교 시 bb 컬럼에 추가 shift 불필요
    bb_lower_touched = low.shift(1) <= bb_lower
    bb_upper_touched = high.shift(1) >= bb_upper

    # 주 진입
    main_long  = bull_align & bb_converged & bb_lower_touched & (close > ema8)
    main_short = bear_align & bb_converged & bb_upper_touched & (close < ema8)

    # 대체 진입: BB 중심선이 구름대 안 + EMA8 안착
    bb_mid_in_cloud = (bb_mid > cloud_bottom) & (bb_mid < cloud_top)
    alt_long  = bull_align & bb_mid_in_cloud & (close > ema8)
    alt_short = bear_align & bb_mid_in_cloud & (close < ema8)

    long_entry  = main_long  | alt_long
    short_entry = main_short | alt_short

    result = pd.Series(0, index=close.index)
    result[long_entry]  =  1
    result[short_entry] = -1
    return result


# ─────────────────────────────────────────
# 전략 C — Reversal (전환매매)
# ─────────────────────────────────────────
def _session_swing(
    high: pd.Series,
    low: pd.Series,
    session_start_mask: pd.Series,
    window: int = 200,
) -> tuple[pd.Series, pd.Series]:
    """
    세션 시작 시 리셋 + 200봉 롤링으로 스윙 고점/저점 계산
    세션 내 누적 최고가/최저가와 롤링 200봉 중 더 보수적인 값 사용
    """
    swing_high = pd.Series(np.nan, index=high.index)
    swing_low  = pd.Series(np.nan, index=low.index)

    session_high = np.nan
    session_low  = np.nan

    for i in range(len(high)):
        # 세션 시작 시 리셋
        if session_start_mask.iloc[i]:
            session_high = high.iloc[i]
            session_low  = low.iloc[i]
        else:
            if not np.isnan(session_high):
                session_high = max(session_high, high.iloc[i])
                session_low  = min(session_low,  low.iloc[i])

        # 200봉 롤링 고/저점
        start_idx = max(0, i - window + 1)
        roll_high = high.iloc[start_idx:i+1].max()
        roll_low  = low.iloc[start_idx:i+1].min()

        # 세션 기준과 롤링 기준 중 더 넓은 범위 사용
        swing_high.iloc[i] = max(session_high, roll_high) if not np.isnan(session_high) else roll_high
        swing_low.iloc[i]  = min(session_low,  roll_low)  if not np.isnan(session_low)  else roll_low

    return swing_high, swing_low


def signal_reversal(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    ema8: pd.Series,
    macd_line: pd.Series,
    signal_line: pd.Series,
    session_start_mask: pd.Series,  # 세션 시작 봉 True
    cfg: StrategyConfig,
) -> pd.Series:
    """
    상승 소진 → SHORT 전환: 롤링 저점 대비 현재 고점 >= 900틱 + MACD 데드크로스 + Close < EMA8
    하락 소진 → LONG 전환:  롤링 고점 대비 현재 저점 >= 900틱 + MACD 골드크로스 + Close > EMA8
    정/역배열 조건 없음 (추세 소진 기반 역추세 진입)
    반환: +1 LONG / -1 SHORT / 0 없음
    """
    tick = cfg.tick_size
    min_ticks = cfg.reversal_min_ticks

    swing_high, swing_low = _session_swing(high, low, session_start_mask, cfg.swing_window)

    # 상승 소진 틱 (최근 저점 → 현재 고점)
    up_ticks   = (high - swing_low) / tick
    # 하락 소진 틱 (최근 고점 → 현재 저점)
    down_ticks = (swing_high - low) / tick

    up_exhausted   = up_ticks   >= min_ticks   # 상승 소진 경보
    down_exhausted = down_ticks >= min_ticks   # 하락 소진 경보

    # MACD 크로스 이후 유효 구간 (다음 크로스 전까지)
    macd_bear_zone = _macd_bearish_zone(macd_line, signal_line)
    macd_bull_zone = _macd_bullish_zone(macd_line, signal_line)

    # 상승 소진 후 데드크로스 발생 → SHORT 진입 대기 → EMA8 하향 돌파
    short_entry = up_exhausted & macd_bear_zone & (close < ema8)
    # 하락 소진 후 골드크로스 발생 → LONG 진입 대기 → EMA8 상향 돌파
    long_entry  = down_exhausted & macd_bull_zone & (close > ema8)

    result = pd.Series(0, index=close.index)
    result[long_entry]  =  1
    result[short_entry] = -1
    return result


# ─────────────────────────────────────────
# 통합 신호 생성기
# ─────────────────────────────────────────
def generate_signals(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """
    df 필수 컬럼:
      open, high, low, close, volume
      ema8, ema200, mid26, mid52
      macd_line, macd_signal
      bb_upper, bb_lower, bb_mid
      session_start  (bool: 세션 첫 봉 True)

    반환: df에 signal_A / signal_B / signal_C / signal_final 컬럼 추가
      +1 LONG / -1 SHORT / 0 없음
    """
    out = df.copy()

    # ── 전략 A ──
    if cfg.mode in (StrategyMode.TREND_MACD, StrategyMode.ALL):
        out["signal_A"] = signal_trend_macd(
            close=df["close"], open_=df["open"],
            ema8=df["ema8"], ema200=df["ema200"],
            mid26=df["mid26"], mid52=df["mid52"],
            macd_line=df["macd_line"], signal_line=df["macd_signal"],
        )
    else:
        out["signal_A"] = 0

    # ── 전략 B ──
    if cfg.mode in (StrategyMode.CLOUD_BB, StrategyMode.ALL):
        out["signal_B"] = signal_cloud_bb(
            close=df["close"], high=df["high"], low=df["low"],
            ema8=df["ema8"], ema200=df["ema200"],
            mid26=df["mid26"], mid52=df["mid52"],
            bb_upper=df["bb_upper"], bb_lower=df["bb_lower"], bb_mid=df["bb_mid"],
        )
    else:
        out["signal_B"] = 0

    # ── 전략 C ──
    if cfg.mode in (StrategyMode.REVERSAL, StrategyMode.ALL):
        out["signal_C"] = signal_reversal(
            close=df["close"], high=df["high"], low=df["low"],
            ema8=df["ema8"],
            macd_line=df["macd_line"], signal_line=df["macd_signal"],
            session_start_mask=df["session_start"],
            cfg=cfg,
        )
    else:
        out["signal_C"] = 0

    # ── 최종 신호 통합 (ALL 모드 충돌 처리) ──
    out["signal_final"] = _merge_signals(
        out["signal_A"], out["signal_B"], out["signal_C"]
    )

    return out


def _merge_signals(sig_a: pd.Series, sig_b: pd.Series, sig_c: pd.Series) -> pd.Series:
    """
    무상태(stateless) 신호 통합 — 포지션 전환·반전은 엔진이 담당.
    바별로 활성 신호들의 방향을 다수결로 합산:
      단일 방향 → 그대로 출력 (+1 또는 -1)
      2:1 충돌  → 다수 방향 출력
      1:1 충돌  → 0 (패스)
    엔진에서:
      position == 0 + signal ≠ 0 → 신규 진입
      position ≠ 0 + 반대 signal → 청산 후 반전 진입
    """
    from collections import Counter
    result = pd.Series(0, index=sig_a.index)

    for i in range(len(result)):
        active = [s for s in (sig_a.iloc[i], sig_b.iloc[i], sig_c.iloc[i]) if s != 0]
        if not active:
            continue
        cnt   = Counter(active)
        top2  = cnt.most_common(2)
        if len(top2) == 1 or top2[0][1] > top2[1][1]:
            result.iloc[i] = top2[0][0]
        # 동수 충돌 → 0 유지

    return result
