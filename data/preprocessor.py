"""
지표 계산 모듈 — NT8 원시 OHLCV에서 전략 v2용 지표 재계산 (pandas-ta)
Look-ahead Bias 방지: 모든 지표는 shift(1) 적용 후 시그널 판단

출력 컬럼 (소문자 정규화):
  open, high, low, close, volume, rawmid26, rawmid52
  ema8, ema200, mid26, mid52
  macd_line, macd_signal
  bb_upper, bb_mid, bb_lower
  atr, adx, session_start
"""
import pandas as pd
import pandas_ta as ta
from datetime import time as dtime

from config.settings import (
    EMA_FAST_PERIOD, EMA_SLOW_PERIOD,
    ATR_PERIOD, ADX_PERIOD,
    MNQ_TICK_SIZE,
    SESSION_LONDON_START, SESSION_NY_START,
)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    NT8 원시 데이터에 전략 v2 필요 지표를 모두 추가하여 반환.
    - 컬럼명 소문자 정규화 (Open→open 등)
    - 모든 지표 shift(1) 적용 → look-ahead bias 방지
    - session_start: 런던(08:00 UTC) / 뉴욕(13:30 UTC) 첫 봉 True
    """
    df = df.copy()

    # 컬럼명 소문자 정규화
    df.columns = df.columns.str.lower()

    # ── EMA ──────────────────────────────────────────────
    df["ema8"]   = ta.ema(df["close"], length=EMA_FAST_PERIOD).shift(1)
    df["ema200"] = ta.ema(df["close"], length=EMA_SLOW_PERIOD).shift(1)

    # ── 기준선 (Kijun-sen) — 기간 내 (최고+최저)/2 ──────────
    df["mid26"] = (
        (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2
    ).shift(1)
    df["mid52"] = (
        (df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2
    ).shift(1)

    # ── MACD (fast=5, slow=10, signal=10) ────────────────
    macd = ta.macd(df["close"], fast=5, slow=10, signal=10)
    df["macd_line"]   = macd["MACD_5_10_10"].shift(1)
    df["macd_signal"] = macd["MACDs_5_10_10"].shift(1)

    # ── 볼린저밴드 (period=20, std=2) ──────────────────────
    bb = ta.bbands(df["close"], length=20, std=2.0)
    df["bb_upper"] = bb["BBU_20_2.0_2.0"].shift(1)
    df["bb_mid"]   = bb["BBM_20_2.0_2.0"].shift(1)
    df["bb_lower"] = bb["BBL_20_2.0_2.0"].shift(1)

    # ── ATR / ADX (변동성 필터용) ────────────────────────
    atr_pts = ta.atr(df["high"], df["low"], df["close"], length=ATR_PERIOD)
    df["atr"] = (atr_pts / MNQ_TICK_SIZE).shift(1)   # 포인트 → 틱 변환

    adx_raw = ta.adx(df["high"], df["low"], df["close"], length=ADX_PERIOD)
    df["adx"] = adx_raw[f"ADX_{ADX_PERIOD}"].shift(1)

    # ── session_start: 세션 첫 봉 마킹 (UTC 인덱스 기준) ──
    london_start = dtime(*map(int, SESSION_LONDON_START.split(":")))
    ny_start     = dtime(*map(int, SESSION_NY_START.split(":")))
    t = df.index.time
    df["session_start"] = (t == london_start) | (t == ny_start)

    # ── NaN 제거 (EMA200 웜업 구간) ─────────────────────
    warmup = EMA_SLOW_PERIOD + 5   # 205봉
    df = df.iloc[warmup:].copy()

    return df


def apply_volatility_filter(
    df: pd.DataFrame,
    atr_adx_ratio: float,
    adx_threshold: float,
) -> pd.Series:
    """
    변동성 필터 마스크 반환.
    조건: (ATR * ratio > ADX) OR (ADX < threshold) → 매매 금지(False)
    """
    cond_whipsaw  = df["atr"] * atr_adx_ratio > df["adx"]   # 과변동 구간
    cond_sideways = df["adx"] < adx_threshold                # 무추세 구간
    tradeable = ~(cond_whipsaw | cond_sideways)
    return tradeable



def resample_ohlcv(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    """
    1분봉 OHLCV를 상위 타임프레임으로 리샘플링.
    컬럼명 대소문자 무관 (fetcher 원본=대문자, indicators 이후=소문자 모두 지원).
    지표 계산은 리샘플 후 calculate_indicators() 로 처리.
    tf_minutes=1 이면 원본 그대로 반환.
    """
    if tf_minutes <= 1:
        return df

    # 컬럼명 소문자 정규화 (대문자 Open/High... → open/high...)
    df = df.copy()
    df.columns = df.columns.str.lower()

    rule = f"{tf_minutes}min"
    agg: dict = {}
    col_map = {"open": "first", "high": "max", "low": "min",
               "close": "last", "volume": "sum"}
    for col, func in col_map.items():
        if col in df.columns:
            agg[col] = func
    for col in ("rawmid26", "rawmid52"):
        if col in df.columns:
            agg[col] = "last"

    resampled = df.resample(rule, label="right", closed="right").agg(agg)
    resampled = resampled.dropna(subset=["close"])
    return resampled


def resample_context(df: pd.DataFrame, tf: str = "15min") -> pd.DataFrame:
    """
    상위 타임프레임 리샘플링 — EMA200 방향 동기화용.
    반환: tf 봉 기준의 ema_slow 컬럼 포함 데이터프레임
    """
    ctx = df[["open", "high", "low", "close", "volume"]].resample(tf).agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()

    ctx["ema_slow_ctx"] = ta.ema(ctx["close"], length=EMA_SLOW_PERIOD).shift(1)
    return ctx[["ema_slow_ctx"]]
