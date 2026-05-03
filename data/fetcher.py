"""
NT8 데이터 로더 — CSV/Parquet 읽기, DST 처리, 세션 분리
"""
import pandas as pd
from pathlib import Path
from typing import Literal

from config.settings import (
    NT8_TIME_FORMAT,
    SESSION_LONDON_START, SESSION_LONDON_END,
    SESSION_NY_START, SESSION_NY_END, SESSION_NY_OPEN_END,
)


def load_nt8_data(
    file_path: str | Path,
    fmt: Literal["csv", "parquet"] = "parquet",
) -> pd.DataFrame:
    """
    NT8에서 내보낸 MNQ 데이터를 로드하고 UTC 인덱스로 변환.

    반환 컬럼: Open, High, Low, Close, Volume, RawMid26, RawMid52
    인덱스:    DatetimeIndex (UTC)
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일 없음: {path}")

    if fmt == "parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, parse_dates=False)

    df = _validate_columns(df)
    df = _convert_to_utc(df)
    df = _remove_duplicate_index(df)
    return df


def _validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    필수 컬럼 존재 여부 검증 및 표준 컬럼명 정규화.
    - Time: parquet은 인덱스로 존재하므로 컬럼 목록에서 제외
    - RawMid26/52: NT8 미포함 시 NaN으로 채워 호환성 유지
    """
    required = ["Open", "High", "Low", "Close", "Volume"]
    optional = ["RawMid26", "RawMid52"]

    # 소문자 기준 컬럼명 정규화
    all_targets = required + optional
    col_map = {c.lower().replace(" ", ""): c for c in all_targets}
    rename_dict = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "")
        if key in col_map:
            rename_dict[col] = col_map[key]
    df = df.rename(columns=rename_dict)

    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise ValueError(f"NT8 데이터 필수 컬럼 누락: {missing_required}")

    # 선택 컬럼 누락 시 NaN으로 채움 (전략 v2에서 미사용)
    for col in optional:
        if col not in df.columns:
            df[col] = float("nan")

    return df[required + optional].copy()


def _convert_to_utc(df: pd.DataFrame) -> pd.DataFrame:
    """
    NT8 Time(Eastern Time) → UTC DatetimeIndex 변환.
    - CSV:     Time 컬럼 존재 → set_index 후 ET→UTC 변환
    - Parquet: Time이 이미 인덱스 (tz-naive) → ET로 간주 후 UTC 변환
    """
    if "Time" in df.columns:
        df["Time"] = pd.to_datetime(df["Time"], format=NT8_TIME_FORMAT)
        df = df.set_index("Time")

    if df.index.tz is None:
        df.index = df.index.tz_localize(
            "America/New_York", ambiguous="infer", nonexistent="shift_forward"
        )
    df.index = df.index.tz_convert("UTC")
    return df


def _remove_duplicate_index(df: pd.DataFrame) -> pd.DataFrame:
    """DST 전환 또는 NT8 내보내기 오류로 인한 중복 타임스탬프 제거."""
    dup_count = df.index.duplicated().sum()
    if dup_count > 0:
        print(f"[fetcher] 중복 타임스탬프 {dup_count}건 제거")
        df = df[~df.index.duplicated(keep="first")]
    return df


# ─── 세션 분리 ────────────────────────────────────────────

def filter_session(
    df: pd.DataFrame,
    session: Literal["london", "ny", "all", "S1", "S2", "S3", "S4"] = "all",
) -> pd.DataFrame:
    """
    UTC 인덱스 기준으로 세션 필터링 (ET 기준 세션 ID 지원).

    세션 ID 매핑 (ET 기준, UTC 내부 처리):
      S1 / london : 런던   03:00~09:30 ET  (07:00~13:30 UTC EDT)
      S2 / ny     : 뉴욕   09:30~11:30 ET  (13:30~15:30 UTC EDT)
      S3          : 복합   03:00~11:30 ET  (07:00~15:30 UTC EDT)
      S4          : 오픈30분 09:30~10:00 ET (13:30~14:00 UTC EDT)
    """
    # 별칭 정규화
    alias = {"london": "S1", "ny": "S2"}
    session = alias.get(session, session)

    if session == "all":
        return df

    from datetime import time as dtime

    def _t(s: str) -> dtime:
        h, m = map(int, s.split(":"))
        return dtime(h, m)

    t = df.index.time

    if session == "S1":
        mask = (t >= _t(SESSION_LONDON_START)) & (t < _t(SESSION_LONDON_END))
    elif session == "S2":
        mask = (t >= _t(SESSION_NY_START)) & (t < _t(SESSION_NY_END))
    elif session == "S3":
        lon  = (t >= _t(SESSION_LONDON_START)) & (t < _t(SESSION_LONDON_END))
        ny   = (t >= _t(SESSION_NY_START))      & (t < _t(SESSION_NY_END))
        mask = lon | ny
    elif session == "S4":
        mask = (t >= _t(SESSION_NY_START)) & (t < _t(SESSION_NY_OPEN_END))
    else:
        raise ValueError(f"알 수 없는 세션: {session!r}  (S1/S2/S3/S4/london/ny/all)")

    return df[mask]


def split_sessions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """S1~S4 + 전체 데이터프레임 딕셔너리로 분리 반환."""
    return {
        "S1": filter_session(df, "S1"),
        "S2": filter_session(df, "S2"),
        "S3": filter_session(df, "S3"),
        "S4": filter_session(df, "S4"),
        "all": df,
    }


# ─── 편의 함수 ────────────────────────────────────────────

def load_and_split(
    file_path: str | Path,
    fmt: Literal["csv", "parquet"] = "parquet",
) -> dict[str, pd.DataFrame]:
    """로드 + 세션 분리를 한 번에 수행."""
    df = load_nt8_data(file_path, fmt)
    return split_sessions(df)
