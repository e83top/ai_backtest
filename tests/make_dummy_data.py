"""
테스트용 가상 MNQ 1분봉 데이터 생성기.
실제 NT8 데이터가 없을 때 모든 테스트에 사용.
"""
import numpy as np
import pandas as pd
from pathlib import Path


def make_mnq_dummy(
    n_bars: int = 3000,
    start: str = "2024-01-02 08:00:00",
    seed: int = 42,
    save_csv: bool = True,
    save_parquet: bool = True,
) -> pd.DataFrame:
    """
    MNQ 특성을 모사한 가상 1분봉 OHLCV + RawMid 데이터 생성.
    Eastern Time 기준, NaN 없음.
    """
    rng = np.random.default_rng(seed)

    # 거래 시간(ET)만 포함: 평일 08:00~21:00 (런던+뉴욕 포함)
    times = pd.date_range(start=start, periods=n_bars, freq="1min", tz="America/New_York")

    # MNQ 가격: 추세 구간 + 조정 구간이 반복되는 현실적 패턴 (ADX 상승 유도)
    base    = 18000.0
    # 200바 단위로 추세 방향이 바뀌는 구조적 랜덤워크
    segment = 200
    price_changes = []
    for seg in range(0, n_bars, segment):
        direction = rng.choice([-1, 1])
        seg_len   = min(segment, n_bars - seg)
        # 추세 구간: 일정 방향으로 편향된 변동
        changes = rng.normal(direction * 0.8, 1.5, seg_len)
        price_changes.extend(changes)
    close   = base + np.cumsum(price_changes) * 0.25

    spread  = rng.uniform(1.0, 5.0, n_bars)               # 충분한 고저 스프레드
    high    = close + spread
    low     = close - spread
    open_   = close + rng.normal(0, 0.5, n_bars)

    # Volume: 런던/뉴욕 시간대에 높게
    hour    = times.hour
    vol_base = np.where((hour >= 8) & (hour < 14), 800,
               np.where((hour >= 14) & (hour < 21), 1200, 200))
    volume  = (vol_base + rng.integers(0, 400, n_bars)).astype(float)

    # RawMid: 26/52 기간 이동 중간값 (단순화)
    mid_series = (high + low) / 2
    raw_mid26 = pd.Series(mid_series).rolling(26, min_periods=1).mean().values
    raw_mid52 = pd.Series(mid_series).rolling(52, min_periods=1).mean().values

    df = pd.DataFrame({
        "Time":     times.strftime("%Y-%m-%d %H:%M:%S"),
        "Open":     np.round(open_, 2),
        "High":     np.round(high,  2),
        "Low":      np.round(low,   2),
        "Close":    np.round(close, 2),
        "Volume":   volume,
        "RawMid26": np.round(raw_mid26, 2),
        "RawMid52": np.round(raw_mid52, 2),
    })

    out_dir = Path(__file__).parent.parent / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    if save_csv:
        csv_path = out_dir / "MNQ_TEST_1min.csv"
        df.to_csv(csv_path, index=False)
        print(f"[dummy] CSV 저장: {csv_path}")

    if save_parquet:
        pq_path = out_dir / "MNQ_TEST_1min.parquet"
        df.to_parquet(pq_path, index=False)
        print(f"[dummy] Parquet 저장: {pq_path}")

    return df


if __name__ == "__main__":
    make_mnq_dummy()
