"""
NT8 틱 CSV -> N틱 OHLCV parquet 변환기
단일 파일 패스로 5개 틱 크기 동시 처리

CSV 형식: YYYYMMDD HHMMSS nanoseconds;last;bid;ask;vol (헤더 없음, 세미콜론 구분)
출력: data/raw/MNQ_tick_{N}T.parquet  (UTC DatetimeIndex)
"""
import pandas as pd
import numpy as np
from pathlib import Path

TICK_SIZES = [500, 1000, 1500, 2000, 3000]
CHUNK_SIZE = 1_000_000


def _parse_timestamp(ts_series: pd.Series) -> pd.DatetimeIndex:
    """YYYYMMDD HHMMSS nanoseconds -> ET naive datetime (초 단위 정밀도)"""
    clean = ts_series.str.strip().str[:15]   # "20260401 040000"
    return pd.to_datetime(clean, format="%Y%m%d %H%M%S")


def build_all_tick_bars(csv_path: str, output_dir: str = "data/raw") -> dict[int, str]:
    """
    단일 패스로 TICK_SIZES 모두 집계.
    반환: {n_ticks: parquet_path}
    """
    csv_path  = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    leftovers  = {n: [] for n in TICK_SIZES}      # 미완성 틱 누적
    bars_list  = {n: [] for n in TICK_SIZES}       # 완성 바 누적
    total_rows = 0

    reader = pd.read_csv(
        csv_path,
        sep=";",
        header=None,
        names=["ts", "last", "bid", "ask", "vol"],
        dtype={"last": "float32", "bid": "float32", "ask": "float32", "vol": "int32"},
        chunksize=CHUNK_SIZE,
    )

    for chunk_idx, chunk in enumerate(reader):
        total_rows += len(chunk)
        if chunk_idx % 5 == 0:
            print(f"  [집계 중] {total_rows:,}행 처리 완료", flush=True)

        for n_ticks in TICK_SIZES:
            lo = leftovers[n_ticks]
            if lo:
                data = pd.concat([pd.concat(lo, ignore_index=True), chunk], ignore_index=True)
            else:
                data = chunk.reset_index(drop=True)

            n_complete = len(data) // n_ticks
            if n_complete == 0:
                leftovers[n_ticks] = [data]
                continue

            cut = n_complete * n_ticks
            proc = data.iloc[:cut]
            leftovers[n_ticks] = [data.iloc[cut:]] if cut < len(data) else []

            bar_ids = np.arange(len(proc)) // n_ticks
            agg = (
                proc.assign(bar_id=bar_ids)
                    .groupby("bar_id", sort=False)
                    .agg(
                        ts   =("ts",   "last"),
                        open =("last", "first"),
                        high =("last", "max"),
                        low  =("last", "min"),
                        close=("last", "last"),
                        vol  =("vol",  "sum"),
                    )
            )
            bars_list[n_ticks].append(agg)

    print(f"  [집계 완료] 총 {total_rows:,}행")

    output_paths = {}
    for n_ticks in TICK_SIZES:
        print(f"  [{n_ticks}T] parquet 저장 중...", flush=True)
        all_bars = pd.concat(bars_list[n_ticks], ignore_index=True)

        # 타임스탬프 파싱 & ET -> UTC 변환
        dt_ser = _parse_timestamp(all_bars["ts"])
        dt_ser = dt_ser.dt.tz_localize(
            "America/New_York", ambiguous="infer", nonexistent="shift_forward"
        )
        dt_ser = dt_ser.dt.tz_convert("UTC")
        dt_idx = pd.DatetimeIndex(dt_ser)

        result = pd.DataFrame(
            {
                "Open":     all_bars["open"].values.astype("float64"),
                "High":     all_bars["high"].values.astype("float64"),
                "Low":      all_bars["low"].values.astype("float64"),
                "Close":    all_bars["close"].values.astype("float64"),
                "Volume":   all_bars["vol"].values.astype("int64"),
                "RawMid26": float("nan"),
                "RawMid52": float("nan"),
            },
            index=dt_idx,
        )
        result.index.name = "Time"

        # 중복 인덱스 제거 (DST 등)
        dup = result.index.duplicated().sum()
        if dup:
            print(f"    중복 타임스탬프 {dup}건 제거")
            result = result[~result.index.duplicated(keep="first")]

        out_path = output_dir / f"MNQ_tick_{n_ticks}T.parquet"
        result.to_parquet(out_path)
        print(f"    -> {len(result):,}봉 저장: {out_path}")
        output_paths[n_ticks] = str(out_path)

    return output_paths


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "data/raw/MNQ_tick_0401_0430.csv"
    print(f"[tick_aggregator] 입력: {csv}")
    paths = build_all_tick_bars(csv)
    print("\n[완료] 생성된 파일:")
    for n, p in paths.items():
        print(f"  {n}T -> {p}")
