"""
백테스트 엔진 v2 — 전략 v2 (TrendMACD / CloudBB / Reversal) 연동
signal_final (+1/-1/+2/-2) 기반, 전략별 개별 손절/익절 설정 지원
"""
import numpy as np
import pandas as pd

from config.settings import (
    INITIAL_CAPITAL, COMMISSION_PER_LOT,
    MNQ_TICK_SIZE, MNQ_POINT_VALUE,
    DAILY_STOP_TICKS,
)
from strategy.mnq_strategy_v2 import StrategyConfig, StrategyMode, ExitConfig


def run_backtest(df: pd.DataFrame, cfg: StrategyConfig) -> dict:
    """
    df:  calculate_indicators() + generate_signals() 완료 데이터프레임
         필수 컬럼: close, high, low, signal_final
         ALL 모드: signal_A, signal_B, signal_C 도 필요
    cfg: StrategyConfig (mode + 전략별 ExitConfig)
    반환 키: sharpe, total_return, mdd, recovery_factor,
             win_rate, total_trades, equity_curve, trades
    """
    equity_arr, trades_list = _simulate(df, cfg)

    trades_df = pd.DataFrame(trades_list, columns=[
        "EntryIdx", "ExitIdx", "Side", "EntryPrice",
        "ExitPrice", "PnL", "EntryTime", "ExitTime",
    ])
    equity_s = pd.Series(equity_arr, index=df.index)
    return _build_result(equity_s, trades_df)


def _ecfg_to_pts(ecfg: ExitConfig) -> dict:
    """ExitConfig(틱 단위) → 포인트 단위 딕셔너리."""
    t = MNQ_TICK_SIZE
    return {
        "mode":            ecfg.exit_mode,
        "stop_pts":        ecfg.stop_ticks              * t,
        "tp_pts":          ecfg.target_ticks             * t,
        "trail_dist":      ecfg.trailing_ticks           * t,
        "activate_pts":    ecfg.trailing_activate_ticks  * t,
        "pyr_enabled":     ecfg.pyramid_enabled,
        "pyr_trigger":     ecfg.pyramid_trigger_ticks    * t,
        "base_contracts":  ecfg.base_contracts,
    }


def _pick_exit(i: int, sig_a, sig_b, cfg: StrategyConfig) -> dict:
    """진입 봉 i에서 발동한 전략 판별 → 해당 ExitConfig(포인트 단위) 반환."""
    if cfg.mode == StrategyMode.TREND_MACD:
        return _ecfg_to_pts(cfg.trend_macd)
    elif cfg.mode == StrategyMode.CLOUD_BB:
        return _ecfg_to_pts(cfg.cloud_bb)
    elif cfg.mode == StrategyMode.REVERSAL:
        return _ecfg_to_pts(cfg.reversal)
    else:  # ALL — 개별 시그널로 판별
        if sig_a[i] != 0:
            return _ecfg_to_pts(cfg.trend_macd)
        elif sig_b[i] != 0:
            return _ecfg_to_pts(cfg.cloud_bb)
        else:
            return _ecfg_to_pts(cfg.reversal)


def _simulate(df: pd.DataFrame, cfg: StrategyConfig) -> tuple[np.ndarray, list]:
    """
    메인 시뮬레이션 루프.
    signal_final: +1=LONG진입 / -1=SHORT진입 / +2/-2=청산 후 반전 / 0=없음
    포지션 진입 시 해당 전략의 ExitConfig를 확정, 청산까지 유지.
    """
    close = df["close"].values
    lo    = df["low"].values
    hi    = df["high"].values
    sig   = df["signal_final"].values
    sig_a = df["signal_A"].values if "signal_A" in df.columns else np.zeros(len(close))
    sig_b = df["signal_B"].values if "signal_B" in df.columns else np.zeros(len(close))
    n     = len(close)

    daily_stop = DAILY_STOP_TICKS * MNQ_TICK_SIZE
    capital    = INITIAL_CAPITAL
    equity     = np.full(n, capital, dtype=float)
    trades: list = []

    position    = 0       # +1 LONG / -1 SHORT / 0 없음
    entry_price = 0.0
    entry_idx   = 0
    add_count   = 0       # 불타기 횟수
    be_price    = None    # BE 이동 후 실효 손절가
    scale_half  = False   # ScaleOut 1차 청산 완료 여부
    trail_peak  = 0.0     # Trailing 기준가
    daily_pnl   = 0.0
    last_date   = None
    e: dict     = {}      # 현재 포지션의 exit 파라미터 (진입 시 확정)

    for i in range(n):
        price    = close[i]
        bar_date = df.index[i].date() if hasattr(df.index[i], "date") else None

        if bar_date != last_date:
            daily_pnl = 0.0
            last_date = bar_date

        equity[i] = capital

        # ── 일일 손실 한도 초과 → 강제 청산 후 당일 매매 중단 ──
        bc = e.get("base_contracts", 1)   # 현재 포지션의 기본 계약 수

        if daily_pnl <= -daily_stop:
            if position != 0:
                profit = _calc_profit(position, entry_price, price, add_count, bc)
                capital += profit
                daily_pnl += profit
                trades.append(_make_trade(entry_idx, i, position,
                                          entry_price, price, profit, df.index))
                position = 0
            continue

        new_sig = int(sig[i])

        # ── 포지션 없음 → 신규 진입 ────────────────────────────
        if position == 0:
            if new_sig in (1, -1):
                e = _pick_exit(i, sig_a, sig_b, cfg)
                position, entry_price, entry_idx = new_sig, price, i
                add_count, be_price, scale_half, trail_peak = 0, None, False, price
            continue

        # ── 포지션 보유 + 반대 신호 → 청산 후 즉시 반전 진입 ──
        if new_sig != 0 and new_sig != position:
            profit = _calc_profit(position, entry_price, price, add_count, bc)
            capital += profit
            daily_pnl += profit
            trades.append(_make_trade(entry_idx, i, position,
                                      entry_price, price, profit, df.index))
            e = _pick_exit(i, sig_a, sig_b, cfg)
            position, entry_price, entry_idx = new_sig, price, i
            add_count, be_price, scale_half, trail_peak = 0, None, False, price
            continue

        # ── 포지션 보유 → SL / TP / 불타기 판정 ──────────────
        pnl_pts  = (price - entry_price) * position
        eff_stop = be_price if be_price is not None else (
            entry_price - e["stop_pts"] * position
        )

        # SL 판정 (봉 내 저/고가 포함)
        sl_hit = (position == 1  and lo[i] <= eff_stop) or \
                 (position == -1 and hi[i] >= eff_stop)
        if sl_hit:
            profit = _calc_profit(position, entry_price, eff_stop, add_count, bc)
            capital += profit
            daily_pnl += profit
            trades.append(_make_trade(entry_idx, i, position,
                                      entry_price, eff_stop, profit, df.index))
            position = 0
            continue

        # TP 판정 (모드별)
        tp_hit = False
        mode   = e["mode"]

        if mode in ("Ticks", "RR"):
            tp_hit = pnl_pts >= e["tp_pts"]

        elif mode == "ScaleOut":
            if not scale_half and pnl_pts >= e["tp_pts"]:
                half_profit = _calc_profit(position, entry_price, price, 0, bc) * 0.5
                capital    += half_profit
                daily_pnl  += half_profit
                scale_half  = True
                be_price    = entry_price
            if scale_half:
                if position == 1:
                    trail_peak = max(trail_peak, price)
                    tp_hit = price <= trail_peak - e["trail_dist"]
                else:
                    trail_peak = min(trail_peak, price)
                    tp_hit = price >= trail_peak + e["trail_dist"]

        elif mode == "Trailing":
            if pnl_pts >= e["activate_pts"]:
                if position == 1:
                    trail_peak = max(trail_peak, price)
                    tp_hit = price <= trail_peak - e["trail_dist"]
                else:
                    trail_peak = min(trail_peak, price)
                    tp_hit = price >= trail_peak + e["trail_dist"]

        if tp_hit:
            profit = _calc_profit(position, entry_price, price, add_count, bc)
            capital += profit
            daily_pnl += profit
            trades.append(_make_trade(entry_idx, i, position,
                                      entry_price, price, profit, df.index))
            position = 0
            continue

        # 불타기 (1회)
        if e["pyr_enabled"] and add_count == 0 and pnl_pts >= e["pyr_trigger"]:
            add_count += 1
            be_price   = entry_price

    return equity, trades


def _calc_profit(position: int, entry: float, exit_p: float,
                 add_count: int, base_contracts: int = 1) -> float:
    """달러 손익 계산 (계약 수 = base_contracts + add_count, 수수료 포함)."""
    contracts  = base_contracts + add_count
    raw_pnl    = (exit_p - entry) * position * MNQ_POINT_VALUE * contracts
    commission = COMMISSION_PER_LOT * contracts
    return raw_pnl - commission


def _make_trade(entry_idx, exit_idx, side, entry_price,
                exit_price, pnl, index) -> tuple:
    entry_time = index[entry_idx] if entry_idx < len(index) else None
    exit_time  = index[exit_idx]  if exit_idx  < len(index) else None
    return (entry_idx, exit_idx, side, entry_price, exit_price, pnl,
            entry_time, exit_time)


def _build_result(equity: pd.Series, trades_df: pd.DataFrame) -> dict:
    """성과 지표 딕셔너리 조립."""
    n_trades     = len(trades_df)
    total_ret    = (equity.iloc[-1] - INITIAL_CAPITAL) / INITIAL_CAPITAL
    roll_max     = equity.cummax()
    drawdown     = (equity - roll_max) / (roll_max.replace(0, np.nan) + 1e-9)
    mdd          = float(abs(drawdown.min())) if len(drawdown) > 0 else 0.0
    returns      = equity.pct_change().dropna()
    std_r        = returns.std() + 1e-9
    sharpe       = float((returns.mean() / std_r) * np.sqrt(252 * 390))
    recovery     = (total_ret * INITIAL_CAPITAL) / (mdd * INITIAL_CAPITAL + 1e-9)

    if n_trades > 0:
        win_rate     = float((trades_df["PnL"] > 0).mean())
        gross_profit = float(trades_df.loc[trades_df["PnL"] > 0, "PnL"].sum())
        gross_loss   = float(abs(trades_df.loc[trades_df["PnL"] < 0, "PnL"].sum()))
    else:
        win_rate = gross_profit = gross_loss = 0.0

    return {
        "sharpe":          sharpe,
        "total_return":    float(total_ret),
        "mdd":             mdd,
        "recovery_factor": float(recovery),
        "win_rate":        win_rate,
        "total_trades":    n_trades,
        "gross_profit":    gross_profit,
        "gross_loss":      gross_loss,
        "equity_curve":    equity,
        "trades":          trades_df,
    }
