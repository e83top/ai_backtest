"""
MNQ 고도화 전략 엔진 v3 — S/R Rebound 메인 전략
개선 로드맵 기반 재설계:
  1. S/R Rebound 메인 전략 (터치 범위 ±8틱, Hammer 확인)
  2. ScaleOut 청산 (1차 50틱 익절 → 트레일링 20틱)
  3. EMA8 동봉 반등 진입 (다음봉 돌파 제거)
  4. 멀티타임프레임 컨텍스트 (15분봉 추세 확인)
  5. 쿨다운 5봉 (연속 손절 방지)
"""
import numpy as np
import pandas as pd

MNQ_TICK_SIZE   = 0.25
MNQ_POINT_VALUE = 2.00
COMMISSION      = 0.62


# ─── 지표 계산 ────────────────────────────────────────────
def ema(s, p):
    return s.ewm(span=p, adjust=False).mean()

def calc_atr(df, p=14):
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"]  - df["Close"].shift(1)).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(span=p, adjust=False).mean()

def calc_adx(df, p=14):
    up, down = df["High"].diff(), -df["Low"].diff()
    pdm = up.where((up > down) & (up > 0), 0.0)
    ndm = down.where((down > up) & (down > 0), 0.0)
    atr_ = calc_atr(df, p)
    pdi  = 100 * pdm.ewm(span=p, adjust=False).mean() / (atr_ + 1e-9)
    ndi  = 100 * ndm.ewm(span=p, adjust=False).mean() / (atr_ + 1e-9)
    dx   = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-9)
    return dx.ewm(span=p, adjust=False).mean()

def add_indicators(df: pd.DataFrame, mid_fast=26, mid_slow=52) -> pd.DataFrame:
    df = df.copy()
    df["EMA8"]    = ema(df["Close"], 8)
    df["EMA200"]  = ema(df["Close"], 200)
    df["ATR14"]   = calc_atr(df, 14)
    df["ADX14"]   = calc_adx(df, 14)
    df["MidFast"] = (df["High"].rolling(mid_fast).max() + df["Low"].rolling(mid_fast).min()) / 2
    df["MidSlow"] = (df["High"].rolling(mid_slow).max() + df["Low"].rolling(mid_slow).min()) / 2
    df["MidLine"] = (df["MidFast"] + df["MidSlow"]) / 2
    df.dropna(inplace=True)
    return df

def add_context_trend(df_1m: pd.DataFrame) -> pd.DataFrame:
    """15분봉 EMA8/200 기반 추세 컨텍스트를 1분봉에 매핑"""
    df_15 = df_1m[["Open","High","Low","Close","Volume"]].resample("15min").agg(
        {"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}
    ).dropna()
    df_15["CTX_EMA8"]  = ema(df_15["Close"], 8)
    df_15["CTX_EMA200"]= ema(df_15["Close"], 200)
    df_15["CTX_UP"]    = (df_15["CTX_EMA8"] > df_15["CTX_EMA200"]).astype(int)
    df_15["CTX_DOWN"]  = (df_15["CTX_EMA8"] < df_15["CTX_EMA200"]).astype(int)
    # 1분봉으로 forward-fill
    ctx = df_15[["CTX_UP","CTX_DOWN"]].reindex(df_1m.index, method="ffill")
    df_out = df_1m.copy()
    df_out["CTX_UP"]   = ctx["CTX_UP"].fillna(0)
    df_out["CTX_DOWN"] = ctx["CTX_DOWN"].fillna(0)
    return df_out


# ─── 세션 필터 ────────────────────────────────────────────
def session_mask(idx, london=True, ny=True):
    total = idx.hour * 60 + idx.minute
    mask  = pd.Series(False, index=idx)
    if london: mask |= pd.Series((total >= 180) & (total < 570), index=idx)
    if ny:     mask |= pd.Series((total >= 570) & (total < 960), index=idx)
    return mask.values


# ─── 전략 1: S/R Rebound (메인, 개선) ─────────────────────
def signals_sr_rebound_v2(
    df: pd.DataFrame,
    touch_ticks: int = 8,
    adx_thr: float = 20.0,
    use_context: bool = True,
) -> tuple:
    """
    MidLine 지지/저항 반등 전략 v2 (터치 범위 ±8틱으로 확대)

    진입 조건:
      L (매수): 가격이 MidLine에서 ±touch_ticks 내 접근
                → 하향 거부 (아래꼬리 Hammer: 하단꼬리 ≥ 봉 크기의 100%)
                → 해당 봉 종가가 MidLine 위
                → 확정: 신호봉 고가 돌파 시 진입
                → 컨텍스트: 15분봉 상승 추세
      S (매도): 반대 조건
    """
    tick_gap = touch_ticks * MNQ_TICK_SIZE

    # 봉 구성
    body    = (df["Close"] - df["Open"]).abs()
    lower_w = df[["Open","Close"]].min(axis=1) - df["Low"]
    upper_w = df["High"] - df[["Open","Close"]].max(axis=1)

    # MidLine 근접
    near_mid_l = (df["Low"]  - df["MidLine"]).abs() <= tick_gap
    near_mid_s = (df["High"] - df["MidLine"]).abs() <= tick_gap

    # Hammer / Shooting Star (꼬리 ≥ 몸통 크기)
    hammer_bull  = (lower_w >= body.clip(lower=0.25)) & (df["Close"] >= df["Open"])
    hammer_bear  = (upper_w >= body.clip(lower=0.25)) & (df["Close"] <= df["Open"])

    # Rejection: MidLine 하향 돌파 시도 → 실패 (종가가 MidLine 위)
    reject_l = near_mid_l & hammer_bull & (df["Close"] > df["MidLine"])
    reject_s = near_mid_s & hammer_bear & (df["Close"] < df["MidLine"])

    # 추세 컨텍스트
    if use_context and "CTX_UP" in df.columns:
        ctx_l = df["CTX_UP"]  == 1
        ctx_s = df["CTX_DOWN"]== 1
    else:
        ctx_l = df["EMA8"] > df["EMA200"]
        ctx_s = df["EMA8"] < df["EMA200"]

    # 확정: 다음 봉이 신호봉 고가/저가 돌파
    conf_l = reject_l.shift(1).fillna(False).infer_objects() & (df["Close"] > df["High"].shift(1)) & ctx_l
    conf_s = reject_s.shift(1).fillna(False).infer_objects() & (df["Close"] < df["Low"].shift(1))  & ctx_s

    # ADX 필터
    adx_ok = df["ADX14"] >= adx_thr

    return (conf_l & adx_ok).values, (conf_s & adx_ok).values


# ─── 전략 2: EMA8 Pullback v2 (동봉 반등, 다음봉 확인 제거) ──
def signals_pullback_v2(
    df: pd.DataFrame,
    adx_thr: float = 25.0,
    atr_ratio: float = 0.35,
    use_context: bool = True,
) -> tuple:
    """
    EMA8 풀백 재진입 v2 — 동봉 반등 확인 (다음봉 돌파 제거)

    진입 조건:
      L: EMA8 > EMA200, Low가 EMA8 터치 또는 하회, 동봉 Close > EMA8
         (전봉 확정 제거 → 신속 진입, 거래 수 2배 기대)
    """
    vol_ok = (df["ATR14"] * atr_ratio <= df["ADX14"]) & (df["ADX14"] >= adx_thr)

    if use_context and "CTX_UP" in df.columns:
        trend_up   = df["CTX_UP"]   == 1
        trend_down = df["CTX_DOWN"] == 1
    else:
        trend_up   = df["EMA8"] > df["EMA200"]
        trend_down = df["EMA8"] < df["EMA200"]

    # 동봉 반등 (다음봉 확인 없음)
    pb_l = trend_up   & (df["Low"]  <= df["EMA8"]) & (df["Close"] > df["EMA8"])
    pb_s = trend_down & (df["High"] >= df["EMA8"]) & (df["Close"] < df["EMA8"])

    # EMA200 거리 필터 (EMA200 근처 혼잡 구간 제거)
    ema200_dist_ok = (df["Close"] - df["EMA200"]).abs() >= df["ATR14"] * 0.5

    return (pb_l & vol_ok & ema200_dist_ok).values, (pb_s & vol_ok & ema200_dist_ok).values


# ─── 전략 3: Breakout v2 (MidLine 돌파 + 컨텍스트) ──────────
def signals_breakout_v2(
    df: pd.DataFrame,
    adx_thr: float = 25.0,
    atr_ratio: float = 0.35,
    use_context: bool = True,
) -> tuple:
    vol_ok = (df["ATR14"] * atr_ratio <= df["ADX14"]) & (df["ADX14"] >= adx_thr)

    if use_context and "CTX_UP" in df.columns:
        trend_up   = df["CTX_UP"]   == 1
        trend_down = df["CTX_DOWN"] == 1
    else:
        trend_up   = df["EMA8"] > df["EMA200"]
        trend_down = df["EMA8"] < df["EMA200"]

    l = trend_up   & (df["Close"] > df["MidLine"]) & (df["Close"].shift(1) <= df["MidLine"].shift(1)) & vol_ok
    s = trend_down & (df["Close"] < df["MidLine"]) & (df["Close"].shift(1) >= df["MidLine"].shift(1)) & vol_ok
    return l.values, s.values


# ─── 혼합 신호 (S/R Rebound 50% + Pullback 30% + Breakout 20%) ──
def signals_combined(df: pd.DataFrame, cfg: dict) -> tuple:
    l_sr, s_sr = signals_sr_rebound_v2(df, touch_ticks=cfg.get("touch_ticks",8),
                                         adx_thr=cfg.get("adx_thr",20), use_context=cfg.get("use_ctx",True))
    l_pb, s_pb = signals_pullback_v2(df,  adx_thr=cfg.get("adx_thr",25),   use_context=cfg.get("use_ctx",True))
    l_bo, s_bo = signals_breakout_v2(df,  adx_thr=cfg.get("adx_thr",25),   use_context=cfg.get("use_ctx",True))
    l = l_sr | l_pb | l_bo
    s = s_sr | s_pb | s_bo
    return l, s


# ─── 백테스트 루프 ────────────────────────────────────────
def run_backtest(
    df: pd.DataFrame,
    l_entry: np.ndarray,
    s_entry: np.ndarray,
    stop_ticks:      int   = 30,
    exit_mode:       str   = "ScaleOut",
    tp_ticks:        int   = 80,
    rr_ratio:        float = 2.5,
    scaleout_ticks:  int   = 50,
    trail_dist:      int   = 20,
    trail_activate:  int   = 50,
    enable_pyramid:  bool  = False,
    pyramid_trigger: int   = 30,
    cooldown_bars:   int   = 5,
    initial_capital: float = 10_000.0,
) -> tuple:
    close = df["Close"].values
    lo    = df["Low"].values
    hi    = df["High"].values
    n     = len(close)

    stop_pts = stop_ticks    * MNQ_TICK_SIZE
    tp_pts   = tp_ticks      * MNQ_TICK_SIZE
    rr_tp    = stop_pts      * rr_ratio
    sc_pts   = scaleout_ticks * MNQ_TICK_SIZE
    t_act    = trail_activate * MNQ_TICK_SIZE
    t_dist   = trail_dist    * MNQ_TICK_SIZE
    pyr_trig = pyramid_trigger * MNQ_TICK_SIZE

    capital  = initial_capital
    equity   = np.full(n, capital, dtype=float)
    trades   = []
    pos=0; ep=0.0; ei=0; ac=0
    be=None; sh=False; tp_=None; cd=0

    for i in range(n):
        p  = close[i]
        equity[i] = capital
        if cd > 0: cd -= 1

        if pos == 0:
            if cd == 0 and l_entry[i]:
                pos,ep,ei,ac,be,sh,tp_ = 1,p,i,0,None,False,p
            elif cd == 0 and s_entry[i]:
                pos,ep,ei,ac,be,sh,tp_ = -1,p,i,0,None,False,p
            continue

        pnl_pts = (p - ep) * pos
        eff_sl  = be if be is not None else ep - stop_pts * pos

        # SL
        sl_hit = (pos==1 and lo[i]<=eff_sl) or (pos==-1 and hi[i]>=eff_sl)
        if sl_hit:
            xp = eff_sl; ct = 1+ac
            pnl = (xp-ep)*pos*MNQ_POINT_VALUE*ct - COMMISSION*ct
            capital += pnl
            trades.append({"EntryTime":df.index[ei],"ExitTime":df.index[i],
                "Side":pos,"EntryPrice":ep,"ExitPrice":xp,
                "PnL":pnl,"Contracts":ct,"ExitReason":"SL"})
            pos=0; cd=cooldown_bars; continue

        # TP
        tp_hit = False
        if exit_mode=="Ticks":
            tp_hit = pnl_pts >= tp_pts
        elif exit_mode=="RR":
            tp_hit = pnl_pts >= rr_tp
        elif exit_mode=="ScaleOut":
            if not sh and pnl_pts >= sc_pts:
                half = (p-ep)*pos*MNQ_POINT_VALUE*0.5 - COMMISSION
                capital += half; sh=True; be=ep
            if sh:
                tp_ = max(tp_,p) if pos==1 else min(tp_,p)
                tp_hit = (pos==1 and p<=tp_-t_dist) or (pos==-1 and p>=tp_+t_dist)
        elif exit_mode=="Trailing":
            if pnl_pts >= t_act:
                tp_ = max(tp_,p) if pos==1 else min(tp_,p)
                tp_hit = (pos==1 and p<=tp_-t_dist) or (pos==-1 and p>=tp_+t_dist)

        if tp_hit:
            ct = 1+ac
            pnl = (p-ep)*pos*MNQ_POINT_VALUE*ct - COMMISSION*ct
            capital += pnl
            trades.append({"EntryTime":df.index[ei],"ExitTime":df.index[i],
                "Side":pos,"EntryPrice":ep,"ExitPrice":p,
                "PnL":pnl,"Contracts":ct,"ExitReason":"TP"})
            pos=0; continue

        # 불타기
        if enable_pyramid and ac==0 and pnl_pts>=pyr_trig:
            ac+=1; be=ep

    if pos!=0:
        ct=1+ac
        pnl=(close[-1]-ep)*pos*MNQ_POINT_VALUE*ct-COMMISSION*ct
        capital+=pnl
        trades.append({"EntryTime":df.index[ei],"ExitTime":df.index[-1],
            "Side":pos,"EntryPrice":ep,"ExitPrice":close[-1],
            "PnL":pnl,"Contracts":ct,"ExitReason":"EOD"})

    eq_s  = pd.Series(equity, index=df.index)
    tdf   = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["EntryTime","ExitTime","Side","EntryPrice","ExitPrice","PnL","Contracts","ExitReason"])
    return eq_s, tdf


# ─── 성과 지표 ────────────────────────────────────────────
def calc_metrics(equity: pd.Series, tdf: pd.DataFrame, ic=10_000.0) -> dict:
    cap  = float(equity.iloc[-1])
    net  = cap - ic
    ret  = net / ic * 100
    roll = equity.cummax()
    mdd  = float(abs(((equity-roll)/(roll+1e-9)).min())) * 100
    rets = equity.pct_change().dropna()
    sharpe = float((rets.mean()/(rets.std()+1e-9))*np.sqrt(252*390))
    nt   = len(tdf)

    if nt > 0:
        pnl  = tdf["PnL"]
        wr   = float((pnl>0).mean())*100
        gp   = float(pnl[pnl>0].sum())
        gl   = float(abs(pnl[pnl<0].sum()))
        pf   = gp/(gl+1e-9)
        exp  = float(pnl.mean())
        aw   = float(pnl[pnl>0].mean()) if (pnl>0).any() else 0.0
        al   = float(pnl[pnl<0].mean()) if (pnl<0).any() else 0.0
        sl_n = int((tdf["ExitReason"]=="SL").sum())
        tp_n = int((tdf["ExitReason"]=="TP").sum())
        tdf2 = tdf.copy(); tdf2["Date"]=tdf2["EntryTime"].dt.date
        daily= tdf2.groupby("Date")["PnL"].agg(["sum","count"])
        adt  = float(daily["count"].mean())
        adp  = float(daily["sum"].mean())
        best = float(daily["sum"].max())
        wrst = float(daily["sum"].min())
        wd   = int((daily["sum"]>0).sum())
        td   = int(len(daily))
    else:
        wr=gp=gl=pf=exp=aw=al=adt=adp=best=wrst=0.0
        sl_n=tp_n=wd=td=nt=0

    return dict(
        final_equity=round(cap,2), net_pnl=round(net,2),
        total_return_pct=round(ret,2), sharpe=round(sharpe,3),
        mdd_pct=round(mdd,2), profit_factor=round(pf,2),
        win_rate_pct=round(wr,1), total_trades=nt,
        sl_exits=sl_n, tp_exits=tp_n,
        gross_profit=round(gp,2), gross_loss=round(gl,2),
        avg_win=round(aw,2), avg_loss=round(al,2),
        expectancy=round(exp,2), avg_daily_trades=round(adt,1),
        avg_daily_pnl=round(adp,2), best_day=round(best,2),
        worst_day=round(wrst,2), winning_days=wd, total_days=td,
    )
