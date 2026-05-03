// ============================================================
//  IchiStaircaseStrategy.cs  v1.0
//  NinjaTrader 8 전략 파일
//
//  종목    : MNQ (마이크로 나스닥 선물)
//  틱 크기 : 0.25 포인트
//  틱 가치 : $0.50
//  1포인트 : $2.00
//
//  전략 개요 (strategy/전략.md 기반):
//    Ichi-Staircase Volatility Channel + 커스텀 MACD + EMA8 크로스 진입
//
//  진입 프로세스 (2단계 순차 조건):
//    Step 1: MACD선이 Signal선 크로스 + MACD선이 0선 위(롱)/아래(숏) 위치
//    Step 2: EMA8이 Basis(Ichi-Staircase 중심선)를 상향(롱)/하향(숏) 돌파
//    옵션  : UseTrendFilter=true 시 Price > EMA200(롱) / Price < EMA200(숏) 추가
//
//  청산:
//    ScaleOut: TargetTicks 도달 시 1계약 청산, 나머지 TrailingStopTicks 트레일링
//    불타기  : 수익 >= PyramidTriggerTicks -> 1계약 추가, 전체 SL -> BE(본절)
//
//  파라미터:
//    Length            : Staircase 기준 기간 (기본 20)
//    BandMultiplier    : 밴드 폭 승수 (기본 0.7)
//    StopTicks         : 손절 틱 수 (기본 80)
//    TargetTicks       : 익절 틱 수 (기본 240, RR 3.0)
//    TrailingStopTicks : 트레일링 거리 틱 (기본 60)
//    PyramidEnabled    : 불타기 ON/OFF
//    PyramidTriggerTicks : 불타기 트리거 틱 (기본 30)
//    UseTrendFilter    : EMA200 추세 필터 ON/OFF (기본 false)
//    SessionStart/End  : 세션 시간 (ET 기준 HH:MM)
//
//  변경 이력:
//    v1.0  2026-05-03  최초 작성
//    v1.1  2026-05-03  중심선(Basis) 모드 옵션 추가
//                       - Ichi: (최고가+최저가)/2 (기존)
//                       - SMA:  SMA(Close, Length)
//
//  배포 경로: Documents\NinjaTrader 8\bin\Custom\Strategies\
// ============================================================

#region Using declarations
using System;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Strategies;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.Data;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    // 중심선(Basis) 계산 방식
    public enum BasisMode
    {
        Ichi = 0,   // (최고가 + 최저가) / 2  — 일목균형표 기준선 방식
        SMA  = 1    // SMA(Close, Length)      — 단순이동평균 방식
    }

    public class IchiStaircaseStrategy : Strategy
    {
        #region Indicator Fields

        private EMA _ema8;
        private EMA _ema200;
        private MAX _hhMax;   // Highest High(Length)
        private MIN _llMin;   // Lowest Low(Length)
        private SMA _smaBasis; // SMA 모드용 중심선

        // MACD 구성: EMA5 - EMA10, Signal = SMA16
        // NT8 내장 MACD(fast, slow, signal) 사용
        // Value = MACD 라인, Avg = Signal 라인
        private MACD _macd;

        // 시각화용 Plot Series
        private Series<double> _basis;
        private Series<double> _upperBand;
        private Series<double> _lowerBand;

        #endregion

        #region State Variables

        // Step 1 충족 플래그
        private bool _macdLongReady  = false;  // MACD 롱 선행 조건 충족
        private bool _macdShortReady = false;  // MACD 숏 선행 조건 충족

        // 이전 봉 MACD/Signal 값 (크로스 감지용)
        private double _prevMacdLine   = 0.0;
        private double _prevSignalLine = 0.0;

        // 불타기 추적
        private bool   _pyramidFired = false;
        private double _entryPrice   = 0.0;

        // ScaleOut 1차 청산 완료 플래그
        private bool _scaleOutDone = false;

        #endregion

        #region Signal Name Constants

        private const string SIG_LONG_ENTRY    = "LongEntry";
        private const string SIG_SHORT_ENTRY   = "ShortEntry";
        private const string SIG_LONG_PYRAMID  = "LongPyramid";
        private const string SIG_SHORT_PYRAMID = "ShortPyramid";
        private const string SIG_LONG_SCALE    = "LongScaleOut";
        private const string SIG_SHORT_SCALE   = "ShortScaleOut";

        #endregion

        #region NinjaScript Parameters

        // ─── 채널 설정 ───────────────────────────────────────────────
        [NinjaScriptProperty]
        [Range(5, 100)]
        [Display(Name = "Length (기준 기간)", Description = "Ichi-Staircase HH/LL 및 SMA 계산 기간 (기본 20)", Order = 1, GroupName = "채널 설정")]
        public int Length { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "중심선(Basis) 방식",
                 Description = "Ichi: (최고가+최저가)/2  |  SMA: SMA(Close, Length)",
                 Order = 2, GroupName = "채널 설정")]
        public BasisMode SelectedBasisMode { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 3.0)]
        [Display(Name = "Band Multiplier", Description = "밴드 폭 승수 (기본 0.7)", Order = 3, GroupName = "채널 설정")]
        public double BandMultiplier { get; set; }

        // ─── MACD 설정 ───────────────────────────────────────────────
        [NinjaScriptProperty]
        [Range(2, 50)]
        [Display(Name = "MACD Fast Length", Description = "MACD 빠른 EMA 기간 (기본 5)", Order = 3, GroupName = "MACD 설정")]
        public int MacdFast { get; set; }

        [NinjaScriptProperty]
        [Range(2, 100)]
        [Display(Name = "MACD Slow Length", Description = "MACD 느린 EMA 기간 (기본 10)", Order = 4, GroupName = "MACD 설정")]
        public int MacdSlow { get; set; }

        [NinjaScriptProperty]
        [Range(2, 50)]
        [Display(Name = "MACD Signal Length", Description = "MACD Signal SMA 기간 (기본 16)", Order = 5, GroupName = "MACD 설정")]
        public int MacdSignal { get; set; }

        // ─── 추세 필터 ───────────────────────────────────────────────
        [NinjaScriptProperty]
        [Display(Name = "EMA200 추세 필터 사용", Description = "true: Price > EMA200(롱) / Price < EMA200(숏) 조건 추가", Order = 6, GroupName = "추세 필터")]
        public bool UseTrendFilter { get; set; }

        // ─── 세션 설정 (ET 기준) ─────────────────────────────────────
        [NinjaScriptProperty]
        [Display(Name = "세션 시작 (ET HH:MM)", Description = "매매 허용 시작 시간 (ET 기준, 예: 09:30)", Order = 7, GroupName = "세션 설정")]
        public string SessionStartET { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "세션 종료 (ET HH:MM)", Description = "매매 허용 종료 시간 (ET 기준, 예: 11:30)", Order = 8, GroupName = "세션 설정")]
        public string SessionEndET { get; set; }

        // ─── 리스크 설정 ─────────────────────────────────────────────
        [NinjaScriptProperty]
        [Range(10, 300)]
        [Display(Name = "손절 (틱)", Description = "손절 틱 수 (기본 80틱 = $40)", Order = 9, GroupName = "리스크 설정")]
        public int StopTicks { get; set; }

        [NinjaScriptProperty]
        [Range(10, 600)]
        [Display(Name = "익절 (틱)", Description = "ScaleOut 1차 청산 틱 수 (기본 240틱, RR 3.0)", Order = 10, GroupName = "리스크 설정")]
        public int TargetTicks { get; set; }

        [NinjaScriptProperty]
        [Range(5, 200)]
        [Display(Name = "트레일링 거리 (틱)", Description = "ScaleOut 2차 트레일링 거리 (기본 60틱)", Order = 11, GroupName = "리스크 설정")]
        public int TrailingStopTicks { get; set; }

        // ─── 불타기 설정 ─────────────────────────────────────────────
        [NinjaScriptProperty]
        [Display(Name = "불타기 사용", Description = "true: 수익 >= PyramidTriggerTicks 시 1계약 추가", Order = 12, GroupName = "불타기 설정")]
        public bool PyramidEnabled { get; set; }

        [NinjaScriptProperty]
        [Range(10, 200)]
        [Display(Name = "불타기 트리거 (틱)", Description = "불타기 진입 트리거 틱 수 (기본 30틱)", Order = 13, GroupName = "불타기 설정")]
        public int PyramidTriggerTicks { get; set; }

        #endregion

        #region OnStateChange

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Ichi-Staircase Volatility Strategy v1.0 — MACD 0선 + EMA8/Basis 크로스 진입";
                Name        = "IchiStaircaseStrategy";

                // 기본값 설정
                Length             = 20;
                SelectedBasisMode  = BasisMode.Ichi;
                BandMultiplier     = 0.7;
                MacdFast           = 5;
                MacdSlow           = 10;
                MacdSignal         = 16;
                UseTrendFilter     = false;
                SessionStartET     = "09:30";
                SessionEndET       = "11:30";
                StopTicks          = 80;
                TargetTicks        = 240;
                TrailingStopTicks  = 60;
                PyramidEnabled     = false;
                PyramidTriggerTicks = 30;

                // 엔진 설정
                Calculate          = Calculate.OnBarClose;
                EntriesPerDirection = 2;   // 기본 1 + 불타기 1
                EntryHandling      = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds    = 30;
            }
            else if (State == State.Configure)
            {
                // 시각화용 Plot 추가 (순서: Basis, Upper, Lower, EMA8, EMA200)
                AddPlot(new Stroke(Brushes.DodgerBlue, 2), PlotStyle.Line, "Basis");
                AddPlot(new Stroke(Brushes.Gray,       1), PlotStyle.Line, "UpperBand");
                AddPlot(new Stroke(Brushes.Gray,       1), PlotStyle.Line, "LowerBand");
                AddPlot(new Stroke(Brushes.Orange,     1), PlotStyle.Line, "EMA8");
                AddPlot(new Stroke(Brushes.White,      1), PlotStyle.Dot,  "EMA200");
            }
            else if (State == State.DataLoaded)
            {
                _ema8   = EMA(Close, 8);
                _ema200 = EMA(Close, 200);
                _hhMax  = MAX(High, Length);
                _llMin  = MIN(Low,  Length);

                // SMA 모드용 중심선 (Ichi 모드에서도 초기화 — 모드 전환 대비)
                _smaBasis = SMA(Close, Length);

                // NT8 내장 MACD: .Value[0] = MACD 라인, .Avg[0] = Signal 라인
                _macd = MACD(Close, MacdFast, MacdSlow, MacdSignal);

                // Series 초기화
                _basis     = new Series<double>(this, MaximumBarsLookBack.Infinite);
                _upperBand = new Series<double>(this, MaximumBarsLookBack.Infinite);
                _lowerBand = new Series<double>(this, MaximumBarsLookBack.Infinite);
            }
        }

        #endregion

        #region OnBarUpdate

        protected override void OnBarUpdate()
        {
            // EMA200 계산에 최소 200봉 필요
            if (CurrentBar < 200)
                return;

            // ─── 채널 계산 ──────────────────────────────────────────────
            double hh        = _hhMax[0];
            double ll        = _llMin[0];

            // 중심선(Basis) 방식 선택
            // Ichi 모드: (최고가 + 최저가) / 2  — 일목균형표 기준선 방식
            // SMA  모드: SMA(Close, Length)      — 단순이동평균 방식
            double basis     = SelectedBasisMode == BasisMode.SMA
                               ? _smaBasis[0]
                               : (hh + ll) / 2.0;

            // 밴드 폭은 모드에 무관하게 HH-LL 기반으로 변동성 반영
            double bandRange = (hh - ll) / 2.0;
            double upper     = basis + bandRange * BandMultiplier;
            double lower     = basis - bandRange * BandMultiplier;

            _basis[0]     = basis;
            _upperBand[0] = upper;
            _lowerBand[0] = lower;

            // Plot 값 갱신
            Values[0][0] = basis;
            Values[1][0] = upper;
            Values[2][0] = lower;
            Values[3][0] = _ema8[0];
            Values[4][0] = _ema200[0];

            // ─── 세션 필터 ──────────────────────────────────────────────
            if (!IsInSession())
            {
                // 세션 종료 시 플래그 초기화
                _macdLongReady  = false;
                _macdShortReady = false;
                _pyramidFired   = false;
                _scaleOutDone   = false;
                return;
            }

            // ─── MACD 값 추출 ────────────────────────────────────────────
            double macdLine   = _macd.Value[0];
            double signalLine = _macd.Avg[0];

            // ─── Step 1: MACD 선행 조건 — 상태 기억(State Tracking) ──────
            // 크로스는 이전봉 vs 현재봉 비교로 정확히 1회만 감지
            bool goldCross = _prevMacdLine <= _prevSignalLine && macdLine > signalLine;
            bool deadCross = _prevMacdLine >= _prevSignalLine && macdLine < signalLine;

            // 롱 준비: 골드크로스 발생 + MACD > 0 → 플래그 SET
            if (goldCross && macdLine > 0)
                _macdLongReady = true;

            // 숏 준비: 데드크로스 발생 + MACD < 0 → 플래그 SET
            if (deadCross && macdLine < 0)
                _macdShortReady = true;

            // 크로스 발생 후 MACD가 0선 반대편으로 넘어온 경우에도 준비 허용
            // (크로스는 0선 근처에서 발생하고 이후 봉에서 0선 돌파하는 경우)
            if (!_macdLongReady  && macdLine > signalLine && macdLine > 0)
                _macdLongReady  = true;
            if (!_macdShortReady && macdLine < signalLine && macdLine < 0)
                _macdShortReady = true;

            // 반대 방향 크로스 발생 시 준비 플래그 RESET (상태 초기화)
            if (deadCross) _macdLongReady  = false;
            if (goldCross) _macdShortReady = false;

            // 이전 봉 값 저장
            _prevMacdLine   = macdLine;
            _prevSignalLine = signalLine;

            // ─── EMA8 이전 봉 값 (크로스 감지용) ────────────────────────
            double ema8Cur  = _ema8[0];
            double ema8Prev = _ema8[1];
            double basisPrev = _basis[1];

            // EMA8 x Basis 크로스 감지
            bool ema8CrossUp   = ema8Prev <= basisPrev && ema8Cur > basis;  // 상향 돌파
            bool ema8CrossDown = ema8Prev >= basisPrev && ema8Cur < basis;  // 하향 돌파

            // ─── 포지션 없을 때: 신규 진입 로직 ─────────────────────────
            if (Position.MarketPosition == MarketPosition.Flat)
            {
                _scaleOutDone = false;
                _pyramidFired = false;

                // 롱 진입 조건
                if (_macdLongReady && ema8CrossUp)
                {
                    if (!UseTrendFilter || Close[0] > _ema200[0])
                    {
                        _entryPrice = Close[0];
                        EnterLong(2, SIG_LONG_ENTRY);  // ScaleOut용 2계약
                    }
                }
                // 숏 진입 조건
                else if (_macdShortReady && ema8CrossDown)
                {
                    if (!UseTrendFilter || Close[0] < _ema200[0])
                    {
                        _entryPrice = Close[0];
                        EnterShort(2, SIG_SHORT_ENTRY);  // ScaleOut용 2계약
                    }
                }
            }
            // ─── 롱 포지션 관리 ──────────────────────────────────────────
            else if (Position.MarketPosition == MarketPosition.Long)
            {
                double profitTicks = (Close[0] - Position.AveragePrice) / TickSize;

                // SL 고정 손절 (quantity=0: 전체 포지션, stopPrice=진입가 - SL거리)
                ExitLongStopMarket(0, true, 0, Position.AveragePrice - StopTicks * TickSize, "LongStop", SIG_LONG_ENTRY);

                // ScaleOut: TargetTicks 도달 시 1계약 1차 청산
                if (!_scaleOutDone && profitTicks >= TargetTicks)
                {
                    ExitLong(1, SIG_LONG_SCALE, SIG_LONG_ENTRY);
                    _scaleOutDone = true;
                }

                // ScaleOut 완료 후 나머지 1계약 트레일링 (quantity=0: 전체 잔여, stopPrice=현재가 - 트레일거리)
                if (_scaleOutDone)
                {
                    ExitLongStopMarket(0, true, 0,
                        Close[0] - TrailingStopTicks * TickSize, "LongTrail", SIG_LONG_ENTRY);
                }

                // 불타기: 수익 >= PyramidTriggerTicks 시 1계약 추가
                if (PyramidEnabled && !_pyramidFired && profitTicks >= PyramidTriggerTicks)
                {
                    EnterLong(1, SIG_LONG_PYRAMID);
                    // 전체 SL을 본절(BE)로 이동
                    ExitLongStopMarket(0, true, 0, _entryPrice, "LongBE", SIG_LONG_PYRAMID);
                    _pyramidFired = true;
                }
            }
            // ─── 숏 포지션 관리 ──────────────────────────────────────────
            else if (Position.MarketPosition == MarketPosition.Short)
            {
                double profitTicks = (Position.AveragePrice - Close[0]) / TickSize;

                // SL 고정 손절 (quantity=0: 전체 포지션, stopPrice=진입가 + SL거리)
                ExitShortStopMarket(0, true, 0, Position.AveragePrice + StopTicks * TickSize, "ShortStop", SIG_SHORT_ENTRY);

                // ScaleOut: TargetTicks 도달 시 1계약 1차 청산
                if (!_scaleOutDone && profitTicks >= TargetTicks)
                {
                    ExitShort(1, SIG_SHORT_SCALE, SIG_SHORT_ENTRY);
                    _scaleOutDone = true;
                }

                // ScaleOut 완료 후 나머지 1계약 트레일링 (quantity=0: 전체 잔여, stopPrice=현재가 + 트레일거리)
                if (_scaleOutDone)
                {
                    ExitShortStopMarket(0, true, 0,
                        Close[0] + TrailingStopTicks * TickSize, "ShortTrail", SIG_SHORT_ENTRY);
                }

                // 불타기: 수익 >= PyramidTriggerTicks 시 1계약 추가
                if (PyramidEnabled && !_pyramidFired && profitTicks >= PyramidTriggerTicks)
                {
                    EnterShort(1, SIG_SHORT_PYRAMID);
                    // 전체 SL을 본절(BE)로 이동
                    ExitShortStopMarket(0, true, 0, _entryPrice, "ShortBE", SIG_SHORT_PYRAMID);
                    _pyramidFired = true;
                }
            }
        }

        #endregion

        #region Helper Methods

        /// <summary>
        /// 세션 시간 필터 — ET(Eastern Time) 기준 HH:MM 비교
        /// NT8은 현지 시간이 ET로 설정된 경우 Time[0]이 ET 기준
        /// </summary>
        private bool IsInSession()
        {
            if (string.IsNullOrEmpty(SessionStartET) || string.IsNullOrEmpty(SessionEndET))
                return true;

            try
            {
                var parts = SessionStartET.Split(':');
                int startH = int.Parse(parts[0]);
                int startM = int.Parse(parts[1]);

                parts = SessionEndET.Split(':');
                int endH = int.Parse(parts[0]);
                int endM = int.Parse(parts[1]);

                int nowH = Time[0].Hour;
                int nowM = Time[0].Minute;

                int nowTotal   = nowH   * 60 + nowM;
                int startTotal = startH * 60 + startM;
                int endTotal   = endH   * 60 + endM;

                return nowTotal >= startTotal && nowTotal < endTotal;
            }
            catch
            {
                return true;
            }
        }

        #endregion
    }
}
