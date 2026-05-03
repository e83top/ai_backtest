"""
MNQ 백테스팅 에이전트 — 전역 설정 및 파라미터 공간
"""
from pathlib import Path

# ─── 경로 ───────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ─── MNQ 고정 상수 ───────────────────────────────────────
MNQ_TICK_SIZE   = 0.25   # 1틱 = 0.25 포인트
MNQ_TICK_VALUE  = 0.50   # 1틱 = $0.50
MNQ_POINT_VALUE = 2.00   # 1포인트 = $2.00

# ─── 세션 시간 (UTC 기준, DST 자동 처리됨) ─────────────────
SESSION_LONDON_START = "07:00"   # 런던장 시작 (ET 03:00, EDT=UTC-4)
SESSION_LONDON_END   = "13:30"   # 런던장 종료 (ET 09:30)
SESSION_NY_START     = "13:30"   # 뉴욕장 시작 (ET 09:30)
SESSION_NY_END       = "15:30"   # 뉴욕장 종료 (ET 11:30)
SESSION_NY_OPEN_END  = "14:00"   # S4 오픈 30분 종료 (ET 10:00)

# ─── 타임프레임 ───────────────────────────────────────────
PRIMARY_TF  = "1min"    # 진입 시그널 판단용
CONTEXT_TF  = "15min"   # 상위 프레임 방향 확인용

# ─── NT8 데이터 컬럼 규격 ────────────────────────────────
NT8_COLUMNS = ["Time", "Open", "High", "Low", "Close", "Volume", "RawMid26", "RawMid52"]
NT8_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # NT8 기본 내보내기 포맷

# ─── 지표 파라미터 (Python 재계산) ──────────────────────────
EMA_FAST_PERIOD  = 8
EMA_SLOW_PERIOD  = 200
ATR_PERIOD       = 14
ADX_PERIOD       = 14

# ─── Optuna 최적화 파라미터 탐색 공간 (Phase 3 v3.2 확정) ───
PARAM_SPACE = {
    # 전술 비중: 0=풀백 위주, 1=돌파 위주
    "strategy_bias":     ("float",       0.0,  1.0,  {"step": 0.1}),
    # 불타기 설정
    "enable_pyramiding": ("categorical", [True, False]),
    "pyramid_trigger":   ("int",         20,   50),
    # 리스크 관리
    "stop_ticks":        ("int",         50,   150),
    "exit_mode":         ("categorical", ["Ticks", "RR", "ScaleOut", "Trailing"]),
    # 변동성 필터 — ATR * ratio > ADX 이면 매매 금지
    "adx_threshold":     ("int",         18,   28),
    "atr_adx_ratio":     ("float",       0.1,  1.0,  {"step": 0.05}),
}

# ─── 백테스트 기본 설정 ───────────────────────────────────
INITIAL_CAPITAL    = 10_000.0   # 초기 자본 ($)
COMMISSION_PER_LOT = 0.62       # 계약당 수수료 (NinjaTrader 기준, $)
N_TRIALS           = 500        # Optuna 기본 Trial 수
N_MONTE_CARLO      = 1_000      # Monte Carlo 시뮬레이션 횟수
BANKRUPTCY_THRESHOLD = 0.05     # 파산 확률 5% 초과 시 전략 기각

# ─── Walk-Forward 분할 비율 ──────────────────────────────
WF_TRAIN_RATIO    = 0.60
WF_VALIDATE_RATIO = 0.20
WF_TEST_RATIO     = 0.20

# ─── 일일 최대 손실 제한 (틱 기준) ──────────────────────────
DAILY_STOP_TICKS = 200   # 하루 200틱($100) 손실 시 매매 종료

# ─── ExitMode별 설정 ─────────────────────────────────────
EXIT_TICKS_DEFAULT     = 100    # Ticks 모드 기본 익절 틱수
EXIT_RR_RATIO          = 2.0    # RR 모드 손익비
EXIT_SCALEOUT_FIRST    = 40     # ScaleOut 1차 익절 틱수 (50% 청산)
EXIT_TRAILING_ACTIVATE = 40     # Trailing 활성화 틱수
EXIT_TRAILING_DISTANCE = 20     # Trailing 거리 (틱)
