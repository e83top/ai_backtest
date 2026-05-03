# MNQ 알고리즘 트레이딩 전략 최적화 프로젝트
## AI 에이전트 운영 지침서 v2.0

---

## 📌 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 종목 | MNQ (마이크로 나스닥 선물) |
| 틱 가치 | $0.50 / tick |
| 분석 엔진 | VectorBT (Python) |
| 데이터 소스 | NinjaTrader 8 (NT8) |
| 세션 분리 | 런던장 03:00~09:30 ET / 뉴욕장 09:30~16:00 ET |

---

## 🚫 컨텍스트 오염 방지 (절대 읽기 금지)

```
venv/              # 가상환경
.git/              # git 내부
__pycache__/       # 바이트코드 캐시
build/             # PyInstaller 중간 산출물
dist/              # 빌드 결과물
*.spec             # PyInstaller 자동 생성
*.log              # 런타임 로그
*.csv / *.parquet  # 1MB 초과 원시 데이터
node_modules/      # JS 종속성
```

---

## 📁 프로젝트 구조

```
project_root/
│
├── data/
│   ├── raw/           # NT8 추출 원시 데이터 (.parquet / .csv)
│   └── processed/     # 전처리 완료 데이터
│
├── engine/
│   ├── data_loader.py     # Phase 1: 데이터 로더
│   ├── indicators.py      # Phase 2: 지표 계산
│   ├── strategy.py        # Phase 2: 전략 로직
│   └── optimizer.py       # Phase 3: AI 최적화
│
├── reports/               # Layer 4: 운영 마스터 리포트 출력
│
├── .env                   # 민감 설정 (git 제외)
├── config.json            # 최적화 파라미터 설정
├── requirements.txt
└── claude.md              # ← 이 파일
```

---

## 🗄️ Phase 1: 데이터 추출 규격 (NT8 → Python Bridge)

### 필수 추출 필드

| 분류 | 컬럼명 | 타입 | 비고 |
|------|--------|------|------|
| 기본 시계열 | `Time(ET)` | datetime | ET 기준, 1분봉 |
| | `Open` | float64 | |
| | `High` | float64 | |
| | `Low` | float64 | |
| | `Close` | float64 | |
| | `Volume` | int64 | |
| 지표 (검증용) | `EMA8` | float64 | NT8 계산값과 교차검증 |
| | `EMA200` | float64 | |
| | `ATR14` | float64 | 14기간 ATR |
| | `ADX14` | float64 | 14기간 ADX |
| 기준선 | `RawMid26` | float64 | 스무딩 전 원시값 (평형 감지용) |
| | `RawMid52` | float64 | 스무딩 전 원시값 (평형 감지용) |

### 출력 포맷

```python
# 기본: Parquet (연산 속도 및 용량 효율 우선)
# 대안: CSV (범용성, 디버깅용)
PRIMARY_FORMAT = "parquet"
FALLBACK_FORMAT = "csv"
```

---

## ⚙️ Phase 2: 전략 로직 명세

### 전술 분류

| 전술 | 조건 | 적용 세션 |
|------|------|-----------|
| 돌파 (Breakout) | EMA8 > EMA200 + 기준선 상향 돌파 | 런던장 우선 |
| 풀백 (Pullback) | 추세 방향 되돌림 후 재진입 | 뉴욕장 우선 |

### 청산 모드

| 모드 | 설명 | 권장 조건 |
|------|------|-----------|
| 일괄 익절 | TP 도달 시 전량 청산 | 강추세 단방향 |
| 반익절 + 트레일링 | 40틱 시 50% 청산 → 나머지 트레일링 | MNQ 기본 권장 |

### 불타기 (Pyramiding) 로직

```
[1차 진입] → 수익 >= PyramidTrigger(틱)
      ↓
[2차 진입 실행]
      ↓
[전체 SL → BE(본절) 강제 이동]  ← 수익 포지션 손실 전환 방지
```

---

## 🔬 Phase 3: AI 최적화 파라미터

### 최적화 변수 목록

| 변수명 | 범위 | 단위 | 설명 |
|--------|------|------|------|
| `AtrAdxRatio` | 0.1 ~ 1.0 | 0.05 | ADX/ATR 변동성 필터 배수 |
| `StrategyBias` | 0.0 ~ 1.0 | 0.1 | 돌파(0) ↔ 풀백(1) 비중 |
| `PyramidTrigger` | 10 ~ 60 | 5틱 | 불타기 진입 트리거 (틱) |

### ADX/ATR 변동성 필터

```python
# 매매 금지 조건
if (ATR14 * AtrAdxRatio) > ADX14:
    signal = "NO_TRADE"  # 과변동 장세 진입 차단

# 해석 예시 (AtrAdxRatio=0.5 최적 시)
# → "ATR이 ADX의 2배를 초과하는 장세는 휩소 위험 → 진입 금지"
```

### 최적화 목적 함수

```python
# 우선순위: 샤프 비율 > 최대 낙폭(MDD) 제한 > 총 수익
OBJECTIVE = "maximize(SharpeRatio)"
CONSTRAINT_MDD = 0.15       # MDD 15% 초과 시 파라미터 기각
CONSTRAINT_WIN_RATE = 0.45  # 승률 45% 미만 시 기각
```

---

## 📊 Layer 4: 운영 마스터 리포트 출력 항목

```
1. 최적 전술 조합
   예) 런던장: 돌파 위주 (Bias=0.2)
       뉴욕장: 풀백/불타기 위주 (Bias=0.7)

2. 청산 모드 추천
   예) MNQ → 40틱 반익절 + 트레일링이 
       80틱 일괄 익절 대비 수익금 약 20% 우위

3. 변동성 경계령
   예) AtrAdxRatio >= 0.6 → 진입 금지 권장

4. 최악 시나리오 (Monte Carlo, N=10,000)
   - 10연패 시 예상 최대 자산 감소폭 (MDD)
   - 파산 확률 (자산 -50% 초과 확률)
   - 95% 신뢰구간 수익 범위
```

---

## 🔐 보안 및 환경 변수

```bash
# .env (git 제외 필수)
DATA_PATH=./data/raw
REPORT_OUTPUT=./reports
SESSION_LONDON_START=03:00
SESSION_LONDON_END=09:30
SESSION_NY_START=09:30
SESSION_NY_END=16:00
TICK_VALUE=0.50
```

```json
// config.json (민감정보 없는 파라미터만)
{
  "optimization": {
    "AtrAdxRatio": { "min": 0.1, "max": 1.0, "step": 0.05 },
    "StrategyBias": { "min": 0.0, "max": 1.0, "step": 0.1 },
    "PyramidTrigger": { "min": 10, "max": 60, "step": 5 }
  },
  "constraints": {
    "max_mdd": 0.15,
    "min_win_rate": 0.45
  },
  "instrument": {
    "symbol": "MNQ",
    "tick_value": 0.50
  }
}
```

---

## 🏗️ 코딩 착수 체크리스트 (Phase 1 → 4 순서)

- [ ] **Phase 1** | `data_loader.py` — NT8 Parquet/CSV 로더, 세션 분리, 필드 검증
- [ ] **Phase 2** | `indicators.py` — EMA8/200, ATR14, ADX14, RawMid 재계산 및 NT8 교차검증
- [ ] **Phase 2** | `strategy.py` — 돌파/풀백 신호 생성, 불타기 BE 이동 로직
- [ ] **Phase 3** | `optimizer.py` — VectorBT 그리드 서치, AtrAdxRatio/Bias/PyramidTrigger 탐색
- [ ] **Phase 4** | 리포트 생성 — 최적 파라미터 조합, Monte Carlo 시뮬레이션 출력

#모든 코딩 및 주석 또는 각종 사용법,테스트 md등을 작성할때 오직 텍스트만으로 작성하고 이모티콘은 사용하지 않는다.
---

## 💬 협업 프로토콜

| 규칙 | 내용 |
|------|------|
| 설계 우선 | 비trivial 변경 → 로직 설계 제안 → 승인 후 코딩 |
| 즉시 처리 가능 | 단순 버그, 오탈자 수정 |
| 완료 보고 | 3줄 이내 (수정 내용 / 영향 범위 / 후속 권장) |
| 불확실 시 | 추측 금지 → "확인 불가"로 명시 |

---

*Last updated: Phase 3-2 설계 확정 | 다음 단계: Phase 1 코딩 착수 승인 대기*
