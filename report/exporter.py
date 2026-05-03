"""
Google Sheets 자동 기록 모듈
"""
import os
import json
from datetime import datetime
from typing import Optional

import gspread
from google.oauth2.service_account import Credentials
from dotenv import load_dotenv

load_dotenv()

SCOPES = [
    "https://spreadsheets.google.com/feeds",
    "https://www.googleapis.com/auth/drive",
]


def _get_client() -> gspread.Client:
    """서비스 계정 인증 후 gspread 클라이언트 반환."""
    cred_path    = os.getenv("GOOGLE_CREDENTIALS_PATH", "config/credentials.json")
    creds        = Credentials.from_service_account_file(cred_path, scopes=SCOPES)
    return gspread.authorize(creds)


def _get_or_create_sheet(
    client: gspread.Client,
    spreadsheet_id: str,
    sheet_name: str,
) -> gspread.Worksheet:
    """시트가 없으면 새로 생성하여 반환."""
    spreadsheet = client.open_by_key(spreadsheet_id)
    try:
        return spreadsheet.worksheet(sheet_name)
    except gspread.WorksheetNotFound:
        return spreadsheet.add_worksheet(title=sheet_name, rows=1000, cols=30)


def export_results(
    metrics: dict,
    best_params: dict,
    validation: dict,
    session_metrics: dict,
    sheet_name: str = "BacktestResults",
) -> bool:
    """
    최적화 + 검증 결과를 Google Sheets에 한 행으로 기록.
    실패해도 메인 프로세스를 중단하지 않음 (False 반환).
    """
    spreadsheet_id = os.getenv("SPREADSHEET_ID", "")
    if not spreadsheet_id:
        print("[exporter] SPREADSHEET_ID 미설정 — 내보내기 건너뜀")
        return False

    try:
        client = _get_client()
        sheet  = _get_or_create_sheet(client, spreadsheet_id, sheet_name)

        # 헤더가 없으면 첫 행에 삽입
        if sheet.row_count == 0 or sheet.cell(1, 1).value is None:
            _write_header(sheet)

        row = _build_row(metrics, best_params, validation, session_metrics)
        sheet.append_row(row, value_input_option="USER_ENTERED")
        print(f"[exporter] Google Sheets 기록 완료: {sheet_name}")
        return True

    except Exception as e:
        print(f"[exporter] ⚠️ 내보내기 실패: {e}")
        return False


def _write_header(sheet: gspread.Worksheet) -> None:
    headers = [
        "실행일시", "Sharpe", "MDD(%)", "Recovery", "총수익(%)",
        "승률(%)", "거래수", "PF",
        "런던_승률", "뉴욕_승률",
        "MC_파산확률(%)", "WF_최종",
        "strategy_bias", "enable_pyramiding", "pyramid_trigger",
        "stop_ticks", "exit_mode", "adx_threshold", "atr_adx_ratio",
        "최종판정",
    ]
    sheet.insert_row(headers, index=1)


def _build_row(
    metrics: dict,
    best_params: dict,
    validation: dict,
    session_metrics: dict,
) -> list:
    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mc    = validation.get("monte_carlo", {})
    wf    = validation.get("walk_forward", {})
    test  = wf.get("test", {})

    return [
        now,
        round(metrics.get("sharpe", 0), 3),
        round(metrics.get("mdd", 0) * 100, 2),
        round(metrics.get("recovery_factor", 0), 3),
        round(metrics.get("total_return_pct", 0), 2),
        round(metrics.get("win_rate_pct", 0), 1),
        metrics.get("total_trades", 0),
        round(metrics.get("profit_factor", 0), 2),
        round(session_metrics.get("london", {}).get("win_rate_pct", 0), 1),
        round(session_metrics.get("ny", {}).get("win_rate_pct", 0), 1),
        round(mc.get("bankruptcy_prob", 1) * 100, 1),
        round(test.get("sharpe", 0), 3),
        best_params.get("strategy_bias"),
        best_params.get("enable_pyramiding"),
        best_params.get("pyramid_trigger"),
        best_params.get("stop_ticks"),
        best_params.get("exit_mode"),
        best_params.get("adx_threshold"),
        best_params.get("atr_adx_ratio"),
        validation.get("final_verdict", "N/A"),
    ]
