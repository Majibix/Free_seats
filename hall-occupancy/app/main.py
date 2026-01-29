from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from datetime import datetime
import shutil
import uuid
import json

import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

from cv.pipelines.chair_occupancy import run_chair_occupancy

app = FastAPI(title="Hall Occupancy AI")

# ===== Paths =====
UPLOAD_DIR = Path("storage/uploads")
OUTPUT_DIR = Path("storage/outputs")
HISTORY_FILE = Path("storage/history/history.json")
REPORTS_DIR = Path("storage/reports")
TEMPLATES_DIR = Path("app/templates")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

if not HISTORY_FILE.exists():
    HISTORY_FILE.write_text("[]", encoding="utf-8")

# ===== Static mounts for images =====
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


def _read_history():
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_history(history):
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = TEMPLATES_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Не найден app/templates/index.html")
    return html_path.read_text(encoding="utf-8")


@app.post("/api/process")
def process_image(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    safe_name = file.filename or "image.jpg"
    in_name = f"{file_id}_{safe_name}"
    out_name = f"{file_id}_result_{safe_name}"

    in_path = UPLOAD_DIR / in_name
    out_path = OUTPUT_DIR / out_name

    # Save input
    with in_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # ===== Run AI pipeline (с выдачей текста ошибки вместо "HTTP 500") =====
    try:
        stats = run_chair_occupancy(
            image_path=str(in_path),
            output_path=str(out_path),
            conf=0.15,
            ioa_for_occupied=0.12,
            use_bottom_center=True,
            chair_expand_scale=1.12
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {type(e).__name__}: {e}")

    record = {
        "id": file_id,
        "filename": safe_name,
        "input_path": str(in_path).replace("\\", "/"),
        "output_path": str(out_path).replace("\\", "/"),
        "chairs_detected": int(stats.get("chairs_detected", 0)),
        "people_detected": int(stats.get("people_detected", 0)),
        "occupied_chairs": int(stats.get("occupied_chairs", 0)),
        "free_chairs": int(stats.get("free_chairs", 0)),
        "occupancy_percent": float(stats.get("occupancy_percent", 0.0)),
        "inference_ms": float(stats.get("inference_ms", 0.0)),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    history = _read_history()
    history.append(record)
    _write_history(history)

    return {
        "status": "ok",
        "id": file_id,
        "chairs_detected": record["chairs_detected"],
        "people_detected": record["people_detected"],
        "occupied_chairs": record["occupied_chairs"],
        "free_chairs": record["free_chairs"],
        "occupancy_percent": record["occupancy_percent"],
        "inference_ms": record["inference_ms"],
        "input_image_url": f"/uploads/{in_name}",
        "output_image_url": f"/outputs/{out_name}",
    }


@app.get("/api/history")
def get_history():
    return _read_history()


@app.get("/api/report/excel")
def report_excel():
    history = _read_history()
    if not history:
        raise HTTPException(status_code=400, detail="История пустая — сначала обработай хотя бы одно изображение.")

    df = pd.DataFrame(history)

    cols = [
        "timestamp",
        "filename",
        "chairs_detected",
        "people_detected",
        "occupied_chairs",
        "free_chairs",
        "occupancy_percent",
        "inference_ms",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols]

    out_path = REPORTS_DIR / "hall_report.xlsx"
    df.to_excel(out_path, index=False)

    return FileResponse(
        path=str(out_path),
        filename="hall_report.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/report/pdf")
def report_pdf():
    history = _read_history()
    if not history:
        raise HTTPException(status_code=400, detail="История пустая — сначала обработай хотя бы одно изображение.")

    out_path = REPORTS_DIR / "hall_report.pdf"

    styles = getSampleStyleSheet()
    title = Paragraph("Отчёт: Анализ заполненности зала (по стульям)", styles["Title"])
    subtitle = Paragraph(f"Сформировано: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"])
    spacer = Spacer(1, 12)

    headers = [
        "timestamp",
        "chairs",
        "people",
        "occupied",
        "free",
        "occupancy(%)",
        "inference(ms)",
    ]

    table_data = [headers]
    for r in history:
        table_data.append([
            str(r.get("timestamp", "")),
            str(r.get("chairs_detected", "")),
            str(r.get("people_detected", "")),
            str(r.get("occupied_chairs", "")),
            str(r.get("free_chairs", "")),
            str(r.get("occupancy_percent", "")),
            str(r.get("inference_ms", "")),
        ])

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        rightMargin=18,
        leftMargin=18,
        topMargin=18,
        bottomMargin=18
    )

    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),

        ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
    ]))

    doc.build([title, spacer, subtitle, spacer, table])

    return FileResponse(
        path=str(out_path),
        filename="hall_report.pdf",
        media_type="application/pdf",
    )
