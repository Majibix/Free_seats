import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
from reportlab.lib import colors

HISTORY_FILE = Path("storage/history/history.json")
OUTPUT_FILE = Path("storage/reports/report.pdf")

def main():
    data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    if not data:
        print("История пустая")
        return

    # таблица
    headers = ["timestamp", "chairs_detected", "people_detected", "occupied_chairs", "free_chairs", "occupancy_percent"]
    table_data = [headers]

    for row in data:
        table_data.append([row.get(h, "") for h in headers])

    doc = SimpleDocTemplate(str(OUTPUT_FILE), pagesize=A4)
    table = Table(table_data)

    style = TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.gray),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('BACKGROUND',(0,1),(-1,-1),colors.beige)
    ])

    table.setStyle(style)
    doc.build([table])

    print(f"PDF отчет сохранен: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
