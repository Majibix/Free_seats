import json
import pandas as pd
from pathlib import Path

HISTORY_FILE = Path("storage/history/history.json")
OUTPUT_FILE = Path("storage/reports/report.xlsx")

def main():
    data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    if not data:
        print("История пустая")
        return

    df = pd.DataFrame(data)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(OUTPUT_FILE, index=False)

    print(f"Excel отчет сохранен: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
