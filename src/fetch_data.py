"""Download the football-data.co.uk Premier League CSVs into data/raw/.

    python src/fetch_data.py

The 2026-27 file updates about twice a week, so a fresh download can include
matches played after the results in outputs/ were made (7 Dec 2026).
"""
from pathlib import Path
from urllib.request import Request, urlopen

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CODES = ["2223", "2324", "2425", "2526", "2627"]

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for c in CODES:
        url = f"https://www.football-data.co.uk/mmz4281/{c}/E0.csv"
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
            (RAW / f"E0_{c}.csv").write_bytes(r.read())
        print("saved", RAW / f"E0_{c}.csv")
