"""Rebuild the daily totals from D. Chen's UCI Online Retail dataset (CC BY 4.0)."""
import csv
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
START = date(2010, 12, 1)
END = date(2011, 12, 9)  # Exclusive: the final day of the extract is incomplete.


def aggregate(rows):
    totals = defaultdict(Decimal)
    for invoice, _, _, quantity, timestamp, price, *_ in rows:
        if str(invoice).upper().startswith("C") or quantity <= 0 or price <= 0:
            continue
        totals[timestamp.date()] += quantity * Decimal(str(price))
    for i in range((END - START).days):
        day = START + timedelta(days=i)
        yield day, totals[day].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    from openpyxl import load_workbook

    path = Path("data/online-retail.zip")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=120) as response:
            path.write_bytes(response.read())
    with ZipFile(path) as archive:
        book = load_workbook(BytesIO(archive.read("Online Retail.xlsx")), read_only=True)
    sheet = book.active
    rows = list(aggregate(sheet.iter_rows(min_row=2, values_only=True)))
    book.close()
    with Path(__file__).with_name("retail.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["date", "sales"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
