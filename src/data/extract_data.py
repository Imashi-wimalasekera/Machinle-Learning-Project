import re
from pathlib import Path

import pandas as pd
import pdfplumber


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "extracted_food_prices.csv"
QUALITY_PATH = PROJECT_ROOT / "data" / "metadata" / "extraction_quality_report.md"

PRODUCT_ALIASES = {
    "Ash Plantain": "Ash Plantain",
    "Ash Pumpkin": "Ash Pumpkin",
    "Bandakka": "Bandakka",
    "Brinjal": "Brinjal",
    "Bitter Guard": "Bitter Gourd",
    "Cucumber": "Cucumber",
    "Red Pumpkin": "Red Pumpkin",
    "Snake Gourd": "Snake Gourd",
    "Green Chillies": "Green Chilli",
    "Capsicum": "Capsicum",
    "Leeks": "Leeks",
    "Coconut": "Coconut",
    "Potatoes": "Potato",
    "Beans": "Beans",
    "BeetRoot": "Beetroot",
    "Cabbagge": "Cabbage",
    "Cabbage": "Cabbage",
    "Carrot": "Carrot",
    "Drumstick": "Drumstick",
    "Raddish": "Radish",
    "Radish": "Radish",
    "Tomatoe": "Tomato",
    "Tomato": "Tomato",
    "Red Onion": "Red Onion",
    "Big Onion": "Big Onion",
    "Rice": "Rice",
    "Dhal": "Dhal",
}

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def parse_report_date(text: str, filename: str):
    match = re.search(
        r"(1st|2nd|3rd|4th|5th)\s+Week\s+of\s+([A-Za-z]+)\s+(\d{4})",
        text,
        flags=re.I,
    )
    if not match:
        file_match = re.search(r"(\d{4})-(\d{2})-W(\d)", filename)
        if not file_match:
            return None
        year, month, week = map(int, file_match.groups())
    else:
        week_words, month_name, year = match.groups()
        week = {"1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}[week_words.lower()]
        month = MONTHS.get(month_name.title())
        year = int(year)
    if not month:
        return None
    from datetime import date
    day = 1 + (week - 1) * 7
    return date(year, month, min(day, 28))


def extract_row(line: str, alias: str, canonical: str, observation_date, filename: str, page_number: int, source_url: str):
    unit_match = re.search(
        r"\b(1\s*(?:kg\.?|g\.?|ml|pkt)|100\s+(?:leaves|nuts)|\d+\s*g\.?|bunch|each)\b",
        line,
        flags=re.I,
    )
    unit = unit_match.group(1).strip() if unit_match else "Unknown"
    before_percent = line.split("%", 1)[0]
    decimals = re.findall(r"(?<![\w])[-+]?\d+\.\d+", before_percent)
    if len(decimals) < 3:
        return None
    try:
        minimum = maximum = None
        tail_decimals = re.findall(r"(?<![\w])[-+]?\d+\.\d+", line.rsplit("%", 1)[-1])
        if len(tail_decimals) >= 2:
            minimum, maximum = float(tail_decimals[0]), float(tail_decimals[-1])
        return {
            "observation_date": observation_date.isoformat(),
            "week_start_date": observation_date.isoformat(),
            "week_end_date": (observation_date + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
            "year": observation_date.year,
            "month": observation_date.month,
            "week_number": ((observation_date.day - 1) // 7) + 1,
            "product_name": canonical,
            "product_category": "Vegetable" if canonical in {
                "Ash Plantain", "Ash Pumpkin", "Bandakka", "Brinjal", "Bitter Gourd",
                "Cucumber", "Red Pumpkin", "Snake Gourd", "Green Chilli", "Capsicum",
                "Leeks", "Beetroot", "Cabbage", "Carrot", "Drumstick", "Radish",
                "Tomato", "Red Onion", "Big Onion", "Beans", "Potato"
            } else "Staple",
            "district": "Colombo",
            "market_name": "Main Markets in Colombo District",
            "measurement_unit": unit,
            "average_retail_price_lkr": float(decimals[2]),
            "minimum_price_lkr": minimum,
            "maximum_price_lkr": maximum,
            "source_url": source_url,
            "source_filename": filename,
            "source_page_number": page_number,
        }
    except (TypeError, ValueError, IndexError):
        return None


def extract_pdf(pdf_path: Path) -> tuple[list[dict], list[str]]:
    records = []
    uncertain = []
    with pdfplumber.open(pdf_path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        observation_date = parse_report_date(text, pdf_path.name)
        if observation_date is None:
            uncertain.append(f"{pdf_path.name}: report date could not be parsed")
            return records, uncertain
        source_url = (
            "https://www.statistics.gov.lk/Resource/en/"
            f"InflationAndPrices/retail/{pdf_path.name}"
        )
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            for line in page_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                for alias, canonical in PRODUCT_ALIASES.items():
                    if re.match(rf"^{re.escape(alias)}(?:\b|\s)", line, flags=re.I):
                        row = extract_row(
                            line, alias, canonical, observation_date,
                            pdf_path.name, page_number, source_url
                        )
                        if row:
                            records.append(row)
                        else:
                            uncertain.append(f"{pdf_path.name} page {page_number}: {line}")
                        break
    return records, uncertain


def extract_all() -> pd.DataFrame:
    INTERIM_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_records = []
    uncertain = []
    files = sorted(RAW_DIR.glob("DCSB-WRP-*.pdf"))

    for pdf_path in files:
        try:
            records, failures = extract_pdf(pdf_path)
            all_records.extend(records)
            uncertain.extend(failures)
        except Exception as exc:
            uncertain.append(f"{pdf_path.name}: extraction error: {exc}")

    frame = pd.DataFrame(all_records)
    if not frame.empty:
        frame = frame.drop_duplicates(
            subset=["observation_date", "product_name", "district", "measurement_unit"]
        )
        frame = frame.sort_values(["observation_date", "product_name"])
    frame.to_csv(INTERIM_PATH, index=False)

    lines = [
        "# Extraction Quality Report",
        "",
        f"- Source PDFs inspected: {len(files)}",
        f"- Extracted observations: {len(frame)}",
        f"- Unique products: {frame['product_name'].nunique() if not frame.empty else 0}",
        f"- Failed or uncertain lines: {len(uncertain)}",
        "",
        "## Manual inspection items",
        "",
    ]
    lines.extend([f"- {item}" for item in uncertain[:500]])
    QUALITY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Extracted {len(frame)} observations to {INTERIM_PATH}")
    return frame


if __name__ == "__main__":
    extract_all()
