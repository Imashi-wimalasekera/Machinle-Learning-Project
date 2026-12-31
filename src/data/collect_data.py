import hashlib
import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup


SOURCE_URL = (
    "https://www.statistics.gov.lk/InflationAndPrices/"
    "StaticalInformation/RetailPrices"
)
RESOURCE_ROOT = (
    "https://www.statistics.gov.lk/Resource/en/"
    "InflationAndPrices/retail/"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MANIFEST_PATH = METADATA_DIR / "source_manifest.csv"


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def report_date_from_filename(filename: str):
    match = re.search(r"(\d{4})-(\d{2})-W(\d)\.pdf$", filename)
    if not match:
        return None
    year, month, week = map(int, match.groups())
    import calendar
    from datetime import date

    first = date(year, month, 1)
    start = first + pd.Timedelta(days=(week - 1) * 7)
    return start.strftime("%Y-%m-%d")


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(start_year: int = 2022, end_year: int = 2026, limit: int = 0) -> pd.DataFrame:
    setup_logging()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    response = requests.get(SOURCE_URL, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    records = []
    seen = set()

    for link in soup.find_all("a", href=True):
        href = link["href"].strip()
        filename_match = re.search(r"(DCSB-WRP-\d{4}-\d{2}-W\d)(?:\.pdf)?", href)
        if not filename_match:
            continue
        filename = filename_match.group(1) + ".pdf"
        year_match = re.search(r"(\d{4})-", filename)
        if not year_match:
            continue
        year = int(year_match.group(1))
        if not (start_year <= year <= end_year) or filename in seen:
            continue
        seen.add(filename)
        source_url = urljoin(RESOURCE_ROOT, filename)
        destination = RAW_DIR / filename
        status = "existing"

        if not destination.exists():
            for attempt in range(3):
                try:
                    download = requests.get(source_url, timeout=60)
                    download.raise_for_status()
                    if download.content[:4] != b"%PDF":
                        raise ValueError("Downloaded content is not a PDF")
                    destination.write_bytes(download.content)
                    status = "downloaded"
                    logging.info("Downloaded %s", filename)
                    break
                except Exception as exc:
                    status = f"failed: {exc}"
                    logging.warning("Attempt %s failed for %s: %s", attempt + 1, filename, exc)
                    time.sleep(2 * (attempt + 1))
        else:
            logging.info("Using existing file %s", filename)

        records.append(
            {
                "report_date": report_date_from_filename(filename),
                "source_url": source_url,
                "source_organization": "Department of Census and Statistics, Sri Lanka",
                "filename": filename,
                "downloaded_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "download_status": status,
                "file_checksum": checksum(destination) if destination.exists() else "",
            }
        )
        if limit and len(records) >= limit:
            break
        time.sleep(0.25)

    manifest = pd.DataFrame(records).sort_values("report_date")
    manifest.to_csv(MANIFEST_PATH, index=False)
    logging.info("Saved %s report records to %s", len(manifest), MANIFEST_PATH)
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    collect(args.start_year, args.end_year, args.limit)
