# Sri Lanka Weekly Food Retail Price Dataset

## Dataset title
Sri Lanka Weekly Food Retail Price Dataset – Colombo Main Markets

## Description
This custom dataset contains real, weekly average retail food prices extracted from official reports published by Sri Lanka's Department of Census and Statistics.

## Motivation
The dataset supports analysis and short-term retail food price forecasting for selected vegetables and other foods sold in main markets in Colombo District.

## Original source
Department of Census and Statistics, Sri Lanka: https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices

## Collection period
January 2022 to December 2026, subject to availability and consistency of official reports.

## Methodology
The collection script discovers report links on the official source page, downloads PDF reports, creates SHA-256 checksums, and maintains `data/metadata/source_manifest.csv`. PDF text is parsed for the selected product lines, reporting date, unit, average price and range. Duplicate observations are removed and reporting dates are normalized.

## Actual records
- Source PDFs inspected: 237
- Interim extracted observations: 4,941
- Final processed observations: 4,933
- ML-ready observations: 4,492
- Products: 20

## Geographic coverage
Colombo District, specifically main markets named by the source reports. It is not a national dataset.

## Columns
See `data/metadata/data_dictionary.csv` for each column, type, description and derivation.

## Missing data
Missing or unavailable prices were not fabricated. Some reports contain `n.a.` values or use layouts that require manual verification. Uncertain extraction lines are documented in `data/metadata/extraction_quality_report.md`.

## Known limitations
- Coverage is limited to Colombo District.
- Reporting frequency is approximately weekly, but missing weeks may exist.
- Product varieties and units can change.
- The data represents retail prices, not wholesale prices.
- Genuine price spikes were retained rather than silently removed.
- The source redistribution terms and licensing should be confirmed before external publication.

## Appropriate use
Academic EDA, short-term model benchmarking, model explainability demonstrations and local dashboard applications.

## Inappropriate use
National-level policy claims, merchant price guarantees, or treatment of predictions as causal estimates.

## Licensing and attribution
Use only in accordance with the Department of Census and Statistics terms. Attribution: Department of Census and Statistics, Sri Lanka.

## Citation
Department of Census and Statistics, Sri Lanka, “Open Market Weekly Average Retail Prices,” 2022–2026.

## Version
Version 1.0, 31 December 2026.
