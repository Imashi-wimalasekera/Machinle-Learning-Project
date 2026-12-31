# Sri Lanka Food Price Alert
Predicts whether a food price in a Sri Lankan market will rise more than 5% next month.

**Dataset link:** ADD YOUR LINK

## Run
    pip install -r requirements.txt
    python prepare.py
    python train.py
    streamlit run app.py

## Data card
- Source: World Food Programme, "Sri Lanka - Food Prices" on HDX, which draws on HARTI,
  the Department of Census and Statistics and others
  (https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka)
- Licence: Creative Commons Attribution for Intergovernmental Organisations (credit WFP)
- Records and date range: ADD THE NUMBERS printed by prepare.py
- Columns: date, market, item, price (LKR), lag1 and lag3 (price 1 and 3 months before),
  avg6 (6-month average), next (following month's price)
- Limitations: gaps in months, not every item in every market, may be out of date,
  cannot foresee policy changes or disasters
