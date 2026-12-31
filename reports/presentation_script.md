# Three-Minute Presentation Script

## Slide 1 – Project title and problem
"My project is LankaPrice AI, a system for predicting next-week food retail prices in Sri Lanka. I address retail-price uncertainty using authentic Colombo District reports."

## Slide 2 – Data
"The primary source is the Department of Census and Statistics weekly retail-price publications. I downloaded 237 reports from 2022 to 2026 and obtained 4,933 processed observations. The source is Colombo District only."

## Slide 3 – Data and methodology
"I extracted, standardized and validated the observations without creating missing values. I engineered lags, rolling averages and calendar features. The target is the actual following observation, and chronological train-validation-test splits prevent future data leakage."

## Slide 4 – Results
"I compared persistence, linear, tree and gradient-boosting models. Persistence achieved the lowest test MAE, 35.78 LKR. Extra Trees was the best fitted advanced model at 39.65 LKR MAE. Therefore, I did not claim that the advanced model defeated the baseline."

## Slide 5 – Application
"The Streamlit application provides an overview, prediction page, historical charts, model metrics and dataset explorer. It loads the trained artifact and warns when the latest source observation is outdated."

## Slide 6 – Conclusion
"The project delivered a real custom dataset and working local application. Limitations are Colombo-only coverage and missing external supply or weather variables. Future work would expand geography and add validated external features."
