# 30 Possible Viva Questions

1. **Why is this dataset original?** It was extracted from official Colombo weekly reports and standardized by the project pipeline.
2. **Why is it Colombo-specific?** The source reports are identified as main markets in Colombo District.
3. **Which primary source was used?** Department of Census and Statistics Sri Lanka retail-price reports.
4. **Did you use a prepared Kaggle dataset?** No.
5. **Did you generate synthetic observations?** No.
6. **How many reports were downloaded?** 237 PDF reports from 2022–2026.
7. **How many processed observations exist?** 4,933.
8. **How many ML observations exist?** 4,492.
9. **How are missing values handled?** Missing values are not treated as zero or fabricated; uncertain rows are flagged.
10. **How are genuine price spikes handled?** They are retained for inspection.
11. **What is the prediction target?** Next actual weekly average retail price for the same product and district.
12. **How does target alignment prevent leakage?** It uses shifts within each product series and excludes gaps longer than 14 days.
13. **What is the naive baseline?** It predicts the next price as the current observed price.
14. **Why use chronological splitting?** Random shuffling could place future observations in training.
15. **What were the split percentages?** 70% training, 15% validation and 15% test.
16. **What is MAE?** Average absolute difference between actual and predicted prices.
17. **What is RMSE?** Square root of average squared prediction error; it penalizes large errors.
18. **What is R²?** The proportion of target variance explained by the model.
19. **What is WAPE?** Absolute error divided by total absolute actual prices.
20. **What is MAPE?** Mean percentage error for observations with nonzero actual values.
21. **Why did you include CatBoost?** It is an advanced ensemble model designed for efficient non-linear learning.
22. **Why did you include LightGBM?** It is a fast gradient-boosted tree method for large tabular datasets.
23. **What is Extra Trees?** An ensemble of randomized decision trees that averages predictions.
24. **Which model was saved?** Extra Trees, because it was the lowest-MAE fitted advanced model on the test set.
25. **Did Extra Trees beat persistence?** No. Persistence had lower test MAE.
26. **What were the Extra Trees test metrics?** MAE 39.65 LKR, RMSE 86.51 LKR and R² 0.891.
27. **What does feature importance mean?** It shows how much features contribute to the model's splits, not causation.
28. **How were lags calculated?** By prior observations in each product/district series.
29. **How is the application deployed?** Locally with `streamlit run app.py`; public deployment is optional.
30. **What are the main limitations?** Colombo-only coverage, source gaps, no external supply data and sensitivity to sudden market shocks.
