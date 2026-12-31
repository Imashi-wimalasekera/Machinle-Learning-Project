from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "sri_lanka_weekly_food_prices.csv"
ML_PATH = ROOT / "data" / "processed" / "food_price_ml_dataset.csv"
MODEL_PATH = ROOT / "models" / "lankaprice_model.joblib"
EVALUATION_PATH = ROOT / "reports" / "model_evaluation.csv"

st.set_page_config(
    page_title="LankaPrice AI",
    page_icon="🌾",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7faf5; }
    h1, h2, h3 { color: #174b35; }
    [data-testid="stMetric"] {
        background: white; border: 1px solid #dce8dc;
        border-radius: 12px; padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["observation_date"])
    ml = pd.read_csv(ML_PATH, parse_dates=["observation_date"]) if ML_PATH.exists() else pd.DataFrame()
    return df, ml


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def load_evaluation():
    return pd.read_csv(EVALUATION_PATH) if EVALUATION_PATH.exists() else pd.DataFrame()


df, ml = load_data()
artifact = load_model()
evaluation = load_evaluation()

st.title("🌾 LankaPrice AI")
st.caption("Sri Lankan Food Price Forecasting System")

page = st.sidebar.radio(
    "Navigate",
    ["Overview dashboard", "Price prediction", "Historical analysis",
     "Model performance", "Dataset explorer", "About"],
)

if page == "Overview dashboard":
    if df.empty:
        st.error("No processed dataset found. Run the data pipeline first.")
    else:
        latest = df["observation_date"].max()
        st.subheader("Project overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Food products", df["product_name"].nunique())
        c2.metric("Historical records", f"{len(df):,}")
        c3.metric("Latest reporting date", latest.strftime("%d %b %Y"))
        c4.metric("Geographic coverage", df["district"].nunique())

        st.markdown("### Recent price trends")
        products = sorted(df["product_name"].unique())
        selected = st.multiselect("Select products", products, default=products[:3])
        if selected:
            trend = df[df["product_name"].isin(selected)].copy()
            fig = px.line(
                trend, x="observation_date", y="average_retail_price_lkr",
                color="product_name", markers=False,
                labels={"observation_date": "Reporting date",
                        "average_retail_price_lkr": "Average retail price (LKR)",
                        "product_name": "Product"},
            )
            fig.update_layout(height=430)
            st.plotly_chart(fig, use_container_width=True)

        if not evaluation.empty:
            best = artifact["model_name"] if artifact else evaluation.iloc[0]["model"]
            row = evaluation[evaluation["model"] == best].iloc[0]
            st.markdown("### Selected model")
            m1, m2, m3 = st.columns(3)
            m1.metric("Model", best)
            m2.metric("Test MAE", f"{row['test_mae']:.2f} LKR")
            m3.metric("Test R²", f"{row['test_r2']:.3f}")

elif page == "Price prediction":
    if df.empty:
        st.error("No processed dataset is available.")
    else:
        st.subheader("Next-week food price prediction")
        product = st.selectbox("Food product", sorted(df["product_name"].unique()))
        districts = sorted(df.loc[df["product_name"] == product, "district"].unique())
        district = st.selectbox("District", districts)
        group = df[
            (df["product_name"] == product) &
            (df["district"] == district)
        ].sort_values("observation_date").tail(30)

        if group.empty:
            st.warning("No historical observations are available for this selection.")
        else:
            latest_row = group.iloc[-1]
            latest_date = pd.Timestamp(latest_row["observation_date"])
            if (pd.Timestamp.now().normalize() - latest_date).days > 45:
                st.warning(
                    f"The latest available observation is {latest_date.strftime('%d %b %Y')}. "
                    "It may be too old for a reliable current-week forecast."
                )

            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric(
                    "Latest average price",
                    f"LKR {latest_row['average_retail_price_lkr']:,.2f}",
                    help=f"Observed on {latest_date.strftime('%d %b %Y')}",
                )
                st.caption(f"Unit: {latest_row['measurement_unit']}")

                if artifact:
                    prices = group["average_retail_price_lkr"].tolist()
                    values = [latest_row["average_retail_price_lkr"]]
                    lag1 = prices[-1] if len(prices) >= 1 else values[-1]
                    lag2 = prices[-2] if len(prices) >= 2 else lag1
                    lag3 = prices[-3] if len(prices) >= 3 else lag2
                    lag4 = prices[-4] if len(prices) >= 4 else lag3
                    lag8 = prices[-8] if len(prices) >= 8 else lag4
                    recent4 = prices[-4:] if len(prices) >= 4 else prices
                    recent8 = prices[-8:] if len(prices) >= 8 else prices
                    change = lag1 - lag2
                    pct_change = change / lag2 if lag2 else 0.0
                    row = pd.DataFrame([{
                        "product_name": product,
                        "product_category": latest_row["product_category"],
                        "measurement_unit": latest_row["measurement_unit"],
                        "district": district,
                        "current_week_price": lag1,
                        "price_lag_1": lag1,
                        "price_lag_2": lag2,
                        "price_lag_3": lag3,
                        "price_lag_4": lag4,
                        "price_lag_8": lag8,
                        "rolling_mean_4_weeks": float(np.mean(recent4)),
                        "rolling_mean_8_weeks": float(np.mean(recent8)),
                        "rolling_std_4_weeks": float(np.std(recent4)),
                        "rolling_min_4_weeks": float(np.min(recent4)),
                        "rolling_max_4_weeks": float(np.max(recent4)),
                        "weekly_price_change": change,
                        "weekly_percentage_change": pct_change,
                        "year": latest_date.year,
                        "month": latest_date.month,
                        "week_of_year": latest_date.isocalendar().week,
                        "quarter": ((latest_date.month - 1) // 3) + 1,
                        "month_sin": np.sin(2 * np.pi * latest_date.month / 12),
                        "month_cos": np.cos(2 * np.pi * latest_date.month / 12),
                        "week_sin": np.sin(2 * np.pi * latest_date.isocalendar().week / 52),
                        "week_cos": np.cos(2 * np.pi * latest_date.isocalendar().week / 52),
                    }])
                    features = artifact["features"]
                    prediction = float(max(artifact["model"].predict(row[features])[0], 0))
                    difference = prediction - lag1
                    percentage = (difference / lag1 * 100) if lag1 else 0.0
                    if percentage > 2:
                        trend = "Increasing"
                    elif percentage < -2:
                        trend = "Decreasing"
                    else:
                        trend = "Stable"
                    forecast_date = latest_date + pd.Timedelta(days=7)
                    st.metric("Predicted next-week price", f"LKR {prediction:,.2f}")
                    st.metric("Expected change", f"{difference:+,.2f} LKR")
                    st.metric("Percentage change", f"{percentage:+.2f}%")
                    st.metric("Trend", trend)
                    st.caption(f"Forecast week after {forecast_date.strftime('%d %b %Y')}")

            with c2:
                fig = px.line(
                    group, x="observation_date", y="average_retail_price_lkr",
                    markers=True,
                    labels={"observation_date": "Reporting date",
                            "average_retail_price_lkr": "Average retail price (LKR)"},
                )
                fig.update_layout(height=360)
                st.plotly_chart(fig, use_container_width=True)

            if artifact:
                st.markdown("### Model explanation")
                model = artifact["model"]
                if hasattr(model, "named_steps"):
                    estimator = model.named_steps.get("model")
                    preprocessor = model.named_steps.get("preprocess")
                    if estimator is not None and hasattr(estimator, "feature_importances_"):
                        names = preprocessor.get_feature_names_out()
                        importance = pd.Series(estimator.feature_importances_, index=names)
                        top = importance.sort_values(ascending=False).head(5)
                        fig_imp = px.bar(
                            x=top.values, y=[name.replace("numeric__", "").replace("categorical__", "") for name in top.index],
                            orientation="h",
                            labels={"x": "Relative feature importance", "y": "Feature"},
                        )
                        fig_imp.update_layout(height=300, yaxis={"categoryorder": "total ascending"})
                        st.plotly_chart(fig_imp, use_container_width=True)
                        st.caption(
                            "Feature importance shows model usage patterns; it does not demonstrate causal relationships."
                        )

elif page == "Historical analysis":
    if df.empty:
        st.error("No processed dataset is available.")
    else:
        st.subheader("Historical price analysis")
        product = st.selectbox("Product", sorted(df["product_name"].unique()), key="history_product")
        history = df[df["product_name"] == product].copy()
        min_date, max_date = history["observation_date"].min(), history["observation_date"].max()
        date_range = st.slider(
            "Date range",
            min_value=min_date.to_pydatetime(),
            max_value=max_date.to_pydatetime(),
            value=(min_date.to_pydatetime(), max_date.to_pydatetime()),
        )
        history = history[
            (history["observation_date"] >= pd.Timestamp(date_range[0])) &
            (history["observation_date"] <= pd.Timestamp(date_range[1]))
        ]
        fig = px.line(history, x="observation_date", y="average_retail_price_lkr",
                      markers=True, title=f"{product} weekly retail price")
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        monthly = history.assign(month=history["observation_date"].dt.month_name()).groupby("month")["average_retail_price_lkr"].mean().reset_index()
        c1.plotly_chart(px.bar(monthly, x="month", y="average_retail_price_lkr", title="Monthly average"), use_container_width=True)
        volatility = history.set_index("observation_date")["average_retail_price_lkr"].pct_change().std()
        c2.metric("Historical volatility (weekly return std.)", f"{volatility:.3f}")

elif page == "Model performance":
    st.subheader("Model comparison")
    if evaluation.empty:
        st.warning("Run model training to generate evaluation results.")
    else:
        st.dataframe(evaluation, use_container_width=True)
        fig = px.bar(
            evaluation, x="model", y=["test_mae", "test_rmse"],
            barmode="group", title="Test error by model (LKR)",
        )
        st.plotly_chart(fig, use_container_width=True)
        predictions_path = ROOT / "reports" / "test_predictions.csv"
        if predictions_path.exists():
            pred = pd.read_csv(predictions_path, parse_dates=["observation_date"])
            fig_actual = px.scatter(
                pred, x="next_week_price", y="predicted_next_week_price",
                color="product_name", title="Actual versus predicted prices",
                labels={"next_week_price": "Actual next-week price (LKR)",
                        "predicted_next_week_price": "Predicted next-week price (LKR)"},
            )
            fig_actual.add_scatter(
                x=pred["next_week_price"], y=pred["next_week_price"],
                mode="lines", name="Perfect prediction",
            )
            st.plotly_chart(fig_actual, use_container_width=True)

elif page == "Dataset explorer":
    st.subheader("Dataset explorer")
    if df.empty:
        st.error("No processed dataset is available.")
    else:
        search = st.text_input("Search product")
        preview = df[df["product_name"].str.contains(search, case=False, na=False)] if search else df
        st.dataframe(preview.head(500), use_container_width=True)
        st.caption(f"Showing up to 500 of {len(preview):,} matching rows")
        st.download_button(
            "Download processed dataset",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="sri_lanka_weekly_food_prices.csv",
            mime="text/csv",
        )
        dictionary_path = ROOT / "data" / "metadata" / "data_dictionary.csv"
        if dictionary_path.exists():
            st.markdown("### Column descriptions")
            st.dataframe(pd.read_csv(dictionary_path), use_container_width=True)
        st.markdown("### Original source")
        st.write("[Department of Census and Statistics – Retail Prices](https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices)")

else:
    st.subheader("About LankaPrice AI")
    st.markdown(
        """
        **Objective:** Forecast the following week's average retail food price for selected products
        using authentic reports published for main markets in Sri Lanka's Colombo District.

        **Dataset methodology:** The project downloads official DCS reports, extracts price observations,
        validates units and dates, removes duplicate observations, and engineers time-series lag features.

        **ML methodology:** Chronological validation is used to prevent future information from entering
        training. The system compares naive, linear, tree, ensemble and gradient-boosting models.

        **Important limitations:** Coverage is Colombo District only. Reporting gaps are not filled.
        Predictions should not be treated as a guarantee or as current-week forecasts when source data is old.
        """
    )
    st.markdown("### References")
    st.write("- Department of Census and Statistics Sri Lanka, Open Market Weekly Average Retail Prices.")
    st.write("- Scikit-learn and CatBoost/LightGBM documentation.")
