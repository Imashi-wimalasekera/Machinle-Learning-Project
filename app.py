import pickle
import pandas as pd
import streamlit as st
from features import make_features

st.title("Sri Lanka Food Price Alert")
st.caption("Will a price rise more than 5% next month?")

with open("model.pkl", "rb") as f:
    saved = pickle.load(f)
data = pd.read_csv("clean.csv", parse_dates=["date"])
data = data[data["market"].isin(saved["markets"]) & data["item"].isin(saved["items"])]

market = st.selectbox("Market", sorted(data["market"].unique()))
item = st.selectbox("Food item", sorted(data[data["market"] == market]["item"].unique()))
hist = data[(data["market"] == market) & (data["item"] == item)].sort_values("date")
last = hist.iloc[-1]
st.line_chart(hist.set_index("date")["price"])
st.write(f"Latest data: {last['date']:%B %Y}. You can change the prices below (LKR).")

key = f"{market}-{item}"
def ask(label, col):
    return st.number_input(label, min_value=0.01, value=float(last[col]), key=f"{key}-{col}")

row = {"market": market, "item": item, "date": last["date"],
       "price": ask("Price this month", "price"), "lag1": ask("Price 1 month ago", "lag1"),
       "lag3": ask("Price 3 months ago", "lag3"), "avg6": ask("Average of last 6 months", "avg6")}

if st.button("Predict", type="primary"):
    X = make_features(pd.DataFrame([row]), saved["markets"], saved["items"])
    p = float(saved["model"].predict_proba(X)[0, 1])
    st.metric("Price rise risk score", f"{p:.0%}")
    st.progress(p)
    if p >= 0.5:
        st.warning("High risk of a rise next month.")
    else:
        st.success("Low risk of a sharp rise.")
    st.caption(f"Model: {saved['name']}")
