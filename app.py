import streamlit as st
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.arima.model import ARIMA

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Netflix Forecast", layout="wide")

# ------------------ STYLE ------------------
st.markdown("""
<style>
body {background-color: #0b0b0b; color: white;}

h1, h2 {
    color: #E50914;
    text-align: center;
}

/* Box Style */
.box {
    background-color: #111;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E50914;
    box-shadow: 0 0 10px #E50914;
    margin-bottom: 15px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>🎬 NETFLIX STOCK ANALYTICS</h1>", unsafe_allow_html=True)

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    data = yf.download("NFLX", start="2015-01-01", end="2026-01-01")
    data.columns = data.columns.get_level_values(0)
    return data

data = load_data()

# ------------------ MODEL ------------------
model = ARIMA(data['Close'], order=(1,1,1))
model_fit = model.fit()

# ------------------ FORECAST ------------------
future_dates = pd.date_range(start=data.index[-1], end="2026-05-31", freq='B')
steps = len(future_dates)

forecast = model_fit.forecast(steps=steps)
forecast_series = pd.Series(forecast.values, index=future_dates)

# ------------------ GRAPH 1 ------------------
fig1, ax1 = plt.subplots(figsize=(6,3))
ax1.plot(data['Close'], color='white')
ax1.set_title("Stock Trend", color='white')
ax1.set_xlabel("Date", color='white')
ax1.set_ylabel("Price", color='white')
ax1.tick_params(colors='white')
ax1.set_facecolor('#0b0b0b')
fig1.patch.set_facecolor('#0b0b0b')

# ------------------ GRAPH 2 ------------------
recent_data = data['Close'][-200:]

fig2, ax2 = plt.subplots(figsize=(6,3))
ax2.plot(recent_data, label='Actual', color='white')
ax2.plot(forecast_series, label='Forecast', color='#E50914', linewidth=2)

ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax2.get_xticklabels(), rotation=45)

ax2.set_title("Forecast (Till May 2026)", color='white')
ax2.set_xlabel("Date", color='white')
ax2.set_ylabel("Price", color='white')
ax2.tick_params(colors='white')

ax2.legend()
ax2.set_facecolor('#0b0b0b')
fig2.patch.set_facecolor('#0b0b0b')

# ------------------ LAYOUT ------------------
col1, col2 = st.columns(2)

with col1:
    st.pyplot(fig1)

with col2:
    st.pyplot(fig2)

# ------------------ BUSINESS LOGIC ------------------
current_price = data['Close'].iloc[-1]

short_term = forecast_series.iloc[:30]
short_growth = ((short_term.mean() - current_price) / current_price) * 100

predicted_price = forecast_series.iloc[-1]

def get_rec(g):
    if g > 5:
        return "BUY"
    elif g >= -2:
        return "HOLD"
    else:
        return "SELL"

short_rec = get_rec(short_growth)
long_rec = get_rec((predicted_price - current_price) / current_price * 100)

# ------------------ KPIs ------------------
st.markdown("## 💡 Business Insights")

c1, c2, c3 = st.columns(3)
c1.metric("Current Price", f"{current_price:.2f}")
c2.metric("Short-Term Growth", f"{short_growth:.2f}%")
c3.metric("Predicted Price (May 2026)", f"{predicted_price:.2f}")

# ------------------ BOXED RECOMMENDATIONS ------------------
col1, col2 = st.columns(2)

with col1:
    st.markdown(f"""
    <div class="box">
        <h3>Short-Term (30 Days)</h3>
        <p>{forecast_series.index[0].date()} → {forecast_series.index[29].date()}</p>
        <h2>{short_rec}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="box">
        <h3>Long-Term (Till May 2026)</h3>
        <p>{forecast_series.index[0].date()} → {forecast_series.index[-1].date()}</p>
        <h2>{long_rec}</h2>
    </div>
    """, unsafe_allow_html=True)

# ------------------ DAILY RECOMMENDATION ------------------
st.markdown("## ⚡ Daily Recommendation")

today = pd.Timestamp.today().date()

daily_forecast = forecast_series.iloc[:5].mean()
daily_growth = ((daily_forecast - current_price) / current_price) * 100
daily_rec = get_rec(daily_growth)

st.markdown(f"""
<div style="display:flex; justify-content:center;">
    <div style="
        background-color:#111;
        padding:15px;
        border-radius:10px;
        border:1px solid #E50914;
        font-size:22px;
        font-weight:bold;
        text-align:center;
        width:300px;
    ">
        {today} → <span style="color:#E50914;">{daily_rec}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ------------------ NOTE ------------------
st.info("⚠️ Forecasts are model-based estimates and may carry uncertainty, especially long-term.")