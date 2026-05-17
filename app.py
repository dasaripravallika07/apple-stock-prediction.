import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import date, timedelta

# Page Configuration
st.set_page_config(page_title="Pro Stock Predictor", page_icon="🚀", layout="wide")

# Custom CSS for vibrant colors and styling
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Sidebar background */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2c3e50 0%, #3498db 100%);
    }
    
    /* Sidebar text color adjustments */
    [data-testid="stSidebar"] .css-17eq0hr, [data-testid="stSidebar"] label, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: white !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #ff8a00, #e52e71);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(229, 46, 113, 0.4);
        color: white;
    }

    /* Headers */
    h1 {
        color: #1e293b;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    h2, h3 {
        color: #334155;
    }
    
    /* Metric boxes */
    [data-testid="stMetricValue"] {
        color: #e52e71;
        font-weight: bold;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: bold;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        color: #e52e71 !important;
        border-bottom: 3px solid #e52e71;
    }
</style>
""", unsafe_allow_html=True)

st.title("🚀 Next-Gen Stock Predictor")
st.markdown("Analyze and predict stock trends with a colorful, interactive dashboard. Use the sidebar to configure your analysis!")

# --- SIDEBAR CONFIGURATION ---
st.sidebar.markdown("<h2 style='color: white;'>⚙️ Configuration</h2>", unsafe_allow_html=True)
ticker = st.sidebar.selectbox("Select Stock Ticker", ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "META", "NVDA", "NFLX"])

st.sidebar.markdown("<h3 style='color: white;'>📅 Date Range</h3>", unsafe_allow_html=True)
end_date = date.today()
start_date = st.sidebar.date_input("Start Date", end_date - timedelta(days=365*3))
end_date_input = st.sidebar.date_input("End Date", end_date)

st.sidebar.markdown("<h3 style='color: white;'>🧠 Model Hyperparameters</h3>", unsafe_allow_html=True)
n_estimators = st.sidebar.slider("Number of Trees (Random Forest)", min_value=10, max_value=200, value=100, step=10)
max_depth = st.sidebar.slider("Max Depth", min_value=5, max_value=50, value=20, step=5)

# Action button
fetch_button = st.sidebar.button("Fetch & Analyze Data")

# --- MAIN APP LOGIC ---
@st.cache_data
def load_data(ticker_symbol, start, end):
    data = yf.download(ticker_symbol, start=start, end=end)
    data.reset_index(inplace=True)
    if not data.empty and data['Date'].dt.tz is not None:
        data['Date'] = data['Date'].dt.tz_localize(None)
    # Flatten MultiIndex columns if present (yfinance sometimes returns this)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] for col in data.columns]
    return data

# Always show content if data was fetched once
if fetch_button or 'data_loaded' in st.session_state:
    st.session_state['data_loaded'] = True
    
    with st.spinner("Fetching market data from Yahoo Finance..."):
        df = load_data(ticker, start_date, end_date_input)
    
    if df.empty:
        st.error("No data found for the selected range. Try adjusting the dates.")
    else:
        st.success(f"Successfully loaded {len(df)} days of historical data for **{ticker}**!")
        
        # UI Tabs
        tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "📈 Technical Analysis", "🤖 Model Prediction"])
        
        with tab1:
            st.header(f"{ticker} Market Data Overview")
            st.markdown("Here is a quick look at the most recent data points.")
            
            # Display metrics
            recent_close = df['Close'].iloc[-1]
            prev_close = df['Close'].iloc[-2]
            change = recent_close - prev_close
            change_pct = (change / prev_close) * 100
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Latest Close", f"${recent_close:.2f}", f"{change:.2f} ({change_pct:.2f}%)")
            col2.metric("Latest Open", f"${df['Open'].iloc[-1]:.2f}")
            col3.metric("Latest High", f"${df['High'].iloc[-1]:.2f}")
            col4.metric("Volume", f"{int(df['Volume'].iloc[-1]):,}")

            st.dataframe(df.tail(15), use_container_width=True)
            
            st.subheader("Historical Closing Price")
            fig1, ax1 = plt.subplots(figsize=(12, 5))
            ax1.plot(df['Date'], df['Close'], color='#3498db', linewidth=2.5)
            ax1.fill_between(df['Date'], df['Close'], color='#3498db', alpha=0.15)
            ax1.grid(True, linestyle='--', alpha=0.6)
            ax1.set_xlabel("Date")
            ax1.set_ylabel("Price (USD)")
            ax1.spines['top'].set_visible(False)
            ax1.spines['right'].set_visible(False)
            plt.xticks(rotation=45)
            st.pyplot(fig1)

        with tab2:
            st.header("Technical Indicators & Overlays")
            
            # Options for technical indicators
            c1, c2, c3 = st.columns(3)
            with c1:
                show_sma20 = st.checkbox("🟢 Show SMA (20 days)", value=True)
            with c2:
                show_sma50 = st.checkbox("🟠 Show SMA (50 days)", value=True)
            with c3:
                show_bb = st.checkbox("🟣 Show Bollinger Bands")
            
            # Calculate TA
            df_ta = df.copy()
            df_ta['SMA20'] = df_ta['Close'].rolling(window=20).mean()
            df_ta['SMA50'] = df_ta['Close'].rolling(window=50).mean()
            std20 = df_ta['Close'].rolling(window=20).std()
            df_ta['BB_upper'] = df_ta['SMA20'] + 2 * std20
            df_ta['BB_lower'] = df_ta['SMA20'] - 2 * std20
            
            # Plot
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            ax2.plot(df_ta['Date'], df_ta['Close'], label='Close Price', color='#2c3e50', alpha=0.8, linewidth=2)
            
            if show_sma20:
                ax2.plot(df_ta['Date'], df_ta['SMA20'], label='SMA 20', color='#00b894', linewidth=2)
            if show_sma50:
                ax2.plot(df_ta['Date'], df_ta['SMA50'], label='SMA 50', color='#fdcb6e', linewidth=2)
            if show_bb:
                ax2.plot(df_ta['Date'], df_ta['BB_upper'], label='BB Upper', color='#9b59b6', linestyle='--', alpha=0.7)
                ax2.plot(df_ta['Date'], df_ta['BB_lower'], label='BB Lower', color='#9b59b6', linestyle='--', alpha=0.7)
                ax2.fill_between(df_ta['Date'], df_ta['BB_lower'], df_ta['BB_upper'], color='#9b59b6', alpha=0.1)
            
            ax2.legend(loc="upper left")
            ax2.grid(True, alpha=0.3)
            ax2.set_xlabel("Date")
            ax2.set_ylabel("Price (USD)")
            st.pyplot(fig2)

        with tab3:
            st.header("Predictive Modeling Engine")
            st.info("Train a custom Machine Learning model (Random Forest Regressor) on the fly using the hyperparameters configured in the sidebar!")
            
            if st.button("🚀 Train Model & Predict"):
                with st.spinner(f"Training Random Forest Model (Trees: {n_estimators}, Max Depth: {max_depth})..."):
                    # Preprocessing
                    df_model = df.copy()
                    df_model['MA50'] = df_model['Close'].rolling(window=50).mean()
                    df_model['MA200'] = df_model['Close'].rolling(window=200).mean()
                    df_model.dropna(inplace=True)
                    
                    features = ['Open', 'High', 'Low', 'Volume', 'MA50', 'MA200']
                    target = 'Close'
                    
                    X = df_model[features]
                    y = df_model[target]
                    
                    # Ensure we have enough data
                    if len(X) < 100:
                        st.error("Not enough data to train. Please increase the date range in the sidebar.")
                    else:
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
                        
                        # Train Model
                        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
                        model.fit(X_train, y_train)
                        predictions = model.predict(X_test)
                        
                        # Metrics
                        mse = mean_squared_error(y_test, predictions)
                        rmse = np.sqrt(mse)
                        mae = mean_absolute_error(y_test, predictions)
                        
                        st.markdown("### 🏆 Model Performance")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("RMSE (Root Mean Sq Error)", f"${rmse:.2f}", delta="- lower is better", delta_color="inverse")
                        m2.metric("MAE (Mean Absolute Error)", f"${mae:.2f}", delta="- average mistake", delta_color="inverse")
                        m3.metric("Test Data Points", len(y_test))
                        
                        st.markdown("### 📈 Actual vs Predicted Prices")
                        fig3, ax3 = plt.subplots(figsize=(12, 5))
                        dates = df_model['Date'].iloc[-len(y_test):]
                        ax3.plot(dates, y_test, label='Actual Close Price', color='#2c3e50', linewidth=2.5)
                        ax3.plot(dates, predictions, label='Predicted Close Price', color='#e52e71', linestyle='--', linewidth=2.5)
                        ax3.legend(loc="upper left")
                        ax3.grid(True, alpha=0.3)
                        ax3.set_xlabel("Date")
                        ax3.set_ylabel("Price (USD)")
                        st.pyplot(fig3)
                        
                        st.balloons()
else:
    st.info("👈 Please select your configuration in the sidebar and click **'Fetch & Analyze Data'** to get started!")