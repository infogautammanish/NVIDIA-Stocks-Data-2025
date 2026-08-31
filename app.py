# ============================================================================
# NVIDIA STOCK PRICE PREDICTION DASHBOARD
# FINAL CLEAN VERSION
# ============================================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

from datetime import timedelta

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="NVIDIA Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown(
    """
    <style>

    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #76B900;
        text-align: center;
        padding: 1rem;
    }

    .insight-box {
        background-color: #f0f2f6;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 10px;
        border-left: 5px solid #76B900;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================================
# RECOMMENDATION FUNCTION
# ============================================================================

def generate_recommendation(
    prediction,
    current_price,
    confidence
):

    if current_price <= 0:
        expected_return = 0.0
    else:
        expected_return = (
            (prediction - current_price)
            / current_price
        ) * 100

    # Confidence
    if confidence >= 0.80:

        confidence_level = "High"
        risk_adjustment = 1.0

    elif confidence >= 0.60:

        confidence_level = "Medium"
        risk_adjustment = 1.5

    elif confidence >= 0.40:

        confidence_level = "Low"
        risk_adjustment = 2.0

    else:

        confidence_level = "Very Low"
        risk_adjustment = 2.5

    # Recommendation
    if expected_return > 2.5:

        sentiment = "Strongly Bullish 🚀"
        action = "BUY"
        action_details = (
            "Consider a cautious entry with "
            "proper risk management."
        )
        position_size = "Normal"
        icon = "🟢"

    elif expected_return > 1.0:

        sentiment = "Bullish 📈"
        action = "BUY"
        action_details = (
            "Consider staggered entry "
            "or buying on pullbacks."
        )
        position_size = "Small"
        icon = "🟢"

    elif expected_return > -1.0:

        sentiment = "Neutral ⚖️"
        action = "HOLD"
        action_details = (
            "Wait for clearer market signals "
            "before taking a position."
        )
        position_size = "Hold"
        icon = "🟡"

    elif expected_return > -2.5:

        sentiment = "Bearish 📉"
        action = "SELL"
        action_details = (
            "Consider reducing exposure "
            "and managing downside risk."
        )
        position_size = "Reduced"
        icon = "🟠"

    else:

        sentiment = "Strongly Bearish 🔻"
        action = "SELL"
        action_details = (
            "Consider significantly reducing "
            "exposure and managing downside risk."
        )
        position_size = "Minimal"
        icon = "🔴"

    return {
        "prediction": prediction,
        "current_price": current_price,
        "expected_return": expected_return,
        "expected_return_pct": f"{expected_return:.2f}%",
        "sentiment": sentiment,
        "action": action,
        "action_details": action_details,
        "position_size": position_size,
        "confidence_level": confidence_level,
        "risk_adjustment": risk_adjustment,
        "icon": icon
    }


# ============================================================================
# LOAD STOCK DATA
# ============================================================================

@st.cache_data(ttl=3600)
def load_data(
    ticker="NVDA",
    period="5y"
):

    try:

        ticker = str(ticker).strip().upper()

        if not ticker:
            return None

        stock = yf.Ticker(ticker)

        df = stock.history(
            period=period,
            auto_adjust=False
        )

        if df is None or df.empty:
            return None

        # Reset index
        df = df.reset_index()

        # Flatten MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):

            df.columns = [
                "_".join(
                    str(x)
                    for x in col
                    if str(x) != ""
                ).strip("_")
                for col in df.columns
            ]

        # Lowercase
        df.columns = [
            str(col).lower()
            for col in df.columns
        ]

        # Find date column
        if "date" not in df.columns:

            date_columns = [
                col
                for col in df.columns
                if "date" in str(col)
            ]

            if date_columns:

                df.rename(
                    columns={
                        date_columns[0]: "date"
                    },
                    inplace=True
                )

            else:
                return None

        # ================================================================
        # TIMEZONE FIX
        # ================================================================

        # Convert date to UTC first
        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce",
            utc=True
        )

        # Remove timezone
        df["date"] = (
            df["date"]
            .dt
            .tz_localize(None)
        )

        # Remove invalid dates
        df.dropna(
            subset=["date"],
            inplace=True
        )

        # Sort
        df.sort_values(
            "date",
            inplace=True
        )

        df.reset_index(
            drop=True,
            inplace=True
        )

        # ================================================================
        # NUMERIC COLUMNS
        # ================================================================

        required_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

        for column in required_columns:

            if column not in df.columns:
                return None

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df.dropna(
            subset=[
                "open",
                "high",
                "low",
                "close"
            ],
            inplace=True
        )

        df.reset_index(
            drop=True,
            inplace=True
        )

        if df.empty:
            return None

        # ================================================================
        # TECHNICAL INDICATORS
        # ================================================================

        # Returns
        df["returns"] = (
            df["close"]
            .pct_change()
        )

        # Moving averages
        df["ma_7"] = (
            df["close"]
            .rolling(7)
            .mean()
        )

        df["ma_20"] = (
            df["close"]
            .rolling(20)
            .mean()
        )

        df["ma_50"] = (
            df["close"]
            .rolling(50)
            .mean()
        )

        df["ma_200"] = (
            df["close"]
            .rolling(200)
            .mean()
        )

        # Volatility
        df["volatility"] = (
            df["returns"]
            .rolling(20)
            .std()
            * 100
        )

        # Daily range
        df["daily_range"] = (
            df["high"]
            - df["low"]
        )

        # Volume MA
        df["volume_ma"] = (
            df["volume"]
            .rolling(20)
            .mean()
        )

        # Volume ratio
        df["volume_ratio"] = np.where(
            df["volume_ma"] > 0,
            df["volume"]
            / df["volume_ma"],
            np.nan
        )

        return df

    except Exception as e:

        st.error(
            f"Error loading stock data: {e}"
        )

        return None


# ============================================================================
# PRICE PREDICTION
# ============================================================================

@st.cache_data(ttl=3600)
def predict_next_price(df):

    if df is None:
        return None, 0.5

    if len(df) < 20:
        return None, 0.5

    prices = (
        df["close"]
        .iloc[-20:]
        .astype(float)
        .values
    )

    # Exponential weights
    weights = np.exp(
        np.linspace(
            0,
            1,
            len(prices)
        )
    )

    weights = (
        weights
        / weights.sum()
    )

    prediction = float(
        np.average(
            prices,
            weights=weights
        )
    )

    # Confidence
    recent_returns = (
        df["returns"]
        .iloc[-20:]
        .dropna()
    )

    if recent_returns.empty:

        confidence = 0.50

    else:

        volatility = float(
            recent_returns.std()
        )

        if np.isnan(volatility):

            confidence = 0.50

        else:

            confidence = max(
                0.30,
                min(
                    0.90,
                    1 - volatility * 10
                )
            )

    return prediction, confidence


# ============================================================================
# SAFE DATE FILTER
# ============================================================================

def filter_data_by_date(
    df,
    start_date,
    end_date
):

    if df is None or df.empty:
        return df

    # Convert dataframe datetime to Python date
    data_dates = df["date"].dt.date

    # Compare Python date with Python date
    mask = (
        (data_dates >= start_date)
        &
        (data_dates <= end_date)
    )

    return df.loc[mask].copy()


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():

    # ========================================================================
    # HEADER
    # ========================================================================

    st.markdown(
        """
        <div class="main-header">
            🚀 NVIDIA Stock Price Predictor
        </div>
        """,
        unsafe_allow_html=True
    )

    # ========================================================================
    # SIDEBAR
    # ========================================================================

    with st.sidebar:

        st.image(
            "https://upload.wikimedia.org/wikipedia/en/thumb/7/7a/NVIDIA_logo.svg/1200px-NVIDIA_logo.svg.png",
            use_container_width=True
        )

        st.header("⚙️ Settings")

        ticker = st.text_input(
            "Stock Ticker",
            value="NVDA"
        )

        ticker = (
            ticker
            .strip()
            .upper()
        )

        period = st.selectbox(
            "Data Period",
            [
                "1mo",
                "3mo",
                "6mo",
                "1y",
                "2y",
                "5y",
                "max"
            ],
            index=5
        )

        if st.button(
            "🔄 Refresh Data",
            use_container_width=True
        ):

            st.cache_data.clear()

            st.success(
                "Data refreshed!"
            )

            st.rerun()

        st.divider()

        st.header("ℹ️ About")

        st.info(
            """
            This dashboard analyzes stock
            market data using Yahoo Finance.

            Features:

            • Price analysis
            • Candlestick chart
            • Moving averages
            • Volume analysis
            • Volatility analysis
            • Price prediction
            • Market recommendation

            ⚠️ Educational purposes only.
            """

        )

    # ========================================================================
    # LOAD DATA
    # ========================================================================

    with st.spinner(
        f"Loading {ticker} data..."
    ):

        df = load_data(
            ticker,
            period
        )

    if df is None or df.empty:

        st.error(
            f"❌ Could not load data for {ticker}."
        )

        return

    if len(df) < 2:

        st.error(
            "❌ Not enough data available."
        )

        return

    # ========================================================================
    # CURRENT PRICE
    # ========================================================================

    current_price = float(
        df["close"].iloc[-1]
    )

    previous_price = float(
        df["close"].iloc[-2]
    )

    price_change = (
        current_price
        - previous_price
    )

    if previous_price != 0:

        price_change_pct = (
            price_change
            / previous_price
        ) * 100

    else:

        price_change_pct = 0

    # ========================================================================
    # TOP METRICS
    # ========================================================================

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    with col1:

        st.metric(
            "Current Price",
            f"${current_price:.2f}",
            f"{price_change_pct:.2f}%"
        )

    with col2:

        high = float(
            df["high"].iloc[-1]
        )

        low = float(
            df["low"].iloc[-1]
        )

        st.metric(
            "Day's Range",
            f"${low:.2f} - ${high:.2f}",
            f"${high - low:.2f}"
        )

    with col3:

        volume = float(
            df["volume"].iloc[-1]
        )

        volume_ma = (
            df["volume_ma"].iloc[-1]
        )

        if (
            pd.isna(volume_ma)
            or volume_ma == 0
        ):

            volume_ratio = 0

        else:

            volume_ratio = (
                volume / volume_ma
            )

        st.metric(
            "Volume",
            f"{volume:,.0f}",
            f"{volume_ratio:.2f}x avg"
        )

    with col4:

        volatility = (
            df["volatility"].iloc[-1]
        )

        if pd.isna(volatility):

            volatility = 0

        st.metric(
            "20-Day Volatility",
            f"{volatility:.2f}%"
        )

    # ========================================================================
    # PRICE ANALYSIS
    # ========================================================================

    st.subheader(
        "📊 Price Analysis"
    )

    # Convert to Python date
    min_date = (
        df["date"]
        .min()
        .date()
    )

    max_date = (
        df["date"]
        .max()
        .date()
    )

    default_start = max(
        min_date,
        max_date - timedelta(days=180)
    )

    col1, col2 = st.columns(2)

    with col1:

        start_date = st.date_input(
            "📅 Start Date",
            value=default_start,
            min_value=min_date,
            max_value=max_date
        )

    with col2:

        end_date = st.date_input(
            "📅 End Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )

    # Validate date range
    if start_date > end_date:

        st.error(
            "❌ Start Date cannot be after End Date."
        )

        return

    # ========================================================================
    # FILTER DATA
    # ========================================================================

    df_filtered = filter_data_by_date(
        df,
        start_date,
        end_date
    )

    if df_filtered.empty:

        st.warning(
            "No trading data found for this date range. "
            "Showing all available data."
        )

        df_filtered = df.copy()

    # ========================================================================
    # CANDLESTICK CHART
    # ========================================================================

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[
            0.70,
            0.30
        ],
        subplot_titles=[
            "Price",
            "Volume"
        ]
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df_filtered["date"],
            open=df_filtered["open"],
            high=df_filtered["high"],
            low=df_filtered["low"],
            close=df_filtered["close"],
            name="NVDA"
        ),
        row=1,
        col=1
    )

    # MA 7
    fig.add_trace(
        go.Scatter(
            x=df_filtered["date"],
            y=df_filtered["ma_7"],
            mode="lines",
            name="MA 7"
        ),
        row=1,
        col=1
    )

    # MA 20
    fig.add_trace(
        go.Scatter(
            x=df_filtered["date"],
            y=df_filtered["ma_20"],
            mode="lines",
            name="MA 20"
        ),
        row=1,
        col=1
    )

    # MA 50
    fig.add_trace(
        go.Scatter(
            x=df_filtered["date"],
            y=df_filtered["ma_50"],
            mode="lines",
            name="MA 50"
        ),
        row=1,
        col=1
    )

    # Volume colors
    volume_colors = [
        "green"
        if close >= open_price
        else "red"

        for close, open_price
        in zip(
            df_filtered["close"],
            df_filtered["open"]
        )
    ]

    # Volume
    fig.add_trace(
        go.Bar(
            x=df_filtered["date"],
            y=df_filtered["volume"],
            name="Volume",
            marker_color=volume_colors,
            opacity=0.70
        ),
        row=2,
        col=1
    )

    fig.update_layout(
        height=650,
        template="plotly_white",
        showlegend=True,
        xaxis_rangeslider_visible=False
    )

    fig.update_yaxes(
        title_text="Price ($)",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="Volume",
        row=2,
        col=1
    )

    fig.update_xaxes(
        title_text="Date",
        row=2,
        col=1
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ========================================================================
    # PREDICTION
    # ========================================================================

    st.subheader(
        "🔮 Price Prediction"
    )

    prediction, confidence = (
        predict_next_price(df)
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            "### 📍 Current Price"
        )

        st.metric(
            "",
            f"${current_price:.2f}"
        )

    with col2:

        st.markdown(
            "### 🎯 Predicted Price"
        )

        if prediction is not None:

            if current_price != 0:

                prediction_change = (
                    (
                        prediction
                        - current_price
                    )
                    / current_price
                ) * 100

            else:

                prediction_change = 0

            st.metric(
                "Next Day",
                f"${prediction:.2f}",
                f"{prediction_change:.2f}%"
            )

            st.caption(
                f"Confidence: "
                f"{confidence:.1%}"
            )

        else:

            st.warning(
                "Insufficient data."
            )

    # ========================================================================
    # RECOMMENDATION
    # ========================================================================

    if prediction is not None:

        recommendation = (
            generate_recommendation(
                prediction,
                current_price,
                confidence
            )
        )

        with col3:

            st.markdown(
                "### 💡 Recommendation"
            )

            action = (
                recommendation["action"]
            )

            sentiment = (
                recommendation["sentiment"]
            )

            expected_return = (
                recommendation[
                    "expected_return_pct"
                ]
            )

            icon = (
                recommendation["icon"]
            )

            # ================================================================
            # NO CUSTOM HTML
            # ================================================================

            if action == "BUY":

                st.success(
                    f"""
                    {icon} **{action}**

                    **{sentiment}**

                    Expected Return:
                    **{expected_return}**
                    """
                )

            elif action == "SELL":

                st.error(
                    f"""
                    {icon} **{action}**

                    **{sentiment}**

                    Expected Return:
                    **{expected_return}**
                    """
                )

            else:

                st.warning(
                    f"""
                    {icon} **{action}**

                    **{sentiment}**

                    Expected Return:
                    **{expected_return}**
                    """
                )

    # ========================================================================
    # DETAILED RECOMMENDATION
    # ========================================================================

    if prediction is not None:

        st.subheader(
            "📋 Detailed Recommendation"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                "### 📊 Analysis"
            )

            analysis_df = pd.DataFrame(
                {
                    "Metric": [
                        "Current Price",
                        "Predicted Price",
                        "Expected Return",
                        "Confidence Level"
                    ],

                    "Value": [
                        f"${current_price:.2f}",

                        f"${prediction:.2f}",

                        recommendation[
                            "expected_return_pct"
                        ],

                        recommendation[
                            "confidence_level"
                        ]
                    ]
                }
            )

            st.dataframe(
                analysis_df,
                hide_index=True,
                use_container_width=True
            )

        with col2:

            st.markdown(
                "### 💼 Action Plan"
            )

            st.info(
                f"""
                **Action:** {recommendation['action']}

                **Position Size:** {recommendation['position_size']}

                **Strategy:** {recommendation['action_details']}

                **Risk Adjustment:** {recommendation['risk_adjustment']:.1f}x
                """
            )

    # ========================================================================
    # ADVANCED ANALYTICS
    # ========================================================================

    st.subheader(
        "📈 Advanced Analytics"
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Returns Distribution",
            "Technical Indicators",
            "Volatility Analysis"
        ]
    )

    # ========================================================================
    # RETURNS DISTRIBUTION
    # ========================================================================

    with tab1:

        returns = (
            df_filtered["returns"]
            .dropna()
        )

        if not returns.empty:

            fig_returns = px.histogram(
                x=returns,
                nbins=50,
                title="Daily Returns Distribution"
            )

            fig_returns.update_layout(
                xaxis_title="Daily Return",
                yaxis_title="Frequency",
                template="plotly_white"
            )

            fig_returns.add_vline(
                x=0,
                line_dash="dash",
                line_color="red"
            )

            st.plotly_chart(
                fig_returns,
                use_container_width=True
            )

        else:

            st.info(
                "No return data available."
            )

    # ========================================================================
    # TECHNICAL INDICATORS
    # ========================================================================

    with tab2:

        latest = df.iloc[-1]

        def format_price(value):

            if pd.isna(value):
                return "N/A"

            return f"${float(value):.2f}"

        def format_percent(value):

            if pd.isna(value):
                return "N/A"

            return f"{float(value):.2f}%"

        indicators_df = pd.DataFrame(
            {
                "Indicator": [
                    "MA 7",
                    "MA 20",
                    "MA 50",
                    "MA 200",
                    "Volatility"
                ],

                "Value": [
                    format_price(
                        latest["ma_7"]
                    ),

                    format_price(
                        latest["ma_20"]
                    ),

                    format_price(
                        latest["ma_50"]
                    ),

                    format_price(
                        latest["ma_200"]
                    ),

                    format_percent(
                        latest["volatility"]
                    )
                ]
            }
        )

        st.dataframe(
            indicators_df,
            hide_index=True,
            use_container_width=True
        )

    # ========================================================================
    # VOLATILITY
    # ========================================================================

    with tab3:

        volatility_df = (
            df_filtered[
                [
                    "date",
                    "volatility"
                ]
            ]
            .dropna()
        )

        if not volatility_df.empty:

            fig_volatility = px.line(
                volatility_df,
                x="date",
                y="volatility",
                title="Volatility Over Time"
            )

            fig_volatility.update_layout(
                xaxis_title="Date",
                yaxis_title="Volatility (%)",
                template="plotly_white"
            )

            st.plotly_chart(
                fig_volatility,
                use_container_width=True
            )

        else:

            st.info(
                "No volatility data available."
            )

    # ========================================================================
    # MARKET INSIGHTS
    # ========================================================================

    st.subheader(
        "📝 Market Insights"
    )

    if len(df) >= 20:

        insights = []

        latest_close = float(
            df["close"].iloc[-1]
        )

        latest_ma20 = (
            df["ma_20"].iloc[-1]
        )

        latest_ma50 = (
            df["ma_50"].iloc[-1]
        )

        latest_volume_ratio = (
            df["volume_ratio"].iloc[-1]
        )

        latest_volatility = (
            df["volatility"].iloc[-1]
        )

        # MA 20
        if pd.notna(latest_ma20):

            if latest_close > latest_ma20:

                insights.append(
                    "✅ Price is above the "
                    "20-day moving average "
                    "(Bullish)"
                )

            else:

                insights.append(
                    "⚠️ Price is below the "
                    "20-day moving average "
                    "(Bearish)"
                )

        # MA 50
        if pd.notna(latest_ma50):

            if latest_close > latest_ma50:

                insights.append(
                    "✅ Price is above the "
                    "50-day moving average "
                    "(Bullish)"
                )

            else:

                insights.append(
                    "⚠️ Price is below the "
                    "50-day moving average "
                    "(Bearish)"
                )

        # Volume
        if pd.notna(
            latest_volume_ratio
        ):

            if latest_volume_ratio > 1.5:

                insights.append(
                    "📊 Trading volume is "
                    "significantly above average"
                )

            elif latest_volume_ratio > 1:

                insights.append(
                    "📊 Trading volume is "
                    "slightly above average"
                )

            else:

                insights.append(
                    "📊 Trading volume is "
                    "below average"
                )

        # Volatility
        if pd.notna(
            latest_volatility
        ):

            if latest_volatility > 3:

                insights.append(
                    "⚡ High volatility detected. "
                    "Risk is elevated."
                )

            else:

                insights.append(
                    "✨ Volatility is relatively low."
                )

        # Display
        for insight in insights:

            st.markdown(
                f"""
                <div class="insight-box">
                    {insight}
                </div>
                """,
                unsafe_allow_html=True
            )

    # ========================================================================
    # DATA INFORMATION
    # ========================================================================

    st.subheader(
        "📌 Dataset Information"
    )

    info1, info2, info3 = (
        st.columns(3)
    )

    with info1:

        st.metric(
            "Trading Days",
            f"{len(df):,}"
        )

    with info2:

        st.metric(
            "Data Start",
            df["date"]
            .min()
            .strftime("%Y-%m-%d")
        )

    with info3:

        st.metric(
            "Data End",
            df["date"]
            .max()
            .strftime("%Y-%m-%d")
        )

    # ========================================================================
    # FOOTER
    # ========================================================================

    st.divider()

    st.caption(
        """
        ⚠️ Disclaimer: This dashboard is for
        educational and demonstration purposes only.
        The prediction is a simple baseline model and
        should not be considered financial advice.
        """
    )


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    main()