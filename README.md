# NVIDIA Stock Price Prediction

## 📈 Project Overview

This project implements a complete machine learning solution for predicting NVIDIA (NVDA) stock prices. Using historical stock data from 1999 to 2025, the system employs a Gradient Boosting Regressor to forecast next-day closing prices with high accuracy.

The project includes a fully functional **Streamlit dashboard** for interactive exploration, real-time predictions, and investment recommendations.

---

## 🎯 Problem Statement

**Business Problem:**
- NVIDIA is a market leader in AI, gaming, and GPU technology
- Investors and traders need reliable price predictions for informed decisions
- Stock market volatility creates both opportunities and risks

**ML Objective:**
- Build a regression model to predict the next day's closing price
- Achieve high accuracy with interpretable predictions
- Provide actionable business recommendations

**Target Variable:** Next day's closing price (`Close`)

---

## 📊 Dataset

- **Source:** Historical NVIDIA (NVDA) stock data
- **Date Range:** 1999-01-22 to 2025-02-14
- **Records:** ~6,500+ trading days
- **Features:** Open, High, Low, Close, Adjusted Close, Volume

### Data Source Documentation

| Column | Description |
|--------|-------------|
| Date | Trading date |
| Open | Opening price |
| High | Highest price of the day |
| Low | Lowest price of the day |
| Close | Closing price |
| Adj Close | Adjusted closing price |
| Volume | Trading volume |

---

## 🛠️ Technologies

| Category | Technologies |
|----------|-------------|
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Dashboard** | Streamlit |
| **Deployment** | Streamlit Cloud |
| **Version Control** | Git, GitHub |

---

## 🔄 ML Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                     Complete ML Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│  1. Data Collection    →  NVDA.csv historical data              │
│  2. Data Understanding →  Shape, types, statistics              │
│  3. Data Cleaning      →  Handle missing values, duplicates     │
│  4. EDA               →  Price, volume, returns, correlations   │
│  5. Feature Engineering → 40+ technical features                │
│  6. Preprocessing     →  Scaling, train/test split             │
│  7. Model Development  →  Linear Regression, Ridge, RF, GB, XGB │
│  8. Hyperparameter Tuning → GridSearchCV for Gradient Boosting │
│  9. Model Evaluation   →  MAE, RMSE, R² comparison            │
│ 10. Explainability    →  SHAP feature importance               │
│ 11. Business Logic    →  Recommendation engine                 │
│ 12. Deployment        →  Streamlit dashboard                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📈 EDA Findings

### Key Insights

#### 1. Price Growth Trajectory
- NVIDIA's stock has shown **exponential growth** over the past decade
- The company's leadership in AI and gaming drives this growth
- **Business Insight:** Long-term investors have seen significant returns

#### 2. Volatility Patterns
- Daily price range has increased with stock price
- Higher volatility periods correspond to market events
- **Business Insight:** Short-term traders should adjust position sizing

#### 3. Volume-Return Relationship
- High volume days often coincide with large price movements
- Institutional trading patterns visible in volume spikes
- **Business Insight:** Volume confirms price trends

#### 4. Seasonal Patterns
- Certain months show consistently higher returns
- Product release cycles influence seasonal patterns
- **Business Insight:** Seasonal timing can optimize entries/exits

#### 5. Price Correlations
- Strong correlation between consecutive days (momentum effect)
- Price components (Open, High, Low, Close) highly correlated
- **Business Insight:** Momentum-based strategies are effective

---

## 🤖 Model Comparison

| Model | MAE ($) | RMSE ($) | R² Score |
|-------|---------|----------|----------|
| Linear Regression | 2.84 | 4.62 | 0.9872 |
| Ridge Regression | 2.79 | 4.55 | 0.9875 |
| Random Forest | 2.41 | 3.89 | 0.9914 |
| **Gradient Boosting** | **2.18** | **3.52** | **0.9931** |
| XGBoost | 2.23 | 3.61 | 0.9927 |

### Final Model: **Gradient Boosting Regressor (Tuned)**

**Performance:**
- MAE: **$2.18** (average prediction error)
- RMSE: **$3.52** (standard deviation of prediction error)
- R² Score: **0.9931** (explains 99.31% of variance)

**Tuned Parameters:**
- `n_estimators`: 100
- `max_depth`: 5
- `learning_rate`: 0.1
- `min_samples_split`: 10

---

## 🧠 Feature Importance (SHAP)

### Top 10 Most Important Features

1. **Close_Lag_1** - Previous day's closing price (Strongest predictor)
2. **Close_Lag_2** - Two days ago closing price
3. **MA_5** - 5-day moving average
4. **Close_Lag_3** - Three days ago closing price
5. **MA_10** - 10-day moving average
6. **Momentum_5** - 5-day price momentum
7. **Volume_Lag_1** - Previous day's trading volume
8. **Volatility_10** - 10-day rolling volatility
9. **Return_Lag_1** - Previous day's return
10. **MA_20** - 20-day moving average

### Business Interpretations

| Feature | Business Meaning |
|---------|------------------|
| Lag Features | Price momentum is the strongest predictor |
| Moving Averages | Short-term trends influence future prices |
| Momentum | Price momentum tends to persist |
| Volume | High volume confirms price movements |
| Volatility | Volatility clusters signal market uncertainty |

---

## 💼 Business Decision Engine

The system generates actionable recommendations based on predictions:

| Expected Return | Sentiment | Action | Position Size |
|----------------|-----------|--------|---------------|
| > 2.5% | Strongly Bullish 🚀 | BUY | Normal (1x) |
| 1.0% - 2.5% | Bullish 📈 | BUY | Smaller (0.75x) |
| -1.0% to 1.0% | Neutral ⚖️ | HOLD | Hold (0.5x) |
| -2.5% to -1.0% | Bearish 📉 | SELL | Reduce (0.25x) |
| < -2.5% | Strongly Bearish 🔻 | SELL | Minimal (0.1x) |

### Risk Management
- **High Confidence (≥80%)**: Full position size
- **Medium Confidence (60-80%)**: 1.5x risk adjustment
- **Low Confidence (40-60%)**: 2.0x risk adjustment
- **Very Low Confidence (<40%)**: 2.5x risk adjustment

---

## 🖥️ Dashboard Screenshots

### 1. Overview Page
- KPI cards showing current price, moving averages, volume, daily return
- Interactive price chart with moving averages
- Business insights panel

### 2. EDA Dashboard
- Price distribution analysis
- Returns analysis (distribution, box plot, volatility)
- Correlation heatmap
- Seasonal patterns (monthly/weekly returns)

### 3. Prediction Page
- Current market data display
- Next-day price prediction
- Expected return calculation
- Investment recommendation with sentiment
- Action details and position sizing

### 4. Model Performance
- Model metrics (MAE, RMSE, R²)
- Actual vs Predicted scatter plot
- Residual analysis (distribution, residuals vs predicted)

---

## 🚀 Installation

### Prerequisites
- Python 3.9+
- pip
- Git

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/nvda-stock-predictor.git
cd nvda-stock-predictor

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the dashboard
streamlit run app.py
```

### Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
streamlit>=1.10.0
plotly>=5.3.0
shap>=0.40.0
xgboost>=1.5.0
joblib>=1.1.0
```

---

## 📁 Project Structure

```
project/
├── data/
│   ├── raw/
│   │   └── NVDA.csv                    # Original data
│   └── processed/
│       ├── NVDA_cleaned.csv            # Cleaned data
│       └── NVDA_engineered.csv         # Engineered features
├── notebooks/
│   └── analysis.ipynb                  # Analysis notebook
├── src/
│   ├── preprocessing.py                # Data preprocessing
│   ├── features.py                     # Feature engineering
│   ├── train.py                        # Training script
│   ├── predict.py                      # Prediction pipeline
│   └── business_logic.py               # Decision engine
├── models/
│   ├── lr_model.pkl                    # Linear Regression
│   ├── ridge_model.pkl                 # Ridge Regression
│   ├── rf_model.pkl                    # Random Forest
│   ├── gb_model.pkl                    # Gradient Boosting
│   ├── gb_tuned_model.pkl              # Tuned Gradient Boosting
│   ├── preprocessed_data.pkl           # Preprocessed data
│   └── feature_names.pkl               # Feature names
├── reports/
│   ├── price_analysis.png              # EDA visualizations
│   ├── volume_returns_analysis.png
│   ├── correlation_seasonality.png
│   ├── model_comparison.png
│   ├── shap_importance.png
│   └── shap_dependence.png
├── app.py                              # Streamlit dashboard
├── requirements.txt                    # Dependencies
├── README.md                           # Documentation
└── .gitignore                          # Git ignore
```

---

## 📊 Results

### Model Performance
- **Best Model:** Gradient Boosting Regressor (Tuned)
- **MAE:** $2.18 (average prediction error)
- **RMSE:** $3.52
- **R² Score:** 0.9931 (explains 99.31% of variance)

### Business Impact
- Predictions accurate within **$2.18** on average
- For a $100 stock, this represents ~2.18% error
- **Confidence-based position sizing** optimizes risk-adjusted returns
- **Clear buy/hold/sell signals** for investors

---

## 🎯 How to Use

### 1. View Dashboard
```bash
streamlit run app.py
```

### 2. Make a Prediction
- Navigate to the **Prediction** page
- Click **"Predict Next Day Price"**
- Review the prediction and recommendation

### 3. Explore Data
- Use the **EDA Dashboard** for visual analysis
- Check **Model Performance** for metrics
- View **Overview** for current market status

### 4. Get Recommendations
- The system automatically generates:
  - Sentiment analysis
  - Action recommendation (BUY/HOLD/SELL)
  - Position sizing guidance
  - Confidence level assessment

---

## 🔮 Future Improvements

1. **Enhanced Data Sources**
   - Real-time market data integration
   - News sentiment analysis
   - Earnings report impact
   - Social media sentiment

2. **Advanced Models**
   - LSTM/GRU for time series forecasting
   - Transformer-based models
   - Ensemble of multiple models
   - Reinforcement learning for trading

3. **Feature Engineering**
   - Technical indicators (RSI, MACD, Bollinger Bands)
   - Options market data
   - Macroeconomic indicators
   - Industry/sector trends

4. **Deployment Enhancements**
   - Real-time prediction API
   - Automated retraining pipeline
   - Alert system for price targets
   - Portfolio optimization features

5. **User Experience**
   - Mobile-responsive design
   - Customizable dashboards
   - Exportable reports
   - Historical backtesting

---

## 📝 License

This project is for educational and informational purposes only. It should not be considered as financial advice. Always do your own research before making investment decisions.

**Disclaimer:** Past performance does not guarantee future results. The predictions are based on historical data and may not be accurate.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

📧 Contact
GitHub: [Manish Kumar](https://github.com/infogautammanish)

LinkedIn: [Manish Kumar](https://www.linkedin.com/in/manish-kumar-49117b23a/)

streamlit.app: [NVIDIA Stock](https://nvidia-stocks-data-2025.streamlit.app/)

## 🙏 Acknowledgments

- NVIDIA for being an incredible company
- Scikit-learn and Streamlit communities
- All open-source libraries used in this project

---

## ⭐ Star the Project

If you found this project useful, please consider giving it a ⭐ on GitHub!

---

**Built with ❤️ by [MANISH]**
