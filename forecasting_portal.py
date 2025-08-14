import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Model imports
try:
    from chronos import ChronosPipeline
    import torch
    CHRONOS_AVAILABLE = True
except ImportError:
    CHRONOS_AVAILABLE = False
    st.warning("Chronos not available. Install with: pip install chronos-forecasting")

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from sklearn.metrics import mean_absolute_error, mean_squared_error
import io

# Page config
st.set_page_config(
    page_title="Time Series Forecasting Comparison Portal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .model-section {
        border: 2px solid #e6e6e6;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Helper Functions
def calculate_metrics(actual, predicted):
    """Calculate forecasting metrics"""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

def convert_to_returns(prices):
    """Convert prices to returns"""
    returns = np.diff(prices) / prices[:-1] * 100  # Percentage returns
    return returns

def convert_returns_to_prices(returns, last_price):
    """Convert returns back to prices"""
    prices = [last_price]
    for ret in returns:
        next_price = prices[-1] * (1 + ret/100)
        prices.append(next_price)
    return np.array(prices[1:])  # Exclude the initial price

def prepare_data_for_modeling(data, prediction_type):
    """Prepare data based on prediction type"""
    if prediction_type == "Return Prediction":
        return convert_to_returns(data)
    else:
        return data

def create_comprehensive_comparison_plot(historical_data, actual_target, forecasts, dates, historical_dates, target_dates, prediction_type):
    """Create comprehensive comparison plot with historical data, actual target, and all predictions"""
    fig = go.Figure()
    
    # Add historical data
    fig.add_trace(
        go.Scatter(
            x=historical_dates,
            y=historical_data,
            mode='lines',
            name='Historical Data',
            line=dict(color='blue', width=2),
            hovertemplate='<b>Historical</b><br>Date: %{x}<br>Value: %{y:.2f}<extra></extra>'
        )
    )
    
    # Add actual target data (test set)
    if actual_target is not None and len(actual_target) > 0:
        fig.add_trace(
            go.Scatter(
                x=target_dates,
                y=actual_target,
                mode='lines',
                name='Actual Target',
                line=dict(color='black', width=3),
                hovertemplate='<b>Actual Target</b><br>Date: %{x}<br>Value: %{y:.2f}<extra></extra>'
            )
        )
    
    # Add forecasts from all models
    colors = ['red', 'green', 'orange']
    model_names = ['Chronos', 'ARIMA', 'ETS']
    
    for forecast, name, color in zip(forecasts, model_names, colors):
        if forecast is not None:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=forecast,
                    mode='lines',
                    name=f'{name} Prediction',
                    line=dict(color=color, width=2, dash='dash'),
                    hovertemplate=f'<b>{name}</b><br>Date: %{{x}}<br>Value: %{{y:.2f}}<extra></extra>'
                )
            )
    
    # Update layout
    y_title = "Price ($)" if prediction_type == "Price Prediction" else "Returns (%)"
    fig.update_layout(
        title="Comprehensive Time Series Forecasting Comparison",
        xaxis_title="Date",
        yaxis_title=y_title,
        height=600,
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

def load_sample_data(ticker, period='2y'):
    """Load financial data from Yahoo Finance"""
    try:
        stock = yf.Ticker(ticker)
        data = stock.history(period=period)
        return data['Close'].reset_index()
    except Exception as e:
        st.error(f"Error loading data for {ticker}: {str(e)}")
        return None

def preprocess_data(df, date_col, value_col):
    """Preprocess the time series data"""
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    df = df[[date_col, value_col]].dropna()
    return df

@st.cache_data
def run_chronos_forecast(data, forecast_horizon):
    """Run Chronos forecasting model"""
    if not CHRONOS_AVAILABLE:
        return None, "Chronos not available"
    
    try:
        # Initialize Chronos pipeline
        pipeline = ChronosPipeline.from_pretrained(
            "amazon/chronos-t5-base",
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        
        # Ensure data is a numpy array
        if hasattr(data, 'values'):
            data_values = data.values
        else:
            data_values = np.array(data)
        
        # Prepare data for Chronos
        context = torch.tensor(data_values, dtype=torch.float32)
        
        # Generate forecast
        forecast = pipeline.predict(
            context, 
            prediction_length=forecast_horizon,
            num_samples=20
        )
        
        # Get median forecast
        forecast_median = np.median(forecast[0].numpy(), axis=0)
        
        return forecast_median, None
    except Exception as e:
        return None, str(e)

@st.cache_data
def run_arima_forecast(data, forecast_horizon, order=(1,1,1)):
    """Run ARIMA forecasting model"""
    try:
        # Ensure data is a pandas Series or numpy array
        if hasattr(data, 'values'):
            data_values = data.values
        else:
            data_values = np.array(data)
        
        model = ARIMA(data_values, order=order)
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=forecast_horizon)
        
        # Convert to numpy array if it's not already
        if hasattr(forecast, 'values'):
            return forecast.values, None
        else:
            return np.array(forecast), None
    except Exception as e:
        return None, str(e)

@st.cache_data
def run_ets_forecast(data, forecast_horizon):
    """Run ETS forecasting model"""
    try:
        # Ensure data is a pandas Series or numpy array
        if hasattr(data, 'values'):
            data_values = data.values
        else:
            data_values = np.array(data)
        
        model = ETSModel(data_values, error='add', trend='add', seasonal='add', seasonal_periods=12)
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=forecast_horizon)
        
        # Convert to numpy array if it's not already
        if hasattr(forecast, 'values'):
            return forecast.values, None
        else:
            return np.array(forecast), None
    except Exception as e:
        return None, str(e)

def create_comparison_plot(historical_data, forecasts, dates, historical_dates):
    """Create comparison plot with all forecasts"""
    # Create a simpler layout with 1 main plot and 3 individual plots
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=('All Models Comparison', 'Chronos Forecast', 'ARIMA Forecast', 
                       'ETS Forecast', 'Historical vs Chronos', 'Historical vs ARIMA'),
        specs=[[{"colspan": 3}, None, None], [{}, {}, {}]],
        vertical_spacing=0.15
    )
    
    # Main comparison plot - row 1, col 1 (spans 3 columns)
    fig.add_trace(
        go.Scatter(
            x=historical_dates,
            y=historical_data,
            mode='lines',
            name='Historical Data',
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    
    colors = ['red', 'green', 'orange']
    model_names = ['Chronos', 'ARIMA', 'ETS']
    
    # Add forecasts to main plot
    for forecast, name, color in zip(forecasts, model_names, colors):
        if forecast is not None:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=forecast,
                    mode='lines',
                    name=f'{name} Forecast',
                    line=dict(color=color, width=2, dash='dash')
                ),
                row=1, col=1
            )
    
    # Add individual forecast plots in row 2
    for i, (forecast, name, color) in enumerate(zip(forecasts, model_names, colors)):
        if forecast is not None:
            col_pos = i + 1  # columns 1, 2, 3 in row 2
            
            # Historical data in subplot (last 30 points for clarity)
            hist_subset = min(30, len(historical_data))
            fig.add_trace(
                go.Scatter(
                    x=historical_dates[-hist_subset:],
                    y=historical_data[-hist_subset:],
                    mode='lines',
                    name='Historical',
                    line=dict(color='blue', width=1),
                    showlegend=False
                ),
                row=2, col=col_pos
            )
            
            # Forecast in subplot
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=forecast,
                    mode='lines',
                    name=name,
                    line=dict(color=color, width=2, dash='dash'),
                    showlegend=False
                ),
                row=2, col=col_pos
            )
    
    fig.update_layout(
        height=800,
        title_text="Time Series Forecasting Comparison",
        showlegend=True
    )
    
    return fig

def create_metrics_comparison(metrics_dict):
    """Create metrics comparison chart"""
    metrics_df = pd.DataFrame(metrics_dict).T
    
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Mean Absolute Error', 'Root Mean Square Error', 'Mean Absolute Percentage Error'),
        specs=[[{}, {}, {}]]
    )
    
    colors = ['red', 'green', 'orange']
    models = list(metrics_dict.keys())
    
    for i, metric in enumerate(['MAE', 'RMSE', 'MAPE']):
        fig.add_trace(
            go.Bar(
                x=models,
                y=[metrics_dict[model][metric] for model in models],
                name=metric,
                marker_color=colors,
                showlegend=False
            ),
            row=1, col=i+1
        )
    
    fig.update_layout(height=400, title_text="Model Performance Metrics Comparison")
    return fig

# Main App
def main():
    st.markdown('<h1 class="main-header">📈 Time Series Forecasting Comparison Portal</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    Compare the performance of **Amazon Chronos** (Foundation Model) against traditional forecasting methods 
    (**ARIMA** and **ETS**) on your financial time series data.
    """)
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Data source selection
        data_source = st.selectbox(
            "Choose Data Source:",
            ["Upload CSV", "Yahoo Finance", "Sample Data"]
        )
        
        if data_source == "Upload CSV":
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
            if uploaded_file:
                df = pd.read_csv(uploaded_file)
                st.write("Data preview:")
                st.dataframe(df.head())
                
                date_col = st.selectbox("Select Date Column:", df.columns)
                value_col = st.selectbox("Select Value Column:", df.columns)
                
        elif data_source == "Yahoo Finance":
            ticker = st.text_input("Enter Stock Ticker:", value="AAPL")
            period = st.selectbox("Select Period:", ["1y", "2y", "5y", "max"])
            
            if st.button("Load Data"):
                with st.spinner("Loading financial data..."):
                    df = load_sample_data(ticker, period)
                    if df is not None:
                        st.session_state['data'] = df
                        st.success(f"Loaded {len(df)} data points for {ticker}")
                        
        else:  # Sample Data
            sample_option = st.selectbox(
                "Select Sample Dataset:",
                ["AAPL", "GOOGL", "MSFT", "TSLA"]
            )
            if st.button("Load Sample Data"):
                with st.spinner("Loading sample data..."):
                    df = load_sample_data(sample_option, "2y")
                    if df is not None:
                        st.session_state['data'] = df
                        st.success(f"Loaded sample data for {sample_option}")
        
        # Forecasting parameters
        st.header("Forecasting Parameters")
        prediction_type = st.selectbox(
            "Prediction Type:",
            ["Price Prediction", "Return Prediction"],
            help="Price: Predict actual stock prices (e.g., $150, $155). Return: Predict percentage changes (e.g., +2%, -1.5%)"
        )
        forecast_horizon = st.slider("Forecast Horizon (days):", 10, 90, 30)
        test_size = st.slider("Test Set Size (%):", 10, 30, 20)
        
        # ARIMA parameters
        st.subheader("ARIMA Parameters")
        arima_p = st.slider("AR order (p):", 0, 5, 1)
        arima_d = st.slider("Differencing (d):", 0, 2, 1)
        arima_q = st.slider("MA order (q):", 0, 5, 1)
    
    # Main content
    if 'data' in st.session_state:
        df = st.session_state['data']
        
        # For Yahoo Finance data, columns are 'Date' and 'Close'
        if 'Date' in df.columns and 'Close' in df.columns:
            date_col, value_col = 'Date', 'Close'
        else:
            # Let user select columns if not obvious
            col1, col2 = st.columns(2)
            with col1:
                date_col = st.selectbox("Select Date Column:", df.columns)
            with col2:
                value_col = st.selectbox("Select Value Column:", df.columns)
        
        # Preprocess data
        df_processed = preprocess_data(df, date_col, value_col)
        
        # Split data
        test_size_points = int(len(df_processed) * test_size / 100)
        train_data = df_processed[:-test_size_points]
        test_data = df_processed[-test_size_points:]
        
        # Display data info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Data Points", len(df_processed))
        with col2:
            st.metric("Training Points", len(train_data))
        with col3:
            st.metric("Test Points", len(test_data))
        
        # Show data plot
        fig_data = px.line(
            df_processed, 
            x=date_col, 
            y=value_col,
            title="Historical Time Series Data"
        )
        
        # Add vertical line for train/test split using shapes instead of add_vline
        try:
            split_date = train_data[date_col].iloc[-1]
            fig_data.add_shape(
                type="line",
                x0=split_date, x1=split_date,
                y0=0, y1=1,
                yref="paper",
                line=dict(color="red", width=2, dash="dash"),
            )
            fig_data.add_annotation(
                x=split_date,
                y=0.95,
                yref="paper",
                text="Train/Test Split",
                showarrow=True,
                arrowhead=2,
                arrowcolor="red"
            )
        except Exception as e:
            # If vertical line fails, just skip it and show the plot without it
            st.warning(f"Could not add train/test split line: {str(e)}")
        
        st.plotly_chart(fig_data, use_container_width=True)
        
        # Run forecasting
        if st.button("🚀 Run Forecasting Comparison", type="primary"):
            
            # Prepare training data based on prediction type
            raw_train_values = train_data[value_col].values
            train_values = prepare_data_for_modeling(raw_train_values, prediction_type)
            
            # Prepare test data for evaluation
            raw_test_values = test_data[value_col].values
            if prediction_type == "Return Prediction":
                # For returns, we need to calculate returns from the combined train+test data
                full_values = df_processed[value_col].values
                full_returns = convert_to_returns(full_values)
                train_returns = full_returns[:len(train_values)]
                test_returns = full_returns[len(train_values):len(train_values)+forecast_horizon]
                actual_target = test_returns
            else:
                actual_target = raw_test_values[:forecast_horizon]
            
            # Create forecast dates
            last_date = pd.to_datetime(df_processed[date_col].iloc[-1])
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=forecast_horizon,
                freq='D'
            )
            
            # Create target dates (actual test period dates)
            target_dates = df_processed[date_col].iloc[len(train_data):len(train_data)+len(actual_target)]
            
            forecasts = {}
            errors = {}
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Run Chronos
            status_text.text("Running Chronos forecast...")
            chronos_forecast, chronos_error = run_chronos_forecast(train_values, forecast_horizon)
            if chronos_error:
                errors['Chronos'] = chronos_error
            else:
                # Convert back to prices if needed
                if prediction_type == "Return Prediction":
                    last_train_price = raw_train_values[-1]
                    chronos_forecast = convert_returns_to_prices(chronos_forecast, last_train_price)
                forecasts['Chronos'] = chronos_forecast
            progress_bar.progress(33)
            
            # Run ARIMA
            status_text.text("Running ARIMA forecast...")
            arima_forecast, arima_error = run_arima_forecast(
                train_values, forecast_horizon, (arima_p, arima_d, arima_q)
            )
            if arima_error:
                errors['ARIMA'] = arima_error
            else:
                # Convert back to prices if needed
                if prediction_type == "Return Prediction":
                    last_train_price = raw_train_values[-1]
                    arima_forecast = convert_returns_to_prices(arima_forecast, last_train_price)
                forecasts['ARIMA'] = arima_forecast
            progress_bar.progress(66)
            
            # Run ETS
            status_text.text("Running ETS forecast...")
            ets_forecast, ets_error = run_ets_forecast(train_values, forecast_horizon)
            if ets_error:
                errors['ETS'] = ets_error
            else:
                # Convert back to prices if needed
                if prediction_type == "Return Prediction":
                    last_train_price = raw_train_values[-1]
                    ets_forecast = convert_returns_to_prices(ets_forecast, last_train_price)
                forecasts['ETS'] = ets_forecast
            progress_bar.progress(100)
            
            status_text.text("Forecasting complete!")
            
            # Display errors if any
            if errors:
                st.error("Some models encountered errors:")
                for model, error in errors.items():
                    st.error(f"{model}: {error}")
            
            # Create comprehensive comparison plot
            if forecasts:
                st.subheader("📊 Comprehensive Forecast Comparison")
                
                forecast_list = [
                    forecasts.get('Chronos'),
                    forecasts.get('ARIMA'),
                    forecasts.get('ETS')
                ]
                
                # For the plot, we need actual target in price terms
                plot_actual_target = raw_test_values[:len(actual_target)] if prediction_type == "Return Prediction" else actual_target
                
                comparison_fig = create_comprehensive_comparison_plot(
                    raw_train_values,  # Always show historical prices
                    plot_actual_target,
                    forecast_list,
                    forecast_dates[:len(actual_target)],  # Match the length of actual target
                    train_data[date_col],
                    target_dates,
                    "Price Prediction"  # Always show prices in the plot
                )
                st.plotly_chart(comparison_fig, use_container_width=True)
                
                # Calculate metrics on test set if available
                if len(actual_target) > 0:
                    st.subheader("📏 Performance Metrics (on Test Set)")
                    
                    metrics_dict = {}
                    
                    for model_name, forecast in forecasts.items():
                        if forecast is not None:
                            # Use the appropriate target for comparison
                            if prediction_type == "Return Prediction":
                                # For returns, compare with actual returns
                                model_forecast = forecast[:len(actual_target)]
                                comparison_target = actual_target
                            else:
                                # For prices, compare with actual prices
                                model_forecast = forecast[:len(actual_target)]
                                comparison_target = actual_target
                            
                            if len(model_forecast) == len(comparison_target):
                                metrics = calculate_metrics(comparison_target, model_forecast)
                                metrics_dict[model_name] = metrics
                    
                    # Display metrics
                    if metrics_dict:
                        # Metrics table
                        metrics_df = pd.DataFrame(metrics_dict).T
                        st.dataframe(metrics_df.round(4), use_container_width=True)
                        
                        # Metrics visualization
                        metrics_fig = create_metrics_comparison(metrics_dict)
                        st.plotly_chart(metrics_fig, use_container_width=True)
                        
                        # Best model
                        best_model = min(metrics_dict.keys(), key=lambda x: metrics_dict[x]['RMSE'])
                        st.success(f"🏆 Best performing model (lowest RMSE): **{best_model}**")
                
                # Forecast summary
                st.subheader("📋 Forecast Summary")
                
                summary_data = []
                for model_name, forecast in forecasts.items():
                    if forecast is not None:
                        summary_data.append({
                            'Model': model_name,
                            'Mean Forecast': np.mean(forecast).round(2),
                            'Forecast Trend': 'Upward' if forecast[-1] > forecast[0] else 'Downward',
                            'Volatility (Std)': np.std(forecast).round(2)
                        })
                
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True)
                
                # Download results
                st.subheader("💾 Download Comprehensive Results")
                
                # Prepare comprehensive download data
                max_length = max(len(raw_train_values), len(actual_target), max(len(f) for f in forecasts.values() if f is not None))
                
                # Create comprehensive dataset
                download_data = pd.DataFrame()
                
                # Historical data
                hist_dates = train_data[date_col].tolist()
                hist_prices = raw_train_values.tolist()
                
                # Extend with NaN for alignment
                while len(hist_dates) < max_length:
                    hist_dates.append(None)
                    hist_prices.append(None)
                    
                download_data['Historical_Date'] = hist_dates[:max_length]
                download_data['Historical_Price'] = hist_prices[:max_length]
                
                # Actual target data
                target_dates_list = target_dates.tolist() if len(target_dates) > 0 else []
                actual_target_list = plot_actual_target.tolist() if plot_actual_target is not None else []
                
                # Extend with NaN for alignment
                while len(target_dates_list) < max_length:
                    target_dates_list.append(None)
                    actual_target_list.append(None)
                    
                download_data['Target_Date'] = target_dates_list[:max_length]
                download_data['Actual_Target'] = actual_target_list[:max_length]
                
                # Forecast data
                forecast_dates_list = forecast_dates.tolist()
                while len(forecast_dates_list) < max_length:
                    forecast_dates_list.append(None)
                    
                download_data['Forecast_Date'] = forecast_dates_list[:max_length]
                
                for model_name, forecast in forecasts.items():
                    if forecast is not None:
                        forecast_list = forecast.tolist()
                        while len(forecast_list) < max_length:
                            forecast_list.append(None)
                        download_data[f'{model_name}_Prediction'] = forecast_list[:max_length]
                
                # Add prediction type information
                download_data['Prediction_Type'] = prediction_type
                
                csv = download_data.to_csv(index=False)
                st.download_button(
                    label="Download Comprehensive Results as CSV",
                    data=csv,
                    file_name=f"comprehensive_forecast_{prediction_type.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
    
    else:
        st.info("👆 Please select and load a dataset from the sidebar to begin forecasting.")
        
        # Show sample data preview
        st.subheader("Sample Data Preview")
        try:
            sample_df = load_sample_data("AAPL", "6mo")
            if sample_df is not None:
                fig_sample = px.line(
                    sample_df, 
                    x='Date', 
                    y='Close',
                    title="Sample: Apple (AAPL) Stock Price - Last 6 Months"
                )
                st.plotly_chart(fig_sample, use_container_width=True)
        except Exception as e:
            st.error(f"Could not load sample data: {str(e)}")

if __name__ == "__main__":
    main()