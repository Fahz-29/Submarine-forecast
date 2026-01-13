# models/forecast.py

import pandas as pd
import numpy as np
from typing import Literal, Tuple
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

ForecastModelType = Literal['linear', 'arima', 'prophet', 'exponential_smoothing']

class TimeSeriesForecaster:
    """
    Time Series Forecaster using lightweight models (no PyTorch dependency conflicts)
    """
    def __init__(self, model_type: ForecastModelType = 'linear', horizon: int = 7):
        self.model_type = model_type
        self.horizon = horizon
        self.scaler = MinMaxScaler()
        self.model = None
        self.ts_data = None
        self.value_col = None

    def fit(self, df: pd.DataFrame, value_col: str = 'mw_max'):
        """
        Train forecast model
        
        Models:
        - 'linear': Simple linear trend (fastest, stable)
        - 'arima': ARIMA model (good for patterns)
        - 'prophet': Facebook Prophet (robust, handles seasonality)
        - 'exponential_smoothing': ExponentialSmoothing (simple, fast)
        """
        self.ts_data = df[value_col].values.astype(np.float32)
        self.value_col = value_col
        
        if self.model_type == 'linear':
            # Linear regression on time index
            X = np.arange(len(self.ts_data)).reshape(-1, 1)
            y = self.ts_data
            self.model = LinearRegression()
            self.model.fit(X, y)
            
        elif self.model_type == 'arima':
            from statsmodels.tsa.arima.model import ARIMA
            # Auto ARIMA using simple order (p=7, d=1, q=0)
            self.model = ARIMA(self.ts_data, order=(7, 1, 0))
            self.model = self.model.fit()
            
        elif self.model_type == 'prophet':
            from prophet import Prophet
            # Prepare Prophet-compatible dataframe
            prophet_df = pd.DataFrame({
                'ds': df.index if isinstance(df.index, pd.DatetimeIndex) else pd.date_range(start='2024-01-01', periods=len(df)),
                'y': self.ts_data
            })
            self.model = Prophet(yearly_seasonality=True, daily_seasonality=False)
            self.model.fit(prophet_df)
            
        elif self.model_type == 'exponential_smoothing':
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            # Simple exponential smoothing
            self.model = ExponentialSmoothing(self.ts_data, trend='add', seasonal=None)
            self.model = self.model.fit(optimized=True)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def predict(self, future_steps: int = None) -> np.ndarray:
        """
        Generate forecast for future_steps
        """
        if future_steps is None:
            future_steps = self.horizon
            
        if self.model_type == 'linear':
            # Simple linear extrapolation
            X = np.arange(len(self.ts_data)).reshape(-1, 1)
            X_future = np.arange(len(self.ts_data), len(self.ts_data) + future_steps).reshape(-1, 1)
            pred = self.model.predict(X_future)
            # Ensure positive values (load can't be negative)
            pred = np.maximum(pred, 0)
            return pred
            
        elif self.model_type == 'arima':
            forecast = self.model.forecast(steps=future_steps)
            pred = forecast.values if hasattr(forecast, 'values') else forecast
            return np.maximum(pred, 0)
            
        elif self.model_type == 'prophet':
            future = self.model.make_future_dataframe(periods=future_steps)
            forecast = self.model.predict(future)
            pred = forecast['yhat'][-future_steps:].values
            return np.maximum(pred, 0)
            
        elif self.model_type == 'exponential_smoothing':
            forecast = self.model.forecast(steps=future_steps)
            pred = forecast.values if hasattr(forecast, 'values') else forecast
            return np.maximum(pred, 0)
        else:
            raise ValueError("Model not trained")

    def get_confidence_interval(self, future_steps: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get 95% confidence interval for forecast
        """
        if future_steps is None:
            future_steps = self.horizon
            
        forecast = self.predict(future_steps)
        
        if self.model_type == 'arima':
            # Get prediction intervals from ARIMA
            forecast_result = self.model.get_forecast(steps=future_steps)
            conf_int = forecast_result.conf_int(alpha=0.05)
            lower = conf_int.iloc[:, 0].values
            upper = conf_int.iloc[:, 1].values
            return lower, upper
            
        elif self.model_type == 'prophet':
            future = self.model.make_future_dataframe(periods=future_steps)
            forecast_result = self.model.predict(future)
            lower = forecast_result['yhat_lower'][-future_steps:].values
            upper = forecast_result['yhat_upper'][-future_steps:].values
            return lower, upper
            
        else:
            # Simple confidence interval based on historical std
            std = np.std(self.ts_data)
            margin = 1.96 * std  # 95% CI
            return (forecast - margin, forecast + margin)

