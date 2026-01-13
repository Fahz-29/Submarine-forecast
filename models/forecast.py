# models/forecasting.py

import pandas as pd
import numpy as np
from tsai.all import *
from typing import Literal, Tuple
from sklearn.preprocessing import MinMaxScaler

ForecastModelType = Literal['PatchTST', 'LSTM', 'BiLSTM', 'GRU', 'RNN', 'ARIMA', 'Prophet']

class TimeSeriesForecaster:
    def __init__(self, model_type: ForecastModelType = 'PatchTST', horizon: int = 7):
        self.model_type = model_type
        self.horizon = horizon
        self.scaler = MinMaxScaler()
        self.model = None
        self.dls = None
        self.X_cols = None

    def preprocess(self, df: pd.DataFrame, value_col: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        รับ dataframe และคอลัมน์เป้าหมาย แล้วแปลงให้เป็น (X, y) สำหรับ tsai
        """
        df = df.copy()
        df[value_col] = self.scaler.fit_transform(df[[value_col]])
        ts = df[value_col].values.astype(np.float32)
        X, y = SlidingWindow(window_len=self.horizon, horizon=self.horizon)(ts)
        return X, y

    def fit(self, df: pd.DataFrame, value_col: str):
        """
        เทรนโมเดลตาม model_type ที่เลือก
        """
        if self.model_type in ['PatchTST', 'LSTM', 'BiLSTM', 'GRU', 'RNN']:
            X, y = self.preprocess(df, value_col)
            splits = get_splits(y, valid_size=0.2, shuffle=False)
            self.dls = get_ts_dls(X, y, bs=32, splits=splits)
            if self.model_type == 'PatchTST':
                self.model = PatchTST(self.dls.vars, self.dls.len, self.dls.c)
            elif self.model_type == 'LSTM':
                self.model = LSTM(self.dls.vars, self.dls.len, self.dls.c)
            elif self.model_type == 'BiLSTM':
                self.model = LSTM(self.dls.vars, self.dls.len, self.dls.c, bidirectional=True)
            elif self.model_type == 'GRU':
                self.model = GRU(self.dls.vars, self.dls.len, self.dls.c)
            elif self.model_type == 'RNN':
                self.model = RNN(self.dls.vars, self.dls.len, self.dls.c)
            learn = Learner(self.dls, self.model, loss_func=MSELossFlat(), metrics=[mae, rmse])
            learn.fit_one_cycle(20, 1e-3)
            self.learn = learn
        elif self.model_type == 'ARIMA':
            from statsmodels.tsa.arima.model import ARIMA
            self.model = ARIMA(df[value_col], order=(7, 1, 0)).fit()
        elif self.model_type == 'Prophet':
            from prophet import Prophet
            prophet_df = df[['datetime', value_col]].rename(columns={'datetime': 'ds', value_col: 'y'})
            self.model = Prophet()
            self.model.fit(prophet_df)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def predict(self, future_steps: int = None) -> np.ndarray:
        """
        พยากรณ์ค่าข้างหน้า future_steps (หรือ horizon)
        """
        if future_steps is None:
            future_steps = self.horizon

        if self.model_type in ['PatchTST', 'LSTM', 'BiLSTM', 'GRU', 'RNN']:
            device = next(self.learn.model.parameters()).device  # 👈 เอา device ที่โมเดลอยู่
            x_last = torch.tensor(self.dls.items[-1][None, :]).to(device)  # 👈 ย้าย input ไป device เดียวกัน
            pred = self.learn.model(x_last).detach().cpu().numpy().flatten()
            pred = self.scaler.inverse_transform(pred.reshape(-1, 1)).flatten()
            return pred[:future_steps]
        elif self.model_type == 'ARIMA':
            forecast = self.model.forecast(steps=future_steps)
            return forecast.values if hasattr(forecast, 'values') else forecast
        elif self.model_type == 'Prophet':
            future = self.model.make_future_dataframe(periods=future_steps)
            forecast = self.model.predict(future)
            return forecast['yhat'][-future_steps:].values
        else:
            raise ValueError("Model not trained or unsupported type")
