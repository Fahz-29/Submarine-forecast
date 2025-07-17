# models/regression.py

import pandas as pd
import numpy as np
from typing import Literal
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

RegressionModelType = Literal['linear', 'xgb', 'mlp']

class LoadLimitRegressor:
    def __init__(self, model_type: RegressionModelType = 'xgb'):
        self.model_type = model_type
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.model = None

    def fit(self, df: pd.DataFrame, temp_col: str = 'MaxTemp', load_col: str = 'mw_max'):
        """
        เทรน regression model เพื่อหา relationship ระหว่างอุณหภูมิ ➜ โหลดสูงสุด
        """
        X = df[[temp_col]].values
        y = df[[load_col]].values

        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)

        if self.model_type == 'linear':
            self.model = LinearRegression()
        elif self.model_type == 'xgb':
            self.model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3)
        elif self.model_type == 'mlp':
            self.model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.model.fit(X_scaled, y_scaled.ravel())

    def predict(self, max_temp_values: np.ndarray) -> np.ndarray:
        """
        พยากรณ์โหลดสูงสุดที่เป็นไปได้ จากค่าความร้อน
        """
        X_scaled = self.scaler_X.transform(max_temp_values.reshape(-1, 1))
        y_scaled = self.model.predict(X_scaled).reshape(-1, 1)
        y = self.scaler_y.inverse_transform(y_scaled)
        return y.flatten()

    def evaluate(self, df: pd.DataFrame, temp_col: str = 'MaxTemp', load_col: str = 'mw_max') -> dict:
        """
        ประเมินผลโมเดล regression
        """
        y_true = df[load_col].values
        y_pred = self.predict(df[temp_col].values)

        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred)
        }
