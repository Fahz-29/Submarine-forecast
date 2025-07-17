# utils/simulate.py

import pandas as pd
import numpy as np
from models.regression import LoadLimitRegressor

def simulate_temperature_change(df: pd.DataFrame, delta_temp: float) -> pd.DataFrame:
    """
    จำลองสถานการณ์เพิ่ม/ลด MaxTemp ทีละ delta_temp
    แบบ simple linear approximation
    """
    df_sim = df.copy()
    df_sim['MaxTemp_simulated'] = df_sim['MaxTemp'] + delta_temp

    a, b = np.polyfit(df_sim['MaxTemp'], df_sim['mw_max'], 1)
    df_sim['Load_simulated'] = a * df_sim['MaxTemp_simulated'] + b

    return df_sim

def simulate_with_model(df: pd.DataFrame, delta_temp: float, model: LoadLimitRegressor) -> pd.DataFrame:
    """
    จำลองสถานการณ์ โดยใช้ regression model ที่ฝึกมาแล้ว
    """
    df_sim = df.copy()
    df_sim['MaxTemp_simulated'] = df_sim['MaxTemp'] + delta_temp
    df_sim['Load_simulated'] = model.predict(df_sim['MaxTemp_simulated'].values)

    return df_sim
