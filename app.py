# app.py
import gradio as gr
import pandas as pd
from fastapi import FastAPI
from gradio.routes import mount_gradio_app
import uvicorn
import os
import numpy as np

from utils.preprocessing import preprocess_load_data, preprocess_temperature_data
from utils.merge_data import aggregate_daily_max, merge_load_temp
from models.forecast import TimeSeriesForecaster
from models.regression import LoadLimitRegressor
from utils.simulate import simulate_with_model

# --- FastAPI app ---
app = FastAPI()

# --- Globals ---
df_merged = None  # เก็บข้อมูล merge เอาไว้
forecast_model = None
reg_model = None

# --- Model option lists ---
forecast_models = ['PatchTST', 'LSTM', 'BiLSTM', 'GRU', 'RNN', 'ARIMA', 'Prophet']
regression_models = ['linear', 'xgb', 'mlp']

def forecast_ui(load_file, temp_file, 
                forecast_model_type, regression_model_type,
                forecast_horizon, delta_temp):
    global df_merged, forecast_model, reg_model

    # 1. อ่านไฟล์
    df_load_raw = pd.read_csv(load_file.name)
    df_temp_raw = pd.read_csv(temp_file.name)

    # 2. preprocess
    df_load = preprocess_load_data(df_load_raw)
    df_temp = preprocess_temperature_data(df_temp_raw)
    
    print("df_load:", df_load)
    print("df_temp:", df_temp)

    # 3. aggregate และ merge
    df_daily = aggregate_daily_max(df_load)              # ✅ ต้องสรุป daily ก่อน
    df_merged = merge_load_temp(df_daily, df_temp)       # ✅ ถึงจะ merge ได้

    # 4. สร้างและ train forecasting model (forecast max load)
    forecast_model = TimeSeriesForecaster(model_type=forecast_model_type, horizon=forecast_horizon)
    forecast_model.fit(df_merged, value_col='mw_max')
    forecast_pred = forecast_model.predict(future_steps=forecast_horizon)

    # 5. train regression model (max temp -> max load limit)
    reg_model = LoadLimitRegressor(model_type=regression_model_type)
    reg_model.fit(df_merged, temp_col='MaxTemp', load_col='mw_max')

    # 6. simulate load limit with delta_temp
    df_simulated = simulate_with_model(df_merged, delta_temp=delta_temp, model=reg_model)

    # 7. เตรียมผลลัพธ์สำหรับแสดง
    # forecast results dataframe
    last_date = df_merged['date'].max() if 'date' in df_merged.columns else pd.to_datetime('today')
    forecast_df = pd.DataFrame({
        'Step': np.arange(1, forecast_horizon + 1),
        'Forecast Load MW': forecast_pred
    })

    # simulation dataframe (limit model)
    # แสดงแค่ columns สำคัญ
    sim_df_show = df_simulated[['MaxTemp', 'mw_max', 'MaxTemp_simulated', 'Load_simulated']]

    return forecast_df, sim_df_show

# --- Gradio UI ---
demo = gr.Interface(
    fn=forecast_ui,
    inputs=[
        gr.File(label="📥 Load File (MW) CSV"),
        gr.File(label="🌡️ Temperature File (MaxTemp) CSV"),
        gr.Dropdown(choices=forecast_models, label="Forecast Model", value='PatchTST'),
        gr.Dropdown(choices=regression_models, label="Regression Model", value='xgb'),
        gr.Slider(minimum=1, maximum=30, step=1, label="Forecast Horizon (days)", value=7),
        gr.Slider(minimum=-5.0, maximum=5.0, step=0.5, label="ΔTemp (°C)", value=1.0)
    ],
    outputs=[
        gr.Dataframe(label="📈 Forecast Load MW"),
        gr.Dataframe(label="📊 Simulated Load Limit")
    ],
    title="Submarine Load Forecast & Safety Margin Simulation",
    description="Upload load and temperature CSV data, choose forecasting and regression models, set forecast horizon, and simulate temperature impact on load limit."
)

demo.launch(
    server_name=os.getenv("SERVER_NAME", "0.0.0.0"),
    server_port=int(os.getenv("PORT", 7860)),
)