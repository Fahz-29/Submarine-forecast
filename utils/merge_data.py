import pandas as pd
import numpy as np

def aggregate_daily_max(df_load_15min: pd.DataFrame) -> pd.DataFrame:
    """
    จากข้อมูลโหลด 15 นาที หาค่าสูงสุดต่อวัน และค่าเฉลี่ย
    """
    df = df_load_15min.copy()

    # datetime ต้องเป็น datetime64 ก่อน
    if not pd.api.types.is_datetime64_any_dtype(df['datetime']):
        df['datetime'] = pd.to_datetime(df['datetime'])

    df['date'] = df['datetime'].dt.date  # datetime.date type
    df_daily = df.groupby('date')['mw'].agg(['max', 'mean']).reset_index()
    df_daily = df_daily.rename(columns={'max': 'mw_max', 'mean': 'mw_mean'})
    
    # คำนวณ 80% ของโหลดสูงสุด (เป็นระดับทฤษฏี ปัจจุบัน)
    df_daily['mw_theoretical_80pct'] = df_daily['mw_max'] * 0.8
    
    return df_daily


def merge_load_temp(df_daily_load: pd.DataFrame, df_temp: pd.DataFrame) -> pd.DataFrame:
    """
    รวม daily load กับอุณหภูมิ โดยใช้ 'date' เป็น key
    """
    df_temp = df_temp.copy()

    # สร้าง date ถ้ายังไม่มี
    if 'date' not in df_temp.columns:
        if {'year', 'month', 'day'}.issubset(df_temp.columns):
            df_temp['date'] = pd.to_datetime(df_temp[['year', 'month', 'day']]).dt.date
        else:
            raise ValueError("❌ df_temp ไม่มีคอลัมน์ 'date' หรือ [year, month, day]")

    # ตรวจสอบชนิดข้อมูล date ให้เหมือนกันทั้งสองฝั่ง
    if df_daily_load['date'].dtype != df_temp['date'].dtype:
        df_temp['date'] = pd.to_datetime(df_temp['date']).dt.date
        df_daily_load['date'] = pd.to_datetime(df_daily_load['date']).dt.date

    # Merge
    df_merged = pd.merge(df_daily_load, df_temp[['date', 'MaxTemp', 'FIBER_TEMPERATURE']], 
                        on='date', how='inner')
    return df_merged


def merge_with_measurements(df_merged: pd.DataFrame, 
                           df_tepr: pd.DataFrame, 
                           df_strr: pd.DataFrame) -> pd.DataFrame:
    """
    เพิ่ม cable health indicators จาก MEASUREMENT data
    
    ⚠️ IMPORTANT: TEPR/STRR ไม่ใช่ load data!
    - TEPR VALUE: -300 ถึง +300 (Temperature/Power parameter ตามระยะทาง)
    - STRR VALUE: -5700 ถึง +5700 (Strain/Stress parameter ตามระยะทาง)
    
    ควร aggregate เป็นสถิติเพื่อใช้เป็น "cable health features" เท่านั้น
    ไม่ควร merge VALUE โดยตรงกับ load!
    """
    df_result = df_merged.copy()
    
    # Aggregate TEPR data - เอาเฉพาะ statistics (mean, std, min, max)
    if df_tepr is not None and len(df_tepr) > 0:
        # df_tepr มา aggregated แล้ว ให้ใช้ TEPR_mean, TEPR_std โดยตรง
        if 'TEPR_mean' in df_tepr.columns:
            # Already aggregated
            tepr_mean = df_tepr['TEPR_mean'].mean()
            tepr_std = df_tepr['TEPR_std'].mean()
            tepr_min = df_tepr['TEPR_min'].min()
            tepr_max = df_tepr['TEPR_max'].max()
        elif 'VALUE' in df_tepr.columns:
            # Raw data - aggregate
            tepr_mean = df_tepr['VALUE'].mean()
            tepr_std = df_tepr['VALUE'].std()
            tepr_min = df_tepr['VALUE'].min()
            tepr_max = df_tepr['VALUE'].max()
        else:
            print("⚠️  TEPR data format not recognized")
            return df_result
        
        df_result['tepr_mean'] = tepr_mean
        df_result['tepr_std'] = tepr_std
        df_result['tepr_min'] = tepr_min
        df_result['tepr_max'] = tepr_max
        
        print(f"✅ TEPR statistics: mean={tepr_mean:.2f}, std={tepr_std:.2f}, range=[{tepr_min:.2f}, {tepr_max:.2f}]")
    
    # Aggregate STRR data - เอาเฉพาะ statistics (mean, std, min, max)
    if df_strr is not None and len(df_strr) > 0:
        # df_strr มา aggregated แล้ว ให้ใช้ STRR_mean, STRR_std โดยตรง
        if 'STRR_mean' in df_strr.columns:
            # Already aggregated
            strr_mean = df_strr['STRR_mean'].mean()
            strr_std = df_strr['STRR_std'].mean()
            strr_min = df_strr['STRR_min'].min()
            strr_max = df_strr['STRR_max'].max()
        elif 'VALUE' in df_strr.columns:
            # Raw data - aggregate
            strr_mean = df_strr['VALUE'].mean()
            strr_std = df_strr['VALUE'].std()
            strr_min = df_strr['VALUE'].min()
            strr_max = df_strr['VALUE'].max()
        else:
            print("⚠️  STRR data format not recognized")
            return df_result
        
        df_result['strr_mean'] = strr_mean
        df_result['strr_std'] = strr_std
        df_result['strr_min'] = strr_min
        df_result['strr_max'] = strr_max
        
        print(f"✅ STRR statistics: mean={strr_mean:.2f}, std={strr_std:.2f}, range=[{strr_min:.2f}, {strr_max:.2f}]")
    
    return df_result


def calculate_capacity_analysis(df_merged: pd.DataFrame) -> pd.DataFrame:
    """
    คำนวณวิเคราะห์ capacity จริง เทียบกับ 80% ทฤษฏี
    
    เป้าหมาย: หาว่าโหลดจริงที่ปล่อยอยู่ คิดเป็นกี่ % ของ max capacity
    และหา margin ที่เป็นไปได้
    
    Args:
        df_merged: DataFrame ที่มีข้อมูล load, temp, measurement
    
    Returns:
        DataFrame พร้อมข้อมูล capacity analysis
    """
    df = df_merged.copy()
    
    # คำนวณ percentage ของ load เทียบกับ 80%
    df['load_pct_of_80'] = (df['mw_max'] / df['mw_theoretical_80pct'] * 100).round(2)
    
    # คำนวณ theoretical capacity สูงสุด (80% = X, ดังนั้น 100% = X/0.8)
    df['mw_theoretical_100pct'] = df['mw_theoretical_80pct'] / 0.8
    
    # คำนวณ margin ที่สามารถปล่อยเพิ่ม
    df['mw_available_margin'] = df['mw_theoretical_100pct'] - df['mw_max']
    
    # คำนวณ margin percentage
    df['margin_pct'] = (df['mw_available_margin'] / df['mw_max'] * 100).round(2)
    
    # Thermal margin (เทียบกับ fiber temperature)
    df['temp_margin_available'] = 30.0 - df['MaxTemp']  # Fiber temp คงที่ 30°C
    
    return df
