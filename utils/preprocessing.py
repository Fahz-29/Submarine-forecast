# utils/preprocessing.py
import pandas as pd
import numpy as np
from typing import Tuple

def preprocess_load_data(df_load: pd.DataFrame) -> pd.DataFrame:
    """
    รับ DataFrame load ดิบ แปลง datetime, sort, และ filter outliers
    
    ⚠️ ไม่ทำการ resample/interpolate
    ⚠️ Filter outliers: keep เฉพาะ mw ที่ sensible (0-200 MW)
    """
    df_load = df_load.copy()

    # ล้างชื่อคอลัมน์
    df_load.columns = df_load.columns.str.strip()

    # ตรวจสอบว่ามี datetime column อยู่แล้วหรือต้อง combine
    if 'datetime' in df_load.columns:
        # ถ้ามี datetime column อยู่แล้ว ให้ใช้เลย
        if not pd.api.types.is_datetime64_any_dtype(df_load['datetime']):
            df_load['datetime'] = pd.to_datetime(df_load['datetime'], errors='coerce')
    elif 'date' in df_load.columns and 'time' in df_load.columns:
        # ถ้ามี date และ time แยก ให้ combine
        # เช็คว่า date column เป็น datetime แล้วหรือยัง
        if not pd.api.types.is_datetime64_any_dtype(df_load['date']):
            df_load['date'] = pd.to_datetime(df_load['date'], dayfirst=True, errors='coerce')
        
        # เช็ค time column - ถ้าเป็น string ให้แปลง timedelta
        if df_load['time'].dtype == 'object':
            df_load['time'] = pd.to_timedelta(df_load['time'].astype(str), errors='coerce')
        
        # Combine date + time
        df_load['datetime'] = df_load['date'] + df_load['time']
    elif 'date' in df_load.columns:
        # ถ้ามี date แต่ไม่มี time ใช้ date เลย
        if not pd.api.types.is_datetime64_any_dtype(df_load['date']):
            df_load['date'] = pd.to_datetime(df_load['date'], dayfirst=True, errors='coerce')
        df_load['datetime'] = df_load['date']
    else:
        raise ValueError("❌ ไม่มีคอลัมน์ 'date' หรือ 'datetime' ในไฟล์!")

    # ตรวจสอบ mw column
    if 'mw' not in df_load.columns:
        raise ValueError("❌ ไม่มีคอลัมน์ 'mw' ในไฟล์!")

    # Drop rows ที่ datetime เป็น NaN หรือ mw เป็น NaN
    df_load = df_load[df_load['datetime'].notna() & df_load['mw'].notna()]
    
    if len(df_load) == 0:
        raise ValueError("❌ ไม่มีแถว datetime+mw ที่ valid!")

    # ⚠️ Filter outliers: keep เฉพาะค่า mw ที่ sensible (0-200 MW)
    # ลบค่าติดลบและค่าจำนวนมากเกินไป (ชัดเจนว่า corrupted)
    outlier_count_before = len(df_load)
    df_load = df_load[(df_load['mw'] > 0) & (df_load['mw'] < 200)]
    outlier_count = outlier_count_before - len(df_load)
    
    if outlier_count > 0:
        print(f"⚠️ Removed {outlier_count} outlier rows (mw not in [0, 200] MW)")
    
    if len(df_load) == 0:
        raise ValueError("❌ ไม่มีแถว mw ที่ valid หลังลบ outliers!")

    # ทิ้ง date, time เดิม (keep เฉพาะ datetime + mw)
    df_load = df_load[['datetime', 'mw']].drop_duplicates(subset=['datetime'])
    
    # Sort by datetime
    df_load = df_load.sort_values('datetime')
    
    # Reset index
    df_load = df_load.reset_index(drop=True)

    return df_load


def preprocess_temperature_data(df_temp: pd.DataFrame) -> pd.DataFrame:
    """
    รับ DataFrame temp ดิบ แปลง datetime จาก year/month/day หรือจาก Excel datetime,
    แล้ว sort
    """
    df_temp = df_temp.copy()

    # ลบ space รอบคอลัมน์เผื่อมั่ว
    df_temp.columns = df_temp.columns.str.strip()

    # แปลงเป็น datetime
    if {'year', 'month', 'day'}.issubset(df_temp.columns):
        # หากมี year, month, day ให้รวมกัน
        df_temp['date'] = pd.to_datetime(df_temp[['year', 'month', 'day']])
    elif 'date' in df_temp.columns:
        # หากมี date column อยู่แล้ว ตรวจสอบ type
        if not pd.api.types.is_datetime64_any_dtype(df_temp['date']):
            df_temp['date'] = pd.to_datetime(df_temp['date'])
    else:
        raise ValueError("❌ ไม่มีคอลัมน์ date หรือ year/month/day!")

    # Sort ตามวันที่
    df_temp = df_temp.sort_values('date').reset_index(drop=True)

    return df_temp


def preprocess_measurement_data(df_meas: pd.DataFrame, param_type: str = 'TEPR') -> pd.DataFrame:
    """
    รับ DataFrame measurement (TEPR/STRR) ดิบ
    Aggregate ตาม DISTANCE เป็นค่าเฉลี่ยและ std
    
    Args:
        df_meas: DataFrame ที่มี DISTANCE, FREQ, VALUE
        param_type: 'TEPR' หรือ 'STRR' (สำหรับ label เท่านั้น)
    
    Returns:
        DataFrame ที่ aggregate ตาม distance
    """
    df = df_meas.copy()
    df.columns = df.columns.str.strip().str.upper()  # Normalize to uppercase
    
    # ตรวจสอบคอลัมน์ที่จำเป็น
    required_cols = ['DISTANCE', 'VALUE']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"❌ ไม่มีคอลัมน์ {required_cols} ใน MEASUREMENT data!")
    
    # Aggregate ตาม DISTANCE
    df_agg = df.groupby('DISTANCE')['VALUE'].agg([
        'count', 'mean', 'std', 'min', 'max'
    ]).reset_index()
    
    df_agg.columns = ['distance', f'{param_type}_count', f'{param_type}_mean', 
                      f'{param_type}_std', f'{param_type}_min', f'{param_type}_max']
    
    return df_agg


if __name__ == '__main__':
    # ทดสอบง่าย ๆ
    df_load = pd.DataFrame({
        'date': ['2024-03-01', '2024-03-01', '2024-03-01', '2024-03-02'],
        'time': ['00:00', '00:15', '01:00', '00:00'],
        'mw': [10, 12, 15, 11]
    })
    print(preprocess_load_data(df_load).head(10))

    df_temp = pd.DataFrame({
        'year': [2024, 2024, 2024],
        'month': [3, 3, 3],
        'day': [1, 2, 3],
        'MaxTemp': [19.0, 18.5, 19.5]
    })
    print(preprocess_temperature_data(df_temp))
