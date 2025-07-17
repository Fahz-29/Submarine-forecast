# utils/merge_data.py
import pandas as pd

def aggregate_daily_max(df_load_15min: pd.DataFrame) -> pd.DataFrame:
    """
    จากข้อมูลที่ resample มาแล้ว (ทุก 15 นาที) รวมให้เหลือแค่ daily max load
    """
    df = df_load_15min.copy()
    df['date'] = df['datetime'].dt.date  # เป็น datetime.date ไม่เอาเวลา
    df_daily = df.groupby('date')['mw'].agg(['max', 'mean']).reset_index()
    df_daily = df_daily.rename(columns={'max': 'mw_max', 'mean': 'mw_mean'})
    return df_daily

def merge_load_temp(df_daily_load: pd.DataFrame, df_temp: pd.DataFrame) -> pd.DataFrame:
    """
    รวมข้อมูล Load (daily) กับ Temperature (daily) โดยใช้ date เป็น key
    df_temp ต้องมีคอลัมน์ 'date' ที่เป็น datetime64[ns] หรือ datetime.date
    """
    df_temp = df_temp.copy()
    # ถ้าไม่มี 'date' คอลัมน์ ให้สร้างจาก year,month,day
    if 'date' not in df_temp.columns:
        df_temp['date'] = pd.to_datetime(df_temp[['year', 'month', 'day']]).dt.date

    # มึงอย่าไปแปลงเป็น datetime แล้วเอาเวลาออกอีกที ให้มันมี datatype เดียวกันระหว่าง 2 df นี่แหละดีที่สุด

    df_merged = pd.merge(df_daily_load, df_temp[['date', 'MaxTemp']], on='date', how='inner')
    return df_merged

# ตัวอย่างใช้
if __name__ == '__main__':
    load_fp = 'load_15min.csv'
    temp_fp = 'temp.csv'

    df_load_15min = pd.read_csv(load_fp, parse_dates=['datetime'])
    df_temp = pd.read_csv(temp_fp)

    df_daily = aggregate_daily_max(df_load_15min)
    df_merged = merge_load_temp(df_daily, df_temp)

    print(df_merged.head())
