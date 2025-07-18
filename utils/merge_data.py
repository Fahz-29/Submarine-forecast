import pandas as pd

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
