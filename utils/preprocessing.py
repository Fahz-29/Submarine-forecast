# utils/preprocessing.py
import pandas as pd

def preprocess_load_data(df_load: pd.DataFrame) -> pd.DataFrame:
    """
    รับ DataFrame load ดิบ แปลง datetime, sort, resample 15 นาที เติม missing
    """
    df_load = df_load.copy()

    # ลบ space รอบคอลัมน์เผื่อมีมั่ว
    df_load.columns = df_load.columns.str.strip()

    # รวม date + time เป็น datetime พร้อม dayfirst=True (วัน/เดือน/ปี)
    df_load['datetime'] = pd.to_datetime(df_load['date'].astype(str) + ' ' + df_load['time'].astype(str), dayfirst=True)

    # Drop คอลัมน์เดิม
    df_load = df_load.drop(columns=['date', 'time'])

    # Sort และตั้ง index เป็น datetime
    df_load = df_load.sort_values('datetime').set_index('datetime')

    # สร้าง full range datetime ทุก 15 นาที ตั้งแต่วันแรกถึงวันสุดท้าย
    start = df_load.index.min().normalize()
    end = df_load.index.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(minutes=15)
    full_idx = pd.date_range(start=start, end=end, freq='15T')

    # Reindex เติมช่วงเวลาทั้งหมด
    df_load = df_load.reindex(full_idx)

    # เติม missing ด้วย linear interpolation แล้ว forward fill / back fill อีกที
    df_load['mw'] = df_load['mw'].interpolate(method='time').fillna(method='ffill').fillna(method='bfill')

    # Reset index กลับเป็นคอลัมน์ datetime
    df_load = df_load.reset_index().rename(columns={'index': 'datetime'})

    return df_load


def preprocess_temperature_data(df_temp: pd.DataFrame) -> pd.DataFrame:
    """
    รับ DataFrame temp ดิบที่มี year, month, day, MaxTemp
    รวม 3 คอลัมน์ปีเดือนวันเป็น datetime แล้ว sort
    """
    df_temp = df_temp.copy()

    # ลบ space รอบคอลัมน์เผื่อมั่ว
    df_temp.columns = df_temp.columns.str.strip()

    # แปลงเป็น datetime
    df_temp['date'] = pd.to_datetime(df_temp[['year', 'month', 'day']])

    # Sort ตามวันที่
    df_temp = df_temp.sort_values('date').reset_index(drop=True)

    return df_temp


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
