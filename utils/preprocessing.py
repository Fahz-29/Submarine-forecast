# utils/preprocessing.py
import pandas as pd

def preprocess_load_data(df_load: pd.DataFrame) -> pd.DataFrame:
    """
    รับ DataFrame load ดิบ แปลง datetime จาก 'd/m/yyyy', sort, resample 15 นาที เติม missing
    """
    df_load = df_load.copy()

    # ล้างชื่อคอลัมน์
    df_load.columns = df_load.columns.str.strip()

    # รวม date + time เป็น datetime — ฟอร์แมต d/m/yyyy รองรับด้วย dayfirst=True
    datetime_str = df_load['date'].astype(str) + ' ' + df_load['time'].astype(str)
    df_load['datetime'] = pd.to_datetime(datetime_str, dayfirst=True, errors='coerce')

    # เช็คพวก parse ไม่ได้
    if df_load['datetime'].isna().any():
        raise ValueError("❌ บางแถวแปลง datetime ไม่ได้ — ตรวจ format 'date' กับ 'time' ให้ชัวร์ว่าเป็น d/m/yyyy!")

    # ทิ้ง date, time เดิม
    df_load = df_load.drop(columns=['date', 'time'])

    # Sort & set index
    df_load = df_load.sort_values('datetime').set_index('datetime')

    # เตรียมช่วงเวลา 15 นาที
    start = df_load.index.min().floor('D')
    end = df_load.index.max().ceil('D')
    full_idx = pd.date_range(start=start, end=end, freq='15T')

    # Reindex + fill
    df_load = df_load.reindex(full_idx)
    df_load['mw'] = df_load['mw'].interpolate(method='time').fillna(method='ffill').fillna(method='bfill')

    # Reset index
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
