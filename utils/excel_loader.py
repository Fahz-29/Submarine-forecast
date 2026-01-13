# utils/excel_loader.py
"""
Module สำหรับโหลดข้อมูลจากไฟล์ Excel เดี่ยว
ที่มี 4 sheet: MEASUREMENT_TEPR, MEASUREMENT_STRR, MAX_TEMP_BY_DAY, samui_load
"""

import pandas as pd
from typing import Tuple, Dict, Any

def load_submarine_forecast_data(excel_filepath: str = './dataset/submarine_forecast.xlsx') -> Dict[str, pd.DataFrame]:
    """
    โหลดข้อมูลทั้ง 4 sheet จากไฟล์ Excel
    
    Args:
        excel_filepath: path ไปยังไฟล์ submarine_forecast.xlsx
    
    Returns:
        Dictionary ที่มี keys: 'tepr', 'strr', 'temp', 'load'
        และ values เป็น DataFrame แต่ละ sheet
    """
    try:
        data = {
            'tepr': pd.read_excel(excel_filepath, sheet_name='MEASUREMENT_TEPR'),
            'strr': pd.read_excel(excel_filepath, sheet_name='MEASUREMENT_STRR'),
            'temp': pd.read_excel(excel_filepath, sheet_name='MAX_TEMP_BY_DAY'),
            'load': pd.read_excel(excel_filepath, sheet_name='samui_load')
        }
        
        print(f"✅ โหลดข้อมูลจาก {excel_filepath} สำเร็จ")
        print(f"   - TEPR: {data['tepr'].shape[0]} rows, {data['tepr'].shape[1]} cols")
        print(f"   - STRR: {data['strr'].shape[0]} rows, {data['strr'].shape[1]} cols")
        print(f"   - Temperature: {data['temp'].shape[0]} rows, {data['temp'].shape[1]} cols")
        print(f"   - Load: {data['load'].shape[0]} rows, {data['load'].shape[1]} cols")
        
        return data
    
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ ไม่พบไฟล์ {excel_filepath}")
    except Exception as e:
        raise Exception(f"❌ เกิดข้อผิดพลาดในการอ่านไฟล์: {e}")


def load_from_excel_or_csv(load_file_path: str = None, 
                           temp_file_path: str = None,
                           excel_file_path: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    โหลดข้อมูลจาก Excel หรือ CSV file แยกกัน
    
    Priority: 
        1. ถ้าให้ excel_file_path มา ให้โหลดจาก Excel เลย
        2. ถ้าให้ load_file_path และ temp_file_path มา ให้โหลดจาก CSV
    
    Args:
        load_file_path: path ไปยัง CSV/xlsx load file (เช่น Samui_Load.csv หรือ samui_load sheet)
        temp_file_path: path ไปยัง CSV/xlsx temp file (เช่น MAX_TEMP_BY_DAY.csv)
        excel_file_path: path ไปยัง Excel ที่มี 4 sheet พร้อม
    
    Returns:
        Tuple (df_load, df_temp, df_tepr, df_strr)
    """
    
    if excel_file_path:
        # โหลดจาก Excel
        data = load_submarine_forecast_data(excel_file_path)
        return data['load'], data['temp'], data['tepr'], data['strr']
    
    elif load_file_path and temp_file_path:
        # โหลดจาก CSV แยก
        print(f"โหลดจาก CSV: {load_file_path}, {temp_file_path}")
        df_load = pd.read_csv(load_file_path)
        df_temp = pd.read_csv(temp_file_path)
        
        # TEPR/STRR ไม่มี ให้ None
        return df_load, df_temp, None, None
    
    else:
        raise ValueError("❌ ต้องให้ excel_file_path หรือ (load_file_path, temp_file_path)")
