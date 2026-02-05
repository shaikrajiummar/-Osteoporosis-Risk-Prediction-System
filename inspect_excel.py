import pandas as pd
import os

file_path = r"c:\Users\shiak\Desktop\osteoporosis risk prediction\Osteoporosis Knee X-ray\Osteoporosis Knee X-ray\patient details.xlsx"

try:
    df = pd.read_excel(file_path)
    print(df.head())
    print(df.columns)
    print(f"Shape: {df.shape}")
except Exception as e:
    print(f"Error: {e}")
