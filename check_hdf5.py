import pandas as pd
from pathlib import Path
df = pd.read_csv(r'W:\Projects\Grad Project\weekly_preprocessed\plegma\combined_AC_plegma_weekly.csv')
print('Shape:', df.shape)
print('Houses:', sorted(df['house_id'].unique()))
print('Weeks per house:')
print(df.groupby('house_id')['iso_week'].count())