import pandas as pd
from pathlib import Path

checks = [
    ('DEDDIAG',   'deddiag_preprocessed/combined_FRIDGE_deddiag.csv',   'Germany'),
    ('ENERTALK',  'enertalk_preprocessed/combined_FRIDGE_enertalk.csv', 'South Korea'),
    ('UKDALE',    'ukdale_preprocessed/combined_FRIDGE_ukdale.csv',      'UK'),
    ('PLEGMA',    'preprocessed_data/combined_FRIDGE.csv',               'Greece'),
]

for name, path, country in checks:
    try:
        df = pd.read_csv(path)
        stats = df.groupby('month')[['ext_temp_mean','int_temp_mean']].mean().round(1)
        print(f'\n{name} ({country}):')
        print(stats.to_string())
    except Exception as e:
        print(f'{name}: {e}')
