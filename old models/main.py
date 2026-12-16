import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # Hide INFO and WARNING logs

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================================================================
# GPU / CUDA SETUP (uses GPU if available)
# =============================================================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU detected: {len(gpus)} device(s) - CUDA enabled")
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ No GPU found - running on CPU")

# =============================================================================
# CONFIG - Plegma House 1 (single house, full features from all provided data)
# =============================================================================
BASE_PATH = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean"                                      # CleanDataset in project root
HOUSE_ID = "01"
DATA_PATH = os.path.join(BASE_PATH, "Clean_Dataset", f"House_{HOUSE_ID}")

ELECTRIC_PATH = os.path.join(DATA_PATH, "Electric_data")
ENV_PATH = os.path.join(DATA_PATH, "Environmental_data")

POWER_THRESHOLD_W = 10                               # fallback
SEQUENCE_LENGTH = 24
TRAIN_RATIO = 0.80
BATCH_SIZE = 128
MAX_EPOCHS = 100
LSTM_UNITS = 128
DROPOUT_RATE = 0.25
LEARNING_RATE = 8e-4

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =============================================================================
# SOCIO / BUILDING / TIME-OF-USE FEATURES (hard-coded from Excel)
# =============================================================================
SOCIO_FEATURES = {
    'age': 27,
    'has_dog': 1,
    'is_renter': 1,
    'rooms': 3,
    'built_1950_1970': 1,
    'ac_present': 1,
    'boiler_electric': 1,
    'weekday_ac_morning': 0,
    'weekday_ac_evening': 1,
    'weekend_ac_evening': 1,
    'washing_weekend': 1,
    'fridge_always_on': 1
}

# =============================================================================
# 1. LOAD ELECTRIC + METADATA + ENVIRONMENTAL
# =============================================================================
def load_all_data():
    # Electric
    csv_files = [f for f in os.listdir(ELECTRIC_PATH) if f.endswith('.csv') and 'metadata' not in f.lower()]
    csv_files.sort()
    electric_list = []
    for f in csv_files:
        df = pd.read_csv(os.path.join(ELECTRIC_PATH, f))
        df = df.rename(columns={
            'timestamp': 'Time',
            'P_agg': 'Aggregate',
            'ac_1': 'ac_1', 'ac_2': 'ac_2',
            'boiler': 'boiler', 'fridge': 'fridge',
            'washing_machine': 'washing_machine',
            'issues': 'Issues'
        })
        df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
        df = df.set_index('Time').sort_index()
        electric_list.append(df)
    electric = pd.concat(electric_list)
    electric = electric[~electric.index.duplicated(keep='first')]
    electric = electric[electric['Issues'] == 0]          # clean rows

    # Metadata (thresholds)
    meta_file = [f for f in os.listdir(ELECTRIC_PATH) if 'metadata' in f.lower()][0]
    meta = pd.read_csv(os.path.join(ELECTRIC_PATH, meta_file))
    meta = meta.set_index('appliance')
    fridge_thresh = meta.loc['fridge', 'threshold'] if 'fridge' in meta.index else POWER_THRESHOLD_W
    washer_thresh = meta.loc['washing_machine', 'threshold'] if 'washing_machine' in meta.index else POWER_THRESHOLD_W

    # Environmental
    env_files = [f for f in os.listdir(ENV_PATH) if f.endswith('.csv')]
    env_files.sort()
    env_list = []
    for f in env_files:
        df = pd.read_csv(os.path.join(ENV_PATH, f))
        df['Time'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.set_index('Time')
        env_list.append(df)
    env = pd.concat(env_list)
    env = env[~env.index.duplicated(keep='first')]

    # Merge
    data = electric.join(env, how='left')
    data[['internal_temperature','internal_humidity',
          'external_temparature','external_humidity']] = \
        data[['internal_temperature','internal_humidity',
              'external_temparature','external_humidity']].ffill(limit=9)

    # Appliance active flags using metadata thresholds
    data['fridge_active'] = (data['fridge'] >= fridge_thresh).astype(float)
    data['washing_active'] = (data['washing_machine'] >= washer_thresh).astype(float)

    print(f"✅ Loaded: Electric {electric.shape} | Env {env.shape} | Merged {data.shape}")
    return data, fridge_thresh, washer_thresh

# =============================================================================
# 2. RESAMPLE TO HOURLY + ADD ALL FEATURES
# =============================================================================
def create_hourly_dataset():
    data, _, _ = load_all_data()
    
    hourly = pd.DataFrame(index=data.resample('H').first().index)
    
    # Target: minutes ON per hour
    hourly['fridge_min'] = (data['fridge_active'] * (10/60)).resample('H').sum().clip(upper=60)
    hourly['washing_min'] = (data['washing_active'] * (10/60)).resample('H').sum().clip(upper=60)
    
    # Environmental (hourly mean)
    hourly['internal_temp'] = data['internal_temperature'].resample('H').mean()
    hourly['external_temp'] = data['external_temparature'].resample('H').mean()
    hourly['internal_hum'] = data['internal_humidity'].resample('H').mean()
    hourly['external_hum'] = data['external_humidity'].resample('H').mean()
    
    # Temporal features
    hourly['hour'] = hourly.index.hour
    hourly['day_of_week'] = hourly.index.dayofweek
    hourly['is_weekend'] = (hourly['day_of_week'] >= 5).astype(int)
    hourly['hour_sin'] = np.sin(2 * np.pi * hourly['hour'] / 24)
    hourly['hour_cos'] = np.cos(2 * np.pi * hourly['hour'] / 24)
    hourly['dow_sin'] = np.sin(2 * np.pi * hourly['day_of_week'] / 7)
    hourly['dow_cos'] = np.cos(2 * np.pi * hourly['day_of_week'] / 7)
    hourly['temp_cycle'] = 0.5 + 0.5 * np.sin(2 * np.pi * (hourly['hour'] - 14) / 24)
    
    # Socio / Time-of-Use static features (from Excel)
    for k, v in SOCIO_FEATURES.items():
        hourly[k] = v
    
    # AC / Washing usage pattern flags (derived from Excel time-of-use)
    hourly['ac_evening'] = ((hourly['hour'] >= 18) & (hourly['hour'] <= 22)).astype(int)
    hourly['washing_weekend_evening'] = (hourly['is_weekend'] & (hourly['hour'] >= 18)).astype(int)
    
    hourly = hourly.dropna()
    print(f"✅ Hourly dataset ready: {hourly.shape} rows")
    return hourly

# =============================================================================
# 3. FEATURE ENGINEERING + SCALING
# =============================================================================
def prepare_data():
    df = create_hourly_dataset()
    
    fridge_scaler = MinMaxScaler()
    washer_scaler = MinMaxScaler()
    df['fridge_norm'] = fridge_scaler.fit_transform(df[['fridge_min']])
    df['washing_norm'] = washer_scaler.fit_transform(df[['washing_min']])
    
    feature_cols = [
        "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos",
        "dow_sin", "dow_cos", "temp_cycle", "internal_temp", "external_temp",
        "internal_hum", "external_hum", "ac_evening", "washing_weekend_evening",
        "age", "has_dog", "is_renter", "rooms", "built_1950_1970",
        "ac_present", "boiler_electric", "weekday_ac_morning",
        "weekday_ac_evening", "weekend_ac_evening", "washing_weekend", "fridge_always_on"
    ]
    
    # Lags (on normalized targets)
    for lag in [1, 24, 168]:
        df[f'fridge_lag_{lag}'] = df['fridge_norm'].shift(lag)
        df[f'washing_lag_{lag}'] = df['washing_norm'].shift(lag)
        feature_cols.extend([f'fridge_lag_{lag}', f'washing_lag_{lag}'])
    
    df.dropna(inplace=True)
    
    return df, feature_cols, fridge_scaler, washer_scaler

# =============================================================================
# 4. BUILD SEQUENCES (single house)
# =============================================================================
def build_sequences(df, feature_cols):
    feature_arr = df[feature_cols].values.astype(np.float32)
    target_arr = df[["fridge_norm", "washing_norm"]].values.astype(np.float32)
    
    X_seq, y_f, y_w = [], [], []
    for i in range(SEQUENCE_LENGTH, len(feature_arr)):
        X_seq.append(feature_arr[i-SEQUENCE_LENGTH:i])
        y_f.append(target_arr[i, 0])
        y_w.append(target_arr[i, 1])
    
    print(f"✅ Sequences built: {len(X_seq)} samples")
    return (np.array(X_seq, dtype=np.float32),
            np.array(y_f, dtype=np.float32),
            np.array(y_w, dtype=np.float32))

# =============================================================================
# 5. LSTM MODEL (no house embedding - single house)
# =============================================================================
def build_model(n_features):
    inp_seq = Input(shape=(SEQUENCE_LENGTH, n_features), name="Input_Sequence")
    x = LSTM(LSTM_UNITS, return_sequences=True)(inp_seq)
    x = Dropout(DROPOUT_RATE)(x)
    x = LSTM(LSTM_UNITS//2)(x)
    x = Dropout(DROPOUT_RATE)(x)
    x = Dense(LSTM_UNITS//2, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(DROPOUT_RATE/2)(x)
    
    out_fridge = Dense(1, activation='sigmoid', name="Output_Fridge")(x)
    out_washer = Dense(1, activation='sigmoid', name="Output_Washer")(x)
    
    model = Model(inp_seq, [out_fridge, out_washer])
    model.compile(
        optimizer=Adam(LEARNING_RATE),
        loss={'Output_Fridge': 'mse', 'Output_Washer': 'mse'},
        metrics={'Output_Fridge': 'mae', 'Output_Washer': 'mae'}
    )
    model.summary()
    return model

# =============================================================================
# MAIN PIPELINE
# =============================================================================
if __name__ == "__main__":
    df, feature_cols, fridge_scaler, washer_scaler = prepare_data()
    
    X_seq, y_fridge, y_washer = build_sequences(df, feature_cols)
    
    split = int(len(X_seq) * TRAIN_RATIO)
    X_train = X_seq[:split]
    X_test  = X_seq[split:]
    yf_train, yf_test = y_fridge[:split], y_fridge[split:]
    yw_train, yw_test = y_washer[:split], y_washer[split:]
    
    model = build_model(len(feature_cols))
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-6, verbose=1)
    ]
    
    history = model.fit(
        X_train,
        {"Output_Fridge": yf_train, "Output_Washer": yw_train},
        validation_split=0.1,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Final evaluation
    pred_f_norm, pred_w_norm = model.predict(X_test, verbose=0)
    pred_f = fridge_scaler.inverse_transform(pred_f_norm)
    pred_w = washer_scaler.inverse_transform(pred_w_norm)
    true_f = fridge_scaler.inverse_transform(yf_test.reshape(-1, 1))
    true_w = washer_scaler.inverse_transform(yw_test.reshape(-1, 1))
    
    print("\n✅ FINAL METRICS")
    print(f"Fridge  - MAE: {mean_absolute_error(true_f, pred_f):.3f} min/hr | R²: {r2_score(true_f, pred_f):.4f}")
    print(f"Washer  - MAE: {mean_absolute_error(true_w, pred_w):.3f} min/hr | R²: {r2_score(true_w, pred_w):.4f}")
    
    print("\n✅ Pipeline complete - model saved as 'plegma_house1_lstm.keras'")
    model.save("plegma_house1_lstm.keras")