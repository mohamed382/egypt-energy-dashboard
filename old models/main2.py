import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================
BASE_PATH = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset"

HOUSE_ID = "01"
ELECTRIC_PATH = os.path.join(BASE_PATH, f"House_{HOUSE_ID}", "Electric_data")
ENV_PATH      = os.path.join(BASE_PATH, f"House_{HOUSE_ID}", "Environmental_data")

FRIDGE_THRESHOLD = 5.0
WASHER_THRESHOLD = 10.0

# =============================================================================
# LOAD + HOURLY (Same as before)
# =============================================================================
def load_all_data():
    csv_files = [f for f in os.listdir(ELECTRIC_PATH) if f.endswith('.csv') and 'metadata' not in f.lower()]
    csv_files.sort()
    electric_list = []
    for f in csv_files:
        df = pd.read_csv(os.path.join(ELECTRIC_PATH, f))
        df = df.rename(columns={'timestamp':'Time', 'P_agg':'Aggregate', 'issues':'Issues'})
        df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
        df = df.set_index('Time').sort_index()
        electric_list.append(df)
    
    electric = pd.concat(electric_list)
    electric = electric[~electric.index.duplicated(keep='first')]
    electric = electric[electric['Issues'] == 0]

    env_files = [f for f in os.listdir(ENV_PATH) if f.endswith('.csv')]
    env_files.sort()
    env_list = [pd.read_csv(os.path.join(ENV_PATH, f)).set_index('timestamp') for f in env_files]
    env = pd.concat(env_list)
    env.index = pd.to_datetime(env.index)

    data = electric.join(env, how='left')
    data = data.ffill(limit=9)

    data['fridge_active'] = (data['fridge'] >= FRIDGE_THRESHOLD).astype(float)
    data['washing_active'] = (data['washing_machine'] >= WASHER_THRESHOLD).astype(float)

    return data

def create_hourly_dataset():
    data = load_all_data()
    hourly = pd.DataFrame()
    
    hourly['fridge_min'] = (data['fridge_active'] * (10/60.0)).resample('h').sum().clip(upper=60)
    hourly['washing_min'] = (data['washing_active'] * (10/60.0)).resample('h').sum().clip(upper=60)
    
    hourly['internal_temp'] = data['internal_temperature'].resample('h').mean()
    hourly['external_temp'] = data['external_temparature'].resample('h').mean()
    hourly['internal_hum'] = data['internal_humidity'].resample('h').mean()
    hourly['external_hum'] = data['external_humidity'].resample('h').mean()
    
    hourly['hour'] = hourly.index.hour
    hourly['day_of_week'] = hourly.index.dayofweek
    hourly['is_weekend'] = (hourly['day_of_week'] >= 5).astype(int)
    hourly['hour_sin'] = np.sin(2 * np.pi * hourly['hour'] / 24)
    hourly['hour_cos'] = np.cos(2 * np.pi * hourly['hour'] / 24)
    hourly['temp_cycle'] = 0.5 + 0.5 * np.sin(2 * np.pi * (hourly['hour'] - 14) / 24)
    
    hourly['ac_evening'] = ((hourly['hour'] >= 18) & (hourly['hour'] <= 22)).astype(int)
    
    # Static features
    hourly['age'] = 27
    hourly['has_dog'] = 1
    hourly['is_renter'] = 1
    hourly['rooms'] = 3
    hourly['ac_present'] = 1
    
    hourly = hourly.dropna()
    return hourly

# =============================================================================
# IMPROVED PREPARE
# =============================================================================
def prepare_data():
    df = create_hourly_dataset()
    
    fridge_scaler = MinMaxScaler()
    washer_scaler = MinMaxScaler()
    df['fridge_norm'] = fridge_scaler.fit_transform(df[['fridge_min']])
    df['washing_norm'] = washer_scaler.fit_transform(df[['washing_min']])
    
    feature_cols = ["hour","day_of_week","is_weekend","hour_sin","hour_cos","temp_cycle",
                    "internal_temp","external_temp","internal_hum","external_hum",
                    "ac_evening","age","has_dog","is_renter","rooms","ac_present"]
    
    # More lags + rolling stats
    for lag in [1, 6, 24, 168]:
        df[f'fridge_lag_{lag}'] = df['fridge_norm'].shift(lag)
        df[f'washing_lag_{lag}'] = df['washing_norm'].shift(lag)
        feature_cols.extend([f'fridge_lag_{lag}', f'washing_lag_{lag}'])
    
    # Rolling mean
    df['fridge_roll_mean_24'] = df['fridge_norm'].rolling(24).mean()
    df['washing_roll_mean_24'] = df['washing_norm'].rolling(24).mean()
    feature_cols.extend(['fridge_roll_mean_24', 'washing_roll_mean_24'])
    
    df.dropna(inplace=True)
    return df, feature_cols, fridge_scaler, washer_scaler

def build_sequences(df, feature_cols, seq_len=48):
    X = df[feature_cols].values.astype(np.float32)
    yf = df['fridge_norm'].values.astype(np.float32)
    yw = df['washing_norm'].values.astype(np.float32)
    
    X_seq, y_fridge, y_washer = [], [], []
    for i in range(seq_len, len(X)):
        X_seq.append(X[i-seq_len:i])
        y_fridge.append(yf[i])
        y_washer.append(yw[i])
    
    return np.array(X_seq), np.array(y_fridge), np.array(y_washer)

# =============================================================================
# IMPROVED MODEL
# =============================================================================
def build_model(n_features):
    inp = Input(shape=(48, n_features))
    x = LSTM(128, return_sequences=True)(inp)
    x = Dropout(0.3)(x)
    x = LSTM(64, return_sequences=True)(x)
    x = Dropout(0.3)(x)
    x = LSTM(32)(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    out_f = Dense(1, activation='sigmoid', name="Fridge")(x)
    out_w = Dense(1, activation='sigmoid', name="Washer")(x)
    
    model = Model(inp, [out_f, out_w])
    model.compile(
    optimizer=Adam(5e-4),
    loss='mse',
    metrics=['mae', 'mae']
)
    model.summary()
    return model

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    df, feature_cols, fridge_scaler, washer_scaler = prepare_data()
    X_seq, yf, yw = build_sequences(df, feature_cols, seq_len=48)
    
    split = int(len(X_seq) * 0.8)
    X_train, X_test = X_seq[:split], X_seq[split:]
    yf_train, yf_test = yf[:split], yf[split:]
    yw_train, yw_test = yw[:split], yw[split:]
    
    model = build_model(len(feature_cols))
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    ]
    
    model.fit(X_train, [yf_train, yw_train],
              validation_split=0.1,
              epochs=100,
              batch_size=64,
              callbacks=callbacks,
              verbose=1)
    
    pred_f_norm, pred_w_norm = model.predict(X_test, verbose=0)
    pred_f = fridge_scaler.inverse_transform(pred_f_norm)
    pred_w = washer_scaler.inverse_transform(pred_w_norm)
    true_f = fridge_scaler.inverse_transform(yf_test.reshape(-1,1))
    true_w = washer_scaler.inverse_transform(yw_test.reshape(-1,1))
    
    print("\n✅ FINAL RESULTS")
    print(f"Fridge  MAE: {mean_absolute_error(true_f, pred_f):.3f} | RMSE: {mean_squared_error(true_f, pred_f)**0.5:.3f} | R²: {r2_score(true_f, pred_f):.4f}")
    print(f"Washer  MAE: {mean_absolute_error(true_w, pred_w):.3f} | RMSE: {mean_squared_error(true_w, pred_w)**0.5:.3f} | R²: {r2_score(true_w, pred_w):.4f}")
    
    model.save("plegma_house1_improved.keras")
    print("✅ Improved Model Saved!")