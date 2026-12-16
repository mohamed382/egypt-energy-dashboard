import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization, Embedding, Flatten, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================
BASE_PATH = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset"

FRIDGE_THRESHOLD = 5.0
WASHER_THRESHOLD = 10.0
SEQUENCE_LENGTH = 48
TRAIN_RATIO = 0.80

# =============================================================================
# LOAD ALL HOUSES (Fixed House_01, House_02 ... naming)
# =============================================================================
def load_all_houses():
    all_data = []
    for house_id in range(1, 12):
        folder_name = f"House_{house_id:02d}"          # House_01, House_02, ..., House_13
        house_path = os.path.join(BASE_PATH, folder_name)
        
        if not os.path.exists(house_path):
            print(f"⚠️  House {folder_name} not found, skipping...")
            continue
            
        electric_path = os.path.join(house_path, "Electric_data")
        env_path = os.path.join(house_path, "Environmental_data")
        
        # Electric Data
        csv_files = [f for f in os.listdir(electric_path) if f.endswith('.csv') and 'metadata' not in f.lower()]
        electric_list = []
        for f in csv_files:
            df = pd.read_csv(os.path.join(electric_path, f))
            df = df.rename(columns={'timestamp':'Time', 'P_agg':'Aggregate', 'issues':'Issues'})
            df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
            df = df.set_index('Time').sort_index()
            electric_list.append(df)
        
        electric = pd.concat(electric_list)
        electric = electric[~electric.index.duplicated(keep='first')]
        electric = electric[electric['Issues'] == 0]

        # Environmental Data
        env_files = [f for f in os.listdir(env_path) if f.endswith('.csv')]
        env_list = [pd.read_csv(os.path.join(env_path, f)).set_index('timestamp') for f in env_files]
        env = pd.concat(env_list)
        env.index = pd.to_datetime(env.index)

        data = electric.join(env, how='left')
        data = data.ffill(limit=9)
        
        data['fridge_active'] = (data['fridge'] >= FRIDGE_THRESHOLD).astype(float)
        data['washing_active'] = (data['washing_machine'] >= WASHER_THRESHOLD).astype(float)
        data['house_id'] = house_id
        
        all_data.append(data)
        print(f"✅ House {house_id:02d} loaded: {data.shape}")
    
    full_data = pd.concat(all_data)
    print(f"\n🎯 All houses loaded | Total rows: {len(full_data):,}")
    return full_data

# =============================================================================
# CREATE HOURLY DATASET
# =============================================================================
def create_hourly():
    data = load_all_houses()
    hourly = pd.DataFrame()
    
    hourly['fridge_min'] = (data['fridge_active'] * (10/60.0)).resample('h').sum().clip(upper=60)
    hourly['washing_min'] = (data['washing_active'] * (10/60.0)).resample('h').sum().clip(upper=60)
    hourly['house_id'] = data['house_id'].resample('h').first()
    
    hourly['internal_temp'] = data['internal_temperature'].resample('h').mean()
    hourly['external_temp'] = data['external_temparature'].resample('h').mean()
    
    hourly['hour'] = hourly.index.hour
    hourly['day_of_week'] = hourly.index.dayofweek
    hourly['is_weekend'] = (hourly['day_of_week'] >= 5).astype(int)
    hourly['hour_sin'] = np.sin(2 * np.pi * hourly['hour'] / 24)
    hourly['hour_cos'] = np.cos(2 * np.pi * hourly['hour'] / 24)
    hourly['temp_cycle'] = 0.5 + 0.5 * np.sin(2 * np.pi * (hourly['hour'] - 14) / 24)
    hourly['ac_evening'] = ((hourly['hour'] >= 18) & (hourly['hour'] <= 22)).astype(int)
    
    hourly = hourly.dropna()
    
    print(f"\n📊 Fridge  mean usage: {hourly['fridge_min'].mean():.2f} min/hour")
    print(f"📊 Washer mean usage: {hourly['washing_min'].mean():.2f} min/hour")
    print(f"Total hourly samples: {len(hourly)}")
    return hourly

# =============================================================================
# PREPARE DATA
# =============================================================================
def prepare_data():
    df = create_hourly()
    
    fridge_scaler = MinMaxScaler()
    washer_scaler = MinMaxScaler()
    df['fridge_norm'] = fridge_scaler.fit_transform(df[['fridge_min']])
    df['washing_norm'] = washer_scaler.fit_transform(df[['washing_min']])
    
    feature_cols = ["hour","day_of_week","is_weekend","hour_sin","hour_cos","temp_cycle",
                    "internal_temp","external_temp","ac_evening"]
    
    for lag in [1, 24, 168]:
        df[f'fridge_lag_{lag}'] = df['fridge_norm'].shift(lag)
        df[f'washing_lag_{lag}'] = df['washing_norm'].shift(lag)
        feature_cols.extend([f'fridge_lag_{lag}', f'washing_lag_{lag}'])
    
    df.dropna(inplace=True)
    return df, feature_cols, fridge_scaler, washer_scaler

# =============================================================================
# BUILD SEQUENCES & MODEL
# =============================================================================
def build_sequences(df, feature_cols):
    X = df[feature_cols].values.astype(np.float32)
    house_id = (df['house_id'].values - 1).astype(np.int32)
    yf = df['fridge_norm'].values.astype(np.float32)
    yw = df['washing_norm'].values.astype(np.float32)
    
    X_seq, X_house, y_fridge, y_washer = [], [], [], []
    for i in range(SEQUENCE_LENGTH, len(X)):
        X_seq.append(X[i-SEQUENCE_LENGTH:i])
        X_house.append(house_id[i])
        y_fridge.append(yf[i])
        y_washer.append(yw[i])
    
    return np.array(X_seq), np.array(X_house), np.array(y_fridge), np.array(y_washer)

def build_model(n_features):
    inp_seq = Input(shape=(SEQUENCE_LENGTH, n_features))
    x = LSTM(128, return_sequences=True)(inp_seq)
    x = Dropout(0.3)(x)
    x = LSTM(64)(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    
    inp_house = Input(shape=(1,), dtype='int32')
    house_embed = Embedding(13, 8)(inp_house)
    house_embed = Flatten()(house_embed)
    
    fused = Concatenate()([x, house_embed])
    fused = Dense(64, activation='relu')(fused)
    fused = Dropout(0.2)(fused)
    
    out_f = Dense(1, activation='sigmoid', name="Fridge")(fused)
    out_w = Dense(1, activation='sigmoid', name="Washer")(fused)
    
    model = Model([inp_seq, inp_house], [out_f, out_w])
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
    X_seq, X_house, yf, yw = build_sequences(df, feature_cols)
    
    split = int(len(X_seq) * TRAIN_RATIO)
    X_seq_train = X_seq[:split]
    X_house_train = X_house[:split]
    yf_train = yf[:split]
    yw_train = yw[:split]
    
    X_seq_test = X_seq[split:]
    X_house_test = X_house[split:]
    yf_test = yf[split:]
    yw_test = yw[split:]
    
    model = build_model(len(feature_cols))
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6)
    ]
    
    model.fit([X_seq_train, X_house_train], [yf_train, yw_train],
              validation_split=0.1, epochs=100, batch_size=64,
              callbacks=callbacks, verbose=1)
    
    pred_f_norm, pred_w_norm = model.predict([X_seq_test, X_house_test], verbose=0)
    pred_f = fridge_scaler.inverse_transform(pred_f_norm)
    pred_w = washer_scaler.inverse_transform(pred_w_norm)
    true_f = fridge_scaler.inverse_transform(yf_test.reshape(-1,1))
    true_w = washer_scaler.inverse_transform(yw_test.reshape(-1,1))
    
    print("\n✅ FINAL MULTI-HOUSE RESULTS")
    print(f"Fridge  MAE: {mean_absolute_error(true_f, pred_f):.3f} | RMSE: {mean_squared_error(true_f, pred_f)**0.5:.3f} | R²: {r2_score(true_f, pred_f):.4f}")
    print(f"Washer  MAE: {mean_absolute_error(true_w, pred_w):.3f} | RMSE: {mean_squared_error(true_w, pred_w)**0.5:.3f} | R²: {r2_score(true_w, pred_w):.4f}")
    
    model.save("plegma_multi_house_final.keras")
    print("✅ Multi-House Model Saved!")