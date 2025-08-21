import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.callbacks import EarlyStopping
import joblib

DATA_DIR = './data'
MODEL_DIR = './model'
os.makedirs(MODEL_DIR, exist_ok=True)

def load_and_prepare_data(file_path):
    try:
        df = pd.read_csv(file_path, header=2)
        print(f"파일 '{file_path}' 컬럼명: {df.columns.tolist()}")

        # 컬럼 이름 처리
        df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
        df = df[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']].copy()
        df.dropna(inplace=True)

        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.dropna(subset=['Date'])
        df.sort_values('Date', inplace=True)

        return df
    except Exception as e:
        print(f"❗ {file_path} 처리 중 오류 발생: {e}")
        return None

def create_lstm_dataset(data, window_size=60):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)

def train():
    coin_list = ['btc', 'eth', 'avax', 'op', 'xrp', 'bnb', 'sol']
    any_data = False

    for coin in coin_list:
        file_path = os.path.join(DATA_DIR, f"{coin}.csv")
        df = load_and_prepare_data(file_path)

        if df is None or len(df) < 100:
            continue

        try:
            # 데이터 정규화
            close_prices = df['Close'].values.reshape(-1, 1)
            scaler = MinMaxScaler()
            scaled_close = scaler.fit_transform(close_prices)

            # LSTM 데이터셋 생성
            X, y = create_lstm_dataset(scaled_close, window_size=60)

            # 학습/검증 분할
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)

            # LSTM 모델 정의
            model = Sequential([
                LSTM(50, return_sequences=False, input_shape=(60, 1)),
                Dense(1)
            ])
            model.compile(optimizer='adam', loss='mean_squared_error')

            # 학습
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
            model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=16, callbacks=[early_stop], verbose=0)

            # 모델 및 스케일러 저장
            model.save(os.path.join(MODEL_DIR, f"{coin}_model.h5"))
            joblib.dump(scaler, os.path.join(MODEL_DIR, f"{coin}_scaler.pkl"))
            print(f"✅ {coin}.csv 모델 저장 완료")
            any_data = True
        except Exception as e:
            print(f"❗ {file_path} 모델 학습 중 오류 발생: {e}")

    if not any_data:
        print("❌ 데이터가 없습니다. 종료합니다.")

if __name__ == "__main__":
    train()
