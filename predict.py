import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
import time
import requests
import os

# === Telegram 설정 ===
TELEGRAM_TOKEN = '8262545455:AAGmWDH8HbmUl7yZkAD_rvFjnjzDpeAhupU'
TELEGRAM_CHAT_ID = 'crypto_defi_investor'

def send_telegram_message(message):
    url = f'https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage'
    payload = {'chat_id': TELEGRAM_CHAT_ID, 'text': message}
    try:
        response = requests.post(url, data=payload)
        if response.status_code != 200:
            print(f"❗Telegram 전송 실패: {response.text}")
    except Exception as e:
        print(f"❗Telegram 오류: {e}")

def predict_price(coin):
    try:
        df = pd.read_csv(f"data/{coin}.csv", header=2)
        df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']

        data = df[['Close']].values
        if len(data) < 60:
            print(f"❗ {coin.upper()} 데이터가 60개 미만입니다.")
            return None

        scaler_path = f"model/{coin}_scaler.pkl"
        model_path = f"model/{coin}_model.h5"

        if not os.path.exists(scaler_path) or not os.path.exists(model_path):
            print(f"❗ {coin.upper()} 모델 또는 스케일러 파일이 없습니다.")
            return None

        scaler = joblib.load(scaler_path)
        model = load_model(model_path, compile=False)

        last60 = scaler.transform(data[-60:])
        X_input = np.array([last60])
        pred_scaled = model.predict(X_input)
        pred = scaler.inverse_transform(pred_scaled)
        predicted_price = pred[0][0]

        result = f"{coin.upper()} 예상 종가: {predicted_price:,.2f}"
        print(result)
        send_telegram_message(result)

        return predicted_price
    except Exception as e:
        print(f"❗ {coin.upper()} 예측 중 오류: {e}")
        return None

if __name__ == "__main__":
    coins = ['btc', 'eth', 'avax', 'op', 'xrp', 'bnb', 'sol']

    # 실시간 예측 (주기 설정: 3600초 = 1시간)
    INTERVAL = 3600  # 초 단위

    while True:
        print(f"\n🕒 예측 시작: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        send_telegram_message("📊 실시간 예측을 시작합니다.")
        for coin in coins:
            predict_price(coin)
        print(f"⏳ 다음 예측까지 {INTERVAL // 60}분 대기...\n")
        time.sleep(INTERVAL)
