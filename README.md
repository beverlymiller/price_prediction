# Crypto Price Predictor

This project predicts future prices of major cryptocurrencies (BTC, ETH, AVAX, OP, XRP, BNB, SOL) using LSTM.

## How to run

1. Install requirements:
```bash
pip install -r requirements.txt
```

2. Download historical data:
```bash
python utils/download_data.py
```

3. Train the model:
```bash
python model/train.py
```

4. Predict prices:
```bash
python predict.py
```
