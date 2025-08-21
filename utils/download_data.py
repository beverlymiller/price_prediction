import yfinance as yf
import os

coins = {
    'BTC-USD': 'btc',
    'ETH-USD': 'eth',
    'AVAX-USD': 'avax',
    'OP-USD': 'op',
    'XRP-USD': 'xrp',
    'BNB-USD': 'bnb',
    'SOL-USD': 'sol'
}

def download_data():
    for ticker, name in coins.items():
        df = yf.download(ticker, start="2021-01-01")
        df.to_csv(f"data/{name}.csv")
        print(f"Downloaded {name}")

if __name__ == "__main__":
    download_data()
