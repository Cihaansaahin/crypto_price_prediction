from binance.client import Client
import pandas as pd
from datetime import datetime
import time

# Binance API istemcisini başlat
client = Client()

def get_live_prices():
    """Seçili kripto paraların canlı fiyatlarını göster"""
    # Takip edilecek kripto paralar
    cryptos = {
        "BTCUSDT": "Bitcoin",
        "ETHUSDT": "Ethereum",
        "BNBUSDT": "Binance Coin",
        "ADAUSDT": "Cardano",
        "SOLUSDT": "Solana"
    }
    
    try:
        while True:
            # Ekranı temizle
            print("\033[H\033[J")
            
            print("🚀 Kripto Para Canlı Fiyat Takip Sistemi")
            print(f"📅 Güncelleme Zamanı: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
            print("=" * 50)
            print("💰 CANLI FİYATLAR")
            print("-" * 50)
            
            # Tüm fiyatları tek seferde al
            tickers = client.get_all_tickers()
            prices = {t['symbol']: float(t['price']) for t in tickers}
            
            # Seçili kriptoları göster
            for symbol, name in cryptos.items():
                if symbol in prices:
                    price = prices[symbol]
                    print(f"📊 {name:15} ({symbol:8}): {price:,.2f} USDT")
            
            print("\n" + "-" * 50)
            print("❗ Çıkmak için Ctrl+C tuşlarına basın...")
            print("🔄 Veriler 2 saniyede bir güncellenir")
            time.sleep(2)  # 2 saniye bekle
            
    except KeyboardInterrupt:
        print("\n✋ Program sonlandırıldı.")
    except Exception as e:
        print(f"⚠️ Bir hata oluştu: {str(e)}")

if __name__ == "__main__":
    print("🔄 Canlı fiyatlar yükleniyor...")
    get_live_prices() 