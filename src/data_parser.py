import re
import pandas as pd
from src.constants import RAW_DATA_PATH, PROCESSED_DATA_PATH

def parse_whatsapp_chat(file_path):
    """
    Mem-parsing file .txt ekspor WhatsApp menjadi DataFrame.
    Menangani pesan multi-baris dan format timestamp yang umum.
    """
    print(f"Memulai parsing data dari {file_path}...")
    
    # Regex untuk menangkap timestamp, sender, dan message
    # Format: [DD/MM/YY, HH.MM.SS] Sender: Message
    # Ini mungkin perlu disesuaikan jika format WA Anda berbeda (misal: AM/PM)
    chat_pattern = re.compile(
        r"\[(?P<date>\d{2}/\d{2}/\d{2}), (?P<time>\d{2}\.\d{2}\.\d{2})\] "
        r"(?P<sender>[^:]+): (?P<message>.*)"
    )

    parsed_data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = chat_pattern.match(line)
            
            if match:
                # Jika baris cocok dengan pola, ini adalah pesan baru
                data = match.groupdict()
                
                # Gabungkan date dan time, lalu ubah ke datetime
                timestamp_str = f"{data['date']} {data['time']}"
                timestamp = pd.to_datetime(timestamp_str, format='%d/%m/%y %H.%M.%S')
                
                parsed_data.append({
                    'timestamp': timestamp,
                    'sender': data['sender'].strip(),
                    'message': data['message'].strip()
                })
            elif parsed_data:
                # Jika baris tidak cocok, ini adalah lanjutan dari pesan sebelumnya
                # (pesan multi-baris)
                # Tambahkan ke 'message' dari entri terakhir
                parsed_data[-1]['message'] += '\n' + line.strip()

    df = pd.DataFrame(parsed_data)
    
    # Membersihkan pesan sistem yang mungkin lolos (jika tidak ada ':')
    df = df[~df['message'].str.contains("Pesan ini telah dihapus", na=False)]
    df = df[~df['message'].str.contains("Media tidak disertakan", na=False)]
    
    # Simpan ke CSV
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Parsing selesai. Data disimpan di {PROCESSED_DATA_PATH}")
    return df

if __name__ == "__main__":
    parse_whatsapp_chat(RAW_DATA_PATH)