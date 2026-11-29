import pandas as pd
import os
import numpy as np
from pathlib import Path
from config import TEST_PATH, INCOMING_DIR, NUM_BATCHES

def split_into_batches():
    try: 
        df = pd.read_csv(TEST_PATH)
    except FileNotFoundError:
        print(f"Ошибка чтения файла {TEST_PATH}")
        return
    
    Path(INCOMING_DIR).mkdir(parents=True, exist_ok=True)

    df['cookie_created_at'] = pd.to_datetime(df['cookie_created_at'])
    df['window_start_ts'] = pd.to_datetime(df['window_start_ts'])
    df_sorted = df.sort_values(by=['window_start_ts', 'cookie_created_at']).reset_index(drop=True)
    batches = np.array_split(df_sorted, NUM_BATCHES)

    for i, batch in enumerate(batches, 1):
        filename = f"batch_{i:02d}.csv"
        filepath = os.path.join(INCOMING_DIR, filename)
        batch_df = pd.DataFrame(batch, columns=df_sorted.columns)
        batch_df.to_csv(filepath, index=False)

if __name__ == '__main__':
    split_into_batches()

