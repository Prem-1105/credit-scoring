import pandas as pd
import numpy as np

def behavior_features(df):
    df['monthly_avg_spend'] = (
        df.groupby('customer_id')['amount']
        .rolling(30)
        .mean()
        .reset_index(0, drop=True)
    )
    
    df['transaction_velocity'] = (
        df.groupby('customer_id')
        .cumcount() / (df['timestamp'].rank())
    )
    
    df['late_payment_flag'] = (df['payment_delay'] > 0).astype(int)
    
    return df
