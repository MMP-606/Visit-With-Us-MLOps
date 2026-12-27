import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
TARGET = 'ProdTaken'
def prepare_data(csv_path, output_dir):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path).drop_duplicates().drop(columns=['Unnamed: 0','CustomerID'], errors='ignore')
    df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')
    df = df.dropna(subset=[TARGET]); df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()).issubset({0,1}): raise ValueError('ProdTaken must be binary')
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    train = X_train.copy(); train[TARGET] = y_train
    test = X_test.copy(); test[TARGET] = y_test
    train.to_csv(output_dir/'train.csv',index=False); test.to_csv(output_dir/'test.csv',index=False)
    print(f'Cleaned rows: {len(df)} | Train: {len(train)} | Test: {len(test)}')
    return train,test
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    prepare_data(root/'data'/'tourism.csv', root/'artifacts')
