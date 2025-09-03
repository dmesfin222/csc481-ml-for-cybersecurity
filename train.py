import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def dq_check(df):
    return {
        'rows': int(len(df)),
        'nulls': {c: int(df[c].isnull().sum()) for c in df.columns},
        'duplicates': int(df.duplicated().sum()),
        'schema': list(df.columns)
    }

df = pd.read_csv('dataset.csv')
print("DQ:", dq_check(df))

X = df[['user','ip','fails_last_hour','hour','is_weekend']]
y = df['label']

cat = ['user','ip']
num = ['fails_last_hour','hour','is_weekend']

pre = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
    ('num', StandardScaler(), num)
])

pipe = Pipeline([
    ('pre', pre),
    ('clf', LogisticRegression(max_iter=1000))
])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)
pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
metrics = {'accuracy': float(accuracy_score(y_te, pred)), 'f1': float(f1_score(y_te, pred))}
with open('metrics.json','w') as f:
    json.dump(metrics, f, indent=2)
print('Saved metrics.json:', metrics)
