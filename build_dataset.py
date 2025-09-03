import pandas as pd
import numpy as np

# Create synthetic auth dataset: label=1 for "risky" rows with many prior failures
np.random.seed(1)
n = 800
users = [f'user{i}' for i in range(1,21)]
ips = [f'10.0.0.{i}' for i in range(1,11)]

rows = []
for i in range(n):
    user = np.random.choice(users)
    ip = np.random.choice(ips)
    fails_last_hour = np.random.poisson(0.8)
    hour = np.random.randint(0,24)
    is_weekend = int(np.random.rand() < 0.28)
    # simple rule to create label
    label = int(fails_last_hour >= 3 or (hour < 6 and not is_weekend))
    rows.append([user, ip, fails_last_hour, hour, is_weekend, label])

df = pd.DataFrame(rows, columns=['user','ip','fails_last_hour','hour','is_weekend','label'])
df.to_csv('dataset.csv', index=False)
print('Wrote dataset.csv')
