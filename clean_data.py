import pandas as pd

df = pd.read_csv('Dataset_Chittagong_augmented.csv', header=None)
df.columns = ['target', 'source']
df = df.dropna()
df = df[df['target'].str.len() > 2]
df = df[df['source'].str.len() > 2]
df = df.drop_duplicates()
print('Clean dataset:', len(df), 'rows')
df.to_csv('Dataset_Chittagong_augmented.csv', header=False, index=False)
print('Saved!')