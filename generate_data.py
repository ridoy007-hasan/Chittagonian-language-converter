import pandas as pd
import csv
import random

df = pd.read_csv('Dataset_Chittagong_2.0.csv', header=None)
df.columns = ['target', 'source']
df = df.dropna()

sources = df['source'].tolist()
targets = df['target'].tolist()

new_pairs = []
seen = set()

prefixes_src = ['আঁই', 'তুঁই', 'হে', 'আঁরা', 'হক্কলে']
prefixes_tgt = ['আমি', 'তুমি', 'সে', 'আমরা', 'সবাই']

for src, tgt in zip(sources, targets):
    src = str(src).strip()
    tgt = str(tgt).strip()
    if src not in seen:
        seen.add(src)
        new_pairs.append((tgt, src))
    if 3 <= len(src.split()) <= 8:
        for i in range(len(prefixes_src)):
            new_src = prefixes_src[i] + ' ' + src
            new_tgt = prefixes_tgt[i] + ' ' + tgt
            if new_src not in seen:
                seen.add(new_src)
                new_pairs.append((new_tgt, new_src))

print(f'Generated {len(new_pairs)} sentences!')

with open('generated_data.csv', 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    for tgt, src in new_pairs:
        writer.writerow([tgt, src])

print('Saved to generated_data.csv!')