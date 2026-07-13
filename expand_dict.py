import pandas as pd
import csv

df = pd.read_csv('Dataset_Chittagong_2.0.csv', header=None)
df.columns = ['target', 'source']

# existing dictionary load
existing = {}
with open('dictionary.csv', encoding='utf-8') as f:
    for row in csv.reader(f):
        if len(row) >= 2:
            existing[row[1].strip()] = row[0].strip()

word_map = dict(existing)

for _, row in df.iterrows():
    src_words = str(row['source']).split()
    tgt_words = str(row['target']).split()
    if len(src_words) == len(tgt_words):
        for s, t in zip(src_words, tgt_words):
            s = s.strip('।,?! ')
            t = t.strip('।,?! ')
            if s and t and s != t and len(s) > 1:
                word_map[s] = t

# save expanded dictionary
with open('dictionary.csv', 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    for ctg, std in word_map.items():
        writer.writerow([std, ctg])

print(f'Dictionary expanded to {len(word_map)} entries!')