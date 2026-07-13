"""
augment.py
──────────
Existing 4013 sentence theke ~15000+ augmented data banabe.
Run: python augment.py
Output: Dataset_Chittagong_augmented.csv
"""

import csv
import random
import re
from pathlib import Path

INPUT_FILE  = "Dataset_Chittagong_2.0.csv"
OUTPUT_FILE = "Dataset_Chittagong_augmented.csv"

# ── CTG word variations (same meaning, different spellings used in CTG) ──
CTG_VARIATIONS = {
    "অ্যাঁই": ["আঁই", "অ্যাঁই"],
    "আঁই":    ["অ্যাঁই", "আঁই"],
    "তুঁই":   ["তুই", "তুঁই"],
    "তুই":    ["তুঁই", "তুই"],
    "গরে":    ["করে", "গরে"],
    "গরি":    ["করি", "গরি"],
    "গরিল":   ["করিল", "গরিল"],
    "হইল":    ["হলো", "হইল"],
    "হইলো":   ["হলো", "হইলো"],
    "যাইয়্যুম": ["যাইয়্যুম", "যামু"],
    "যামু":   ["যাইয়্যুম", "যামু"],
    "খামু":   ["খাইয়্যুম", "খামু"],
    "আইয়ুম": ["আইব্যু", "আইয়ুম"],
    "নাই":    ["নেই", "নাই"],
    "ভালা":   ["ভালো", "ভালা"],
    "হরাপ":   ["খারাপ", "হরাপ"],
    "বহুত":   ["অনেক", "বহুত"],
    "এক্কানা": ["একটু", "এক্কানা"],
    "হনডে":   ["কোথায়", "হনডে"],
    "কিল্লাই": ["কেন", "কিল্লাই"],
    "এহন":    ["এখন", "এহন"],
    "তহন":    ["তখন", "তহন"],
    "হক্কল":  ["সবাই", "হক্কল"],
    "মাইয়্যা": ["মেয়ে", "মাইয়্যা"],
    "ফোয়া":  ["ছেলে", "ফোয়া"],
    "বাড়িত": ["বাড়িতে", "বাড়িত"],
    "ঘরত":    ["ঘরে", "ঘরত"],
    "মনত":    ["মনে", "মনত"],
    "রাইতে":  ["রাতে", "রাইতে"],
    "আজিয়ে": ["আজকে", "আজিয়ে"],
}

# ── Standard Bangla word variations ──
BN_VARIATIONS = {
    "আমি":   ["আমি"],
    "তুমি":  ["তুমি", "তুই"],
    "সে":    ["সে", "ও"],
    "করে":   ["করে", "করছে"],
    "গেছে":  ["গেছে", "গিয়েছে"],
    "হয়েছে": ["হয়েছে", "হয়ে গেছে"],
    "যাবে":  ["যাবে", "যাবো"],
    "খাবে":  ["খাবে", "খাবো"],
    "আসবে":  ["আসবে", "আসবো"],
    "এখন":   ["এখন", "এখনই"],
    "তখন":   ["তখন", "সেই সময়"],
    "কোথায়": ["কোথায়", "কোথা"],
    "কেন":   ["কেন", "কী কারণে"],
    "সবাই":  ["সবাই", "সকলে"],
    "অনেক":  ["অনেক", "বেশি"],
    "ভালো":  ["ভালো", "ভালোভাবে"],
    "খারাপ": ["খারাপ", "মন্দ"],
    "বাড়িতে": ["বাড়িতে", "ঘরে"],
    "আজকে":  ["আজকে", "আজ"],
    "রাতে":  ["রাতে", "রাত্রিতে"],
}

def load_data(path):
    data = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                bn  = row[0].strip()
                ctg = row[1].strip()
                if bn and ctg:
                    data.append((bn, ctg))
    print(f"Loaded {len(data)} original pairs")
    return data

def vary_ctg(text):
    """Apply random CTG word variation."""
    tokens = text.split()
    result = []
    for token in tokens:
        clean = re.sub(r'[^\u0980-\u09FF]', '', token)
        punct = re.sub(r'[\u0980-\u09FF]', '', token)
        if clean in CTG_VARIATIONS and random.random() < 0.4:
            result.append(random.choice(CTG_VARIATIONS[clean]) + punct)
        else:
            result.append(token)
    return " ".join(result)

def vary_bn(text):
    """Apply random Standard Bangla word variation."""
    tokens = text.split()
    result = []
    for token in tokens:
        clean = re.sub(r'[^\u0980-\u09FF]', '', token)
        punct = re.sub(r'[\u0980-\u09FF]', '', token)
        if clean in BN_VARIATIONS and random.random() < 0.3:
            result.append(random.choice(BN_VARIATIONS[clean]) + punct)
        else:
            result.append(token)
    return " ".join(result)

def augment_data(data, target_size=15000):
    augmented = list(data)  # start with originals
    seen = set((bn, ctg) for bn, ctg in data)

    attempts = 0
    while len(augmented) < target_size and attempts < target_size * 10:
        attempts += 1
        bn, ctg = random.choice(data)

        # Randomly pick augmentation type
        aug_type = random.randint(1, 3)

        if aug_type == 1:
            # Vary CTG side only
            new_ctg = vary_ctg(ctg)
            new_bn  = bn
        elif aug_type == 2:
            # Vary BN side only
            new_ctg = ctg
            new_bn  = vary_bn(bn)
        else:
            # Vary both
            new_ctg = vary_ctg(ctg)
            new_bn  = vary_bn(bn)

        # Skip if same as original or already seen
        if new_ctg == ctg and new_bn == bn:
            continue
        if (new_bn, new_ctg) in seen:
            continue

        augmented.append((new_bn, new_ctg))
        seen.add((new_bn, new_ctg))

    random.shuffle(augmented)
    print(f"Augmented to {len(augmented)} pairs")
    return augmented

def save_data(data, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for bn, ctg in data:
            writer.writerow([bn, ctg])
    print(f"Saved to {path}")

if __name__ == "__main__":
    random.seed(42)
    data      = load_data(INPUT_FILE)
    augmented = augment_data(data, target_size=15000)
    save_data(augmented, OUTPUT_FILE)
    print(f"\nDone! Original: {len(data)} → Augmented: {len(augmented)}")
    print(f"Now update DATA_PATH in train.py to '{OUTPUT_FILE}' and retrain!")