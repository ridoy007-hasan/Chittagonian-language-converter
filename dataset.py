import csv
import os
import re
import random
import torch
from torch.utils.data import Dataset

PAD = '<PAD>'
SOS = '<SOS>'
EOS = '<EOS>'
UNK = '<UNK>'

class Vocabulary:
    def __init__(self):
        self.char2idx = {PAD: 0, SOS: 1, EOS: 2, UNK: 3}
        self.idx2char = {0: PAD, 1: SOS, 2: EOS, 3: UNK}
        self.n_chars = 4

    def build(self, texts):
        chars = set()
        for text in texts:
            for ch in text:
                chars.add(ch)
        for ch in sorted(chars):
            if ch not in self.char2idx:
                self.char2idx[ch] = self.n_chars
                self.idx2char[self.n_chars] = ch
                self.n_chars += 1

    def encode(self, text):
        return [self.char2idx.get(ch, 3) for ch in text]

    def decode(self, indices):
        result = []
        for idx in indices:
            ch = self.idx2char.get(idx, UNK)
            if ch == EOS:
                break
            if ch not in (PAD, SOS, UNK):
                result.append(ch)
        return ''.join(result)

CTG_TO_BN_RULES = [
    ('অ্যাঁই', 'আমি'), ('আঁই', 'আমি'), ('তুঁই', 'তুমি'),
    ('তোঁয়ার', 'তোমার'), ('তোঁয়ারে', 'তোমাকে'),
    ('ইতারে', 'তাকে'), ('ইতার', 'তার'), ('ইতারা', 'তারা'),
    ('গরে', 'করে'), ('গরি', 'করি'), ('গরিল', 'করিল'),
    ('গরিতে', 'করতে'), ('গরিবে', 'করবে'),
    ('হইলো', 'হলো'), ('হইলাম', 'হলাম'), ('হইতে', 'হতে'),
    ('অইল', 'হলো'), ('অইব্যু', 'হবে'), ('অয়', 'হয়'),
    ('যাইব্যু', 'যাবো'), ('যামু', 'যাবো'), ('যাইতাম', 'যেতাম'),
    ('খামু', 'খাবো'), ('আইব্যু', 'আসবো'),
    ('থাহে', 'থাকে'), ('থাইতে', 'থাকতে'),
    ('দিব্যু', 'দেবো'), ('দিইয়্যি', 'দিয়ে'),
    ('লইয়্যে', 'নিয়ে'), ('পাইয়্যে', 'পেয়ে'),
    ('গইজ্জে', 'বললে'), ('গইজ্জি', 'বললাম'),
    ('ফারে', 'পারে'), ('ফরে', 'পড়ে'),
    ('কিল্লাই', 'কেন'), ('হনডে', 'কোথায়'), ('কেডা', 'কে'),
    ('কিসু', 'কিছু'), ('ক্যান', 'কেন'), ('এহন', 'এখন'),
    ('তহন', 'তখন'), ('বহুত', 'অনেক'), ('এক্কানা', 'একটু'),
    ('ভালা', 'ভালো'), ('হরাপ', 'খারাপ'), ('নাই', 'নেই'),
    ('মাইয়্যা', 'মেয়ে'), ('ফোয়া', 'ছেলে'),
    ('হক্কল', 'সবাই'), ('রাইতে', 'রাতে'),
    ('আজিয়ে', 'আজকে'), ('হালিয়্যে', 'কালকে'),
]

def augment_pair(ctg, bn, rules, n=2):
    augmented = []
    applicable = [(c, b) for c, b in rules if c in ctg]
    if applicable:
        for _ in range(n):
            new_ctg = ctg
            for c, b in applicable:
                if random.random() < 0.4:
                    new_ctg = new_ctg.replace(c, b)
            if new_ctg != ctg:
                augmented.append((new_ctg, bn))
    return augmented

def combine_pairs(pairs, n_combined=2000):
    short_pairs = [(c, b) for c, b in pairs if len(c) < 30]
    combined = []
    for _ in range(n_combined):
        if len(short_pairs) < 2:
            break
        p1, p2 = random.sample(short_pairs, 2)
        combined.append((p1[0] + ' ' + p2[0], p1[1] + ' ' + p2[1]))
    return combined

def load_pairs(max_len=100, augment=True):
    pairs = []
    files = ["dictionary.csv", "Dataset_Chittagong_2.0.csv"]
    for file_name in files:
        if not os.path.exists(file_name):
            continue
        try:
            with open(file_name, mode='r', encoding='utf-8') as f:
                reader = csv.reader(f)
                first_row = next(reader, None)
                if first_row and len(first_row) >= 2:
                    bn = first_row[0].strip()
                    ctg = first_row[1].strip()
                    if bn and ctg and not ctg.lower().startswith('chittagong'):
                        if len(ctg) <= max_len and len(bn) <= max_len:
                            pairs.append((ctg, bn))
                for row in reader:
                    if len(row) >= 2:
                        bn = row[0].strip()
                        ctg = row[1].strip()
                        if bn and ctg:
                            if len(ctg) <= max_len and len(bn) <= max_len:
                                pairs.append((ctg, bn))
        except Exception as e:
            print(f"Error loading {file_name}: {e}")

    print(f"Original pairs: {len(pairs)}")

    if augment:
        aug_pairs = []
        for ctg, bn in pairs:
            aug_pairs.extend(augment_pair(ctg, bn, CTG_TO_BN_RULES, n=2))
        combined = combine_pairs(pairs, n_combined=2000)
        all_pairs = pairs + aug_pairs + combined
        seen = set()
        unique = []
        for p in all_pairs:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        random.shuffle(unique)
        print(f"After augmentation: {len(unique)} pairs (+{len(aug_pairs)} swapped, +{len(combined)} combined)")
        return unique
    return pairs

class CTGDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=100):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]
        src = [self.src_vocab.char2idx[SOS]] + self.src_vocab.encode(src_text) + [self.src_vocab.char2idx[EOS]]
        tgt = [self.tgt_vocab.char2idx[SOS]] + self.tgt_vocab.encode(tgt_text) + [self.tgt_vocab.char2idx[EOS]]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)

def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_lens = [len(s) for s in src_batch]
    tgt_lens = [len(t) for t in tgt_batch]
    src_pad = torch.zeros(len(src_batch), max(src_lens), dtype=torch.long)
    tgt_pad = torch.zeros(len(tgt_batch), max(tgt_lens), dtype=torch.long)
    for i, (s, t) in enumerate(zip(src_batch, tgt_batch)):
        src_pad[i, :len(s)] = s
        tgt_pad[i, :len(t)] = t
    return src_pad, tgt_pad, torch.tensor(src_lens), torch.tensor(tgt_lens)