import sys
sys.stdout.reconfigure(encoding='utf-8')
import torch, pickle
from dataset import SOS, EOS
from model import build_model

sv = pickle.load(open('saved_model/src_vocab.pkl','rb'))
tv = pickle.load(open('saved_model/tgt_vocab.pkl','rb'))
device = torch.device('cuda')
model = build_model(sv.n_chars, tv.n_chars, device)
model.load_state_dict(torch.load('saved_model/best_model.pt', map_location=device, weights_only=True))

tests = [
    'অ্যাঁই তোঁয়ারে ভালা পাই',
    'হনডে গেইলা কিল্লাই',
    'বহুত ভালা লাগিল',
    'তুঁই কিসু খাইলা',
]
for t in tests:
    enc = [sv.char2idx[SOS]] + sv.encode(t) + [sv.char2idx[EOS]]
    src = torch.tensor(enc, dtype=torch.long)
    pred = model.translate(src, len(enc), tv.char2idx[SOS], tv.char2idx[EOS])
    print(f'{t} -> {tv.decode(pred)}')