import csv
import tkinter as tk
from tkinter import messagebox
import re
import os
from gtts import gTTS
import os as _os_tts
import speech_recognition as sr
import difflib
import threading
import pyttsx3
import pythoncom
from playsound import playsound
from datetime import datetime

# ================= TEXT TO SPEECH =================


def speak_text(text):
    if not text or not text.strip():
        return
    def _speak():
        try:
            tts = gTTS(text=text, lang='bn')
            temp_file = "temp_tts_output.mp3"
            tts.save(temp_file)
            playsound(temp_file)
        except Exception as e:
            print(f"TTS error: {e}")
    threading.Thread(target=_speak, daemon=True).start()
# ================= LOAD DATA =================
def load_data():
    word_map = {}
    sentence_map = {}
    reverse_word_map = {}
    reverse_sentence_map = {}
    files = ["dictionary.csv", "Dataset_Chittagong_2.0.csv", "Dataset_Chittagong_augmented.csv"]
    for file_name in files:
        if os.path.exists(file_name):
            try:
                with open(file_name, mode='r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    first_row = next(reader, None)
                    if first_row and len(first_row) >= 2:
                        bn  = first_row[0].strip()
                        ctg = first_row[1].strip().lower()
                        if ctg and bn and not ctg.startswith('chittagong'):
                            sentence_map[ctg] = bn
                            reverse_sentence_map[bn.lower()] = ctg
                            if len(ctg.split()) == 1:
                                word_map[ctg] = bn
                            if len(bn.split()) == 1:
                                reverse_word_map[bn.lower()] = ctg
                    for row in reader:
                        if len(row) >= 2:
                            bn  = row[0].strip()
                            ctg = row[1].strip().lower()
                            if ctg and bn:
                                sentence_map[ctg] = bn
                                reverse_sentence_map[bn.lower()] = ctg
                                if len(ctg.split()) == 1:
                                    word_map[ctg] = bn
                                if len(bn.split()) == 1:
                                    reverse_word_map[bn.lower()] = ctg
            except Exception as e:
                print(f"Error loading {file_name}: {e}")
    print(f"Loaded: {len(sentence_map)} sentences, {len(word_map)} words")
    return word_map, sentence_map, reverse_word_map, reverse_sentence_map

word_map, sentence_map, reverse_word_map, reverse_sentence_map = load_data()


# ================= NAME PATTERN OVERRIDE (guaranteed output for any name) =================
def check_name_override(text):
    cleaned = text.strip()

    m = re.match(r"^আঁর নাম (.+?)[।\.]?$", cleaned)
    if m:
        return f"আমার নাম {m.group(1).strip()}।"

    m = re.match(r"^(তোয়ার|তোর|তোঁয়ার) নাম কি\??$", cleaned)
    if m:
        return "তোমার নাম কি?"

    return None

# ================= mT5 LOADER (lazy, background) =================
_mbart_translator = None
_mbart_loading    = False
_mbart_error      = None
_preprocessor     = None

def _load_mbart_background():
    global _mbart_translator, _mbart_loading, _mbart_error, _preprocessor
    try:
        import torch
        from transformers import AutoTokenizer, MT5ForConditionalGeneration
        from preprocessor import ChittagongPreprocessor
        SAVE_DIR = "chittagong_model"
        if not os.path.exists(SAVE_DIR):
            _mbart_error =  f"{SAVE_DIR}/ not found. Run train.py first."
            return
        device    = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
        model     = MT5ForConditionalGeneration.from_pretrained(SAVE_DIR)
        model.to(device)
        model.eval()
        _mbart_translator = (model, tokenizer, device)
        _preprocessor     = ChittagongPreprocessor("dictionary.csv")
        print("MT5 model loaded successfully.")
    except Exception as e:
        _mbart_error = str(e)
        print(f"MT5 load error: {e}")
    finally:
        _mbart_loading = False

def ensure_mbart():
    global _mbart_loading
    if _mbart_translator is None and not _mbart_loading and _mbart_error is None:
        _mbart_loading = True
        threading.Thread(target=_load_mbart_background, daemon=True).start()

def mbart_translate(text: str) -> str:
    if _mbart_translator is None:
        return None
    import torch
  
    preprocessed = _preprocessor.preprocess(text) if _preprocessor else text
    model, tokenizer, device = _mbart_translator
    inputs = tokenizer(
        "translate Chittagong to Bangla: " + preprocessed,
        return_tensors="pt",
        max_length=96,
        truncation=True
    ).to(device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_length=96,
            num_beams=5,
            length_penalty=1.0,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return tokenizer.decode(generated[0], skip_special_tokens=True)

# ================= DIALECT DETECTION =================
CTG_VOCAB = {
    'অ্যাঁই': 5, 'অ্যাঁর': 5, 'অ্যাঁরে': 5, 'অ্যাঁরা': 5, 'অ্যাঁরার': 5,
    'তুঁই': 5, 'তুঁর': 5, 'তুঁরা': 5,
    'তোঁয়ার': 5, 'তোঁয়ারে': 5, 'তোঁয়ারা': 5, 'তোঁয়ারার': 5, 'তোঁয়াইন': 5,
    'তোঁরে': 4, 'ইতে': 4, 'ইতার': 4, 'ইতারে': 4, 'ইতারা': 4, 'ইতারার': 4,
    'গরে': 4, 'গরি': 4, 'গরা': 3, 'গরিল': 4, 'গরিতে': 4, 'গরিস': 4, 'গরিবে': 4,
    'গম': 4, 'গিল': 4, 'গিয়্যি': 4,
    'হথা': 4, 'হোন': 4, 'হডে': 4, 'হাছে': 4, 'হইলো': 3, 'হইলাম': 3,
    'হইতে': 3, 'হইয়্যে': 4, 'হইয়্যুম': 4, 'হই': 3,
    'অই': 4, 'অইব্যু': 5, 'অইল': 4, 'অইলে': 4, 'অইলদে': 4, 'অইত': 3, 'অয়': 4,
    'লাই': 4, 'লার': 4, 'লগে': 3, 'লইয়্যে': 5, 'লইইয়্যুম': 4,
    'চ্যাঁই': 4, 'চ্যাঁইতে': 4, 'চ্যাঁইলে': 4,
    'যাইব্যু': 5, 'যাইয়্যুম': 5, 'যাইতাম': 4,
    'দিইয়্যি': 4, 'দিয়্যুম': 4, 'দিব্যু': 4, 'দিতি': 4,
    'হাইতে': 4, 'হাইয়্যুম': 4, 'হাই': 3,
    'থাহে': 4, 'থাইতে': 4, 'থাইব': 4, 'থাওন': 3,
    'ফারে': 4, 'ফরে': 4, 'ফড়ি': 3, 'ফইজ্জে': 4,
    'পাইলে': 3, 'পাইয়্যে': 4,
    'রাহি': 3, 'রাহে': 3, 'রাইক্ষুম': 4,
    'দেহা': 4, 'দ্যি': 3,
    'বুজি': 3, 'ধরি': 3, 'তুলি': 3, 'মরি': 3, 'ঘুরি': 3,
    'চলি': 3, 'ছাড়ি': 3,
    'বহুত': 4, 'উজ্ঞো': 5, 'ডঁর': 4,
    'কিল্লাই': 5, 'কিসু': 4, 'ক্যান': 4, 'কেডা': 4, 'কেনে': 3, 'কন': 3,
    'এহন': 4, 'তহন': 4, 'তুন': 4,
    'মনত': 4, 'সমত': 4, 'ঘরত': 4, 'বাড়িত': 4, 'মাজে': 3, 'গাত': 3,
    'মাতাত': 3, 'আঁতত': 3, 'গাছেত': 3, 'তলাত': 3,
    'বেজ্ঞুনে': 5, 'বেজ্ঞুনের': 4,
    'মাইয়্যা': 4, 'মাইয়্যার': 4,
    'ফোয়া': 4, 'ফোয়ার': 4,
    'কুরো': 4, 'বদ্দা': 4, 'বাপ': 3,
    'টিঁয়া': 5, 'হক্কল': 5,
    'এগিন': 4, 'এন': 3, 'এব্বেরে': 4, 'এডে': 3, 'এক্কানা': 4, 'এক্কান': 4,
    'নান': 4, 'নাই': 3, 'নয়া': 3,
    'আজিয়ে': 4, 'হালিয়্যে': 4, 'রাইতে': 3,
    'আইসসিল': 5, 'আইসসে': 4, 'আইব্যু': 4, 'আইস্যু': 4,
    'গেইয়্যে': 4, 'গুসসা': 4,
    'হারাপ': 4, 'দরহার': 3, 'উধে': 3,
    'দন': 3, 'দে': 3, 'দি': 3,
    'বিয়া': 4, 'বৈ': 4, 'আফা': 3,
    'ফাখি': 3, 'ফাইত্ত': 3, 'ফত্তিন': 3,
    'হনঅত্তে': 3, 'হোনদিন': 3, 'গুডাদিন': 3,
    'গফ': 3, 'গর': 3, 'মুক': 3, 'হর': 3,
    'ডর': 3, 'পল': 3, 'দিম': 3,
    'কইয়্যরে': 4, 'ইয়েন': 4, 'ইয়ান': 3,
    'গইজ্জে': 4, 'গইজ্জুম': 4, 'গইজ্জি': 4,
    'চুখ': 3, 'ঠ্যাং': 3, 'আঁত': 3,
    'তঁইলে': 4, 'অনে': 3, 'অনের': 3,
    'ফসন্দো': 3, 'মিক্কে': 4, 'বিতুরে': 3,
    'হাঁই': 3, 'হায়': 3, 'আই': 3,
    'আতিক্কে': 3,
    'গ্যিলে': 3, 'য্যাই': 3, 'যেত্তে': 3, 'যন': 3,
    'ওডে': 3, 'ছোড': 3, 'নিজর': 3,
    'ঘরর': 3, 'গাছর': 3,
    'হানা': 4, 'চিটাংঅর': 3, 'উদ্দি': 3,
    'তোয়ারে': 4, 'তোয়ার': 4, 'তোঁয়ারেরে': 3,
    'হইবে': 3, 'হইবো': 3, 'হতা': 3,
    'যামু': 3, 'খামু': 3, 'আইয়ুম': 3,
    'হনডে': 4, 'হনডেত': 3,
    'ভালা': 3, 'হরাপ': 3,
    'গইজ্জাম': 4, 'ফইজ্জাম': 4,
    'আঁই': 4, 'আঁর': 4, 'আঁরে': 4,
}

CTG_PATTERNS = [
    (r'অ্যাঁ', 5), (r'তুঁ', 5), (r'তোঁ', 5),
    (r'\bআঁ[ইরে]', 5),
    (r'[া-ূ]ব্যু', 5), (r'ইব্যু', 5),
    (r'য়্যুম', 5), (r'য়্যে', 4),
    (r'\bগর[েিলা]', 4),
    (r'উজ্ঞো', 5),
    (r'[\u0980-\u09FF]{2,}ত\b', 3),
    (r'ইয়্যে', 4), (r'হইয়্য', 4), (r'লইয়্য', 4),
    (r'গেইয়্য', 4), (r'চ্যাঁই', 4),
    (r'গইজ্জ', 4), (r'ফইজ্জ', 4),
    (r'িইয়্য', 4), (r'হক্কল', 5),
    (r'\bইত[োরেরা]', 4), (r'কিল্লাই', 5),
    (r'হইবে\s+হতা', 5), (r'\bহতা\b', 3),
    (r'তোয়ার[েরা]?', 4), (r'হনডে', 5),
]

OTHER_DIALECTS = {
    "সিলেটি (সিলেট)": {
        "keywords": ['হেতাইন', 'তাইন', 'লগত', 'আগত', 'হগল', 'ফালাই', 'থুইছি',
                     'মিয়া', 'আফা', 'ভাইজান', 'অইছে', 'লইছি', 'হুনছি',
                     'পাইছি', 'দেইখ্যা', 'আইলাম'],
        "patterns": [r'হেতাইন', r'তাইন\b', r'ইছিলাম'],
        "weight": 1.0,
    },
    "নোয়াখালী (নোয়াখালী/লক্ষ্মীপুর)": {
        "keywords": ['থাউক্কো', 'যাউক্কো', 'হঁইতাম', 'পাইতাম', 'মাইনষে', 'কনকা', 'কিয়ের'],
        "patterns": [r'উক্কো\b', r'উক্কা\b', r'কনকা'],
        "weight": 1.0,
    },
    "বরিশালি (বরিশাল)": {
        "keywords": ['হইবো', 'যাইবো', 'খাইবো', 'আইবো', 'করবা', 'দেখবা',
                     'এমুন', 'হেমুন', 'ওমুন', 'গেছিলাম'],
        "patterns": [r'[আইউ]বো\b', r'এমুন\b', r'হেমুন\b'],
        "weight": 1.0,
    },
    "ময়মনসিংহি (ময়মনসিংহ)": {
        "keywords": ['গেছিনু', 'আছিনু', 'করছিনু', 'এইহানে', 'হোনে', 'কিয়া', 'কিয়ের'],
        "patterns": [r'ছিনু\b', r'ছিনি\b', r'এইহানে'],
        "weight": 1.0,
    },
    "রাজশাহী/বগুড়া (উত্তরবঙ্গ)": {
        "keywords": ['হয়ছে', 'করছো', 'যাচ্ছো', 'মানষে', 'পোলাটা', 'মাইয়াটা'],
        "patterns": [r'ছো\b', r'ছিল\b'],
        "weight": 0.8,
    },
    "খুলনাই (খুলনা/যশোর)": {
        "keywords": ['যাইতাছি', 'করতাছি', 'খাইতাছি', 'হয়্যা', 'গিয়্যা',
                     'দেইখ্যা', 'শুইন্যা'],
        "patterns": [r'তাছি\b', r'তাছে\b'],
        "weight": 1.0,
    },
}

CONFIDENCE_LABELS = {
    "high":   "★★★ নিশ্চিত",
    "medium": "★★☆ সম্ভাব্য",
    "low":    "★☆☆ অনুমান",
}

def detect_dialect(text):
    if not text or not text.strip():
        return None
    text_lower = text.strip()
    tokens     = set(re.findall(r'[\u0980-\u09FF]+', text_lower))
    ctg_score  = 0.0
    ctg_hits   = []
    for token in tokens:
        if token in CTG_VOCAB:
            w = CTG_VOCAB[token]
            ctg_score += w
            ctg_hits.append((token, w))
    for pattern, weight in CTG_PATTERNS:
        if re.search(pattern, text_lower):
            ctg_score += weight
    other_scores = {}
    for dialect, data in OTHER_DIALECTS.items():
        score = 0.0
        for kw in data["keywords"]:
            if kw in text_lower or kw in tokens:
                score += 2.0
        for pat in data["patterns"]:
            if re.search(pat, text_lower):
                score += 1.5
        score *= data["weight"]
        if score > 0:
            other_scores[dialect] = score
    all_scores = {"চাটগাঁইয়া (চট্টগ্রাম)": ctg_score}
    all_scores.update(other_scores)
    best       = max(all_scores, key=all_scores.get)
    best_score = all_scores[best]
    if best_score == 0:
        return None
    total = sum(all_scores.values())
    ratio = best_score / total if total > 0 else 0
    if best_score >= 8 and ratio >= 0.55:
        confidence = "high"
    elif best_score >= 4 or ratio >= 0.4:
        confidence = "medium"
    else:
        confidence = "low"
    sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    runner_up = sorted_scores[1][0] if len(sorted_scores) > 1 and sorted_scores[1][1] > 0 else None
    return {
        "dialect": best,
        "confidence": confidence,
        "confidence_label": CONFIDENCE_LABELS[confidence],
        "score": best_score,
        "runner_up": runner_up,
        "all_scores": all_scores,
        "ctg_hits": sorted(ctg_hits, key=lambda x: x[1], reverse=True)[:5],
    }

# ================= VOICE NORMALIZE =================
def normalize_voice(text):
    text = text.strip()
    
   
    voice_fix = {
        'আই': 'আঁই',
        'আর': 'আঁর',
        'আরে': 'আঁরে',
        'আরা': 'আঁরা',
        'তুই': 'তুঁই',
        'তোয়ার': 'তোঁয়ার',
        'তোমার': 'তোঁয়ার',
        'খাইছোস': 'খাইছস',
        'খাইসোস': 'খাইছস',
        'একখানা': 'এক্কানা',
        'এখানা': 'এক্কানা',
        'আইবো': 'আইব্যু',
        'যাইবো': 'যাইব্যু',
        'চট্টগ্রাম': 'চিটাংএ',
        'চিটাগাং': 'চিটাংএ',
    }
    
    words = text.split()
    result = []
    for word in words:
        clean = word.strip('।,?!')
        punct = word[len(clean):]
        result.append(voice_fix.get(clean, clean) + punct)
    text = ' '.join(result)
    
    rules = {
        "ami": "আঁই", "tumi": "তুঁই", "tui": "তুঁই", "apni": "আপনে",
        "kothay": "হনডে", "kothai": "হনডে", "jabo": "যামু", "jabbo": "যামু",
        "khabo": "খামু", "khabo na": "খামু ন", "na": "ন", "ache": "আছে",
        "nai": "নাই", "koro": "কর", "hoilo": "হইল", "hoise": "হইসে",
        "ajke": "আজিয়ে", "kal": "হালিয্যে", "rat": "রাইত", "kene": "কিল্লাই",
        "valo": "ভালা", "kharap": "হরাপ", "ektu": "এক্কানা", "beshi": "বহুত"
    }
    words      = re.findall(r'[\w\u0980-\u09FF]+|[^\w\u0980-\u09FF\s]|\s+', text)
    normalized = []
    for word in words:
        if word.strip() and not word.isspace():
            clean = re.sub(r'[^\w\u0980-\u09FF]', '', word)
            punct = re.sub(r'[\w\u0980-\u09FF]', '', word)
            normalized.append(rules[clean] + punct if clean in rules else word)
        else:
            normalized.append(word)
    return "".join(normalized)
# ================= SMART MATCH =================
def smart_match(text, reverse=False):
    if not text or text.isspace():
        return ""
    text = text.strip().lower()

    s_map = reverse_sentence_map if reverse else sentence_map
    w_map = reverse_word_map if reverse else word_map

    if not reverse:
        name_result = check_name_override(text)
        if name_result:
            return name_result

    if text in s_map:
        return s_map[text]

    if not reverse:
        matches = difflib.get_close_matches(text, s_map.keys(), n=1, cutoff=0.6)
        if matches:
            return s_map[matches[0]]

    tokens = re.findall(r'[\u0980-\u09FF]+|[^\u0980-\u09FF\s]|\s+', text)
    result = []
    known_count = 0
    total_words = 0

    for token in tokens:
        if not token.strip() or not re.search(r'[\u0980-\u09FF]', token):
            result.append(token)
            continue
        total_words += 1
        clean_token = token.strip().lower()
        if clean_token in w_map:
            result.append(w_map[clean_token])
            known_count += 1
        else:
            wm = difflib.get_close_matches(clean_token, w_map.keys(), n=1, cutoff=0.75)
            if wm:
                result.append(w_map[wm[0]])
                known_count += 1
            else:
                result.append(token)

    dictionary_result = "".join(result)
    coverage = known_count / total_words if total_words > 0 else 0

    if coverage >= 0.5:
        return dictionary_result


    if not reverse and _mbart_translator is not None:
        mbart_result = mbart_translate(text)
        if mbart_result and mbart_result.strip():
            return mbart_result

    return dictionary_result
    
# ================= VOICE RECOGNITION =================
class VoiceHandler:
    def __init__(self):
        self.recognizer                  = sr.Recognizer()
        self.is_recording                = False
        self.recognizer.energy_threshold = 300
        self.recognizer.pause_threshold  = 0.8

    def start_recording(self, status_callback, result_callback, error_callback):
        if self.is_recording:
            error_callback("Already recording", "Already recording...")
            return
        self.is_recording = True
        threading.Thread(
            target=self._record,
            args=(status_callback, result_callback, error_callback),
            daemon=True
        ).start()

    def _record(self, status_callback, result_callback, error_callback):
        try:
            with sr.Microphone() as source:
                status_callback("🎤 বলুন...", "red")
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=8)
                status_callback("🔄 প্রসেসিং...", "orange")
                text        = self.recognizer.recognize_google(audio, language="bn-BD")
                text        = normalize_voice(text)
                translation = smart_match(text)
                status_callback("✅ সম্পন্ন!", "green")
                result_callback(text, translation)
        except sr.WaitTimeoutError:
            error_callback("Timeout", "কোনো কথা বলা হয়নি")
        except sr.UnknownValueError:
            error_callback("Error", "বুঝতে পারিনি, আবার বলুন")
        except sr.RequestError:
            error_callback("Error", "ইন্টারনেট সংযোগ প্রয়োজন")
        except Exception as e:
            error_callback("Error", str(e))
        finally:
            self.is_recording = False

# ================= MAIN APP =================
class TranslatorApp:
    def __init__(self, root):
        self.root                 = root
        self.root.title("CTG → Standard Bangla Translator")
        self.root.geometry("900x860")
        self.root.configure(bg='#f0f0f0')
        self.voice_handler        = VoiceHandler()
        self.history              = []
        self._last_dialect_result = None
        self.show_scores          = False
        self.setup_ui()
        self.setup_shortcuts()
        ensure_mbart()
        self._poll_mbart_status()

    def _poll_mbart_status(self):
        if _mbart_translator is not None:
            self.mbart_status_label.config(
                text="🤖 mT5: ✅ প্রস্তুত — dataset-এর বাইরের শব্দও translate হবে",
                fg="#1a7a3c")
        elif _mbart_error is not None:
            self.mbart_status_label.config(
                text=f"🤖 mT5: ⚠️ {_mbart_error}", fg="#c0392b")
        elif _mbart_loading:
            self.mbart_status_label.config(
                text="🤖 mT5: ⏳ লোড হচ্ছে...", fg="#b07d00")
        self.root.after(2000, self._poll_mbart_status)

    def setup_ui(self):
        tk.Label(self.root,
                 text="চাটগাঁইয়া to Standard বাংলা Translator",
                 font=("Arial", 16, "bold"),
                 bg='#2c3e50', fg='white', pady=12).pack(fill=tk.X)

        main_frame = tk.Frame(self.root, bg='#f0f0f0', padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.mbart_status_label = tk.Label(
            main_frame, text="🤖 mT5: ⏳ লোড হচ্ছে...",
            font=("Arial", 9), bg='#f0f0f0', fg='#b07d00', anchor='w')
        self.mbart_status_label.pack(fill=tk.X, pady=(0, 6))
        self.direction_var = tk.StringVar(value="ctg_to_bn")
        dir_frame = tk.Frame(main_frame, bg='#f0f0f0')
        dir_frame.pack(fill=tk.X, pady=(0, 8))
        tk.Radiobutton(dir_frame, text="চাটগাঁইয়া ➜ বাংলা",
                        variable=self.direction_var, value="ctg_to_bn",
                        bg='#f0f0f0', font=("Arial", 10, "bold"),
                        command=self.update_direction_labels).pack(side=tk.LEFT, padx=(0, 15))
        tk.Radiobutton(dir_frame, text="বাংলা ➜ চাটগাঁইয়া",
                        variable=self.direction_var, value="bn_to_ctg",
                        bg='#f0f0f0', font=("Arial", 10, "bold"),
                        command=self.update_direction_labels).pack(side=tk.LEFT)

        self.input_label = tk.Label(main_frame, text="চাটগাঁইয়া লিখুন:",
                                     font=("Arial", 12, "bold"), bg='#f0f0f0')
        self.input_label.pack(anchor='w', pady=(0, 5))
        self.input_text = tk.Text(main_frame, height=6, font=("Arial", 12),
                                   wrap=tk.WORD, relief=tk.GROOVE, borderwidth=2)
        self.input_text.pack(fill=tk.X, pady=(0, 10))

        btn_frame = tk.Frame(main_frame, bg='#f0f0f0')
        btn_frame.pack(pady=10)
        btn = {"font": ("Arial", 11, "bold"), "padx": 20, "pady": 8, "relief": tk.RAISED}
        self.convert_btn = tk.Button(btn_frame, text="Convert",
                                      command=self.convert, bg='#27ae60', fg='white', **btn)
        self.convert_btn.grid(row=0, column=0, padx=5)
        self.voice_btn = tk.Button(btn_frame, text="🎤 Voice Input",
                                    command=self.voice_input, bg='#3498db', fg='white', **btn)
        self.voice_btn.grid(row=0, column=1, padx=5)
        self.clear_btn = tk.Button(btn_frame, text="Clear",
                                    command=self.clear, bg='#e74c3c', fg='white', **btn)
        self.clear_btn.grid(row=0, column=2, padx=5)

        d_frame = tk.Frame(main_frame, bg='#eaf4fb', relief=tk.GROOVE,
                           borderwidth=2, padx=12, pady=8)
        d_frame.pack(fill=tk.X, pady=(6, 4))
        top_row = tk.Frame(d_frame, bg='#eaf4fb')
        top_row.pack(fill=tk.X)
        tk.Label(top_row, text="🗺️ অঞ্চল শনাক্তকরণ:",
                 font=("Arial", 11, "bold"), bg='#eaf4fb', fg='#1a5276').pack(side=tk.LEFT)
        self.dialect_label = tk.Label(top_row, text="— লিখুন বা ভয়েস দিন —",
                                       font=("Arial", 11), bg='#eaf4fb', fg='#555')
        self.dialect_label.pack(side=tk.LEFT, padx=(8, 0))
        self.dialect_detail = tk.Label(d_frame, text="",
                                        font=("Arial", 10), bg='#eaf4fb', fg='#777', anchor='w')
        self.dialect_detail.pack(fill=tk.X, pady=(2, 0))
        self.dialect_words_label = tk.Label(d_frame, text="",
                                             font=("Arial", 9), bg='#eaf4fb',
                                             fg='#1a7a3c', anchor='w')
        self.dialect_words_label.pack(fill=tk.X)
        self.dialect_score_var = tk.StringVar(value="")
        tk.Label(d_frame, textvariable=self.dialect_score_var,
                 font=("Arial", 9), bg='#eaf4fb', fg='#999',
                 anchor='w', justify=tk.LEFT).pack(fill=tk.X)
        self.score_btn = tk.Button(d_frame, text="▼ বিস্তারিত স্কোর",
                                    font=("Arial", 9), bg='#eaf4fb', fg='#1a5276',
                                    relief=tk.FLAT, cursor='hand2',
                                    command=self.toggle_score_details)
        self.score_btn.pack(anchor='w')

        self.output_label = tk.Label(main_frame, text="Standard বাংলা:",
                                      font=("Arial", 12, "bold"), bg='#f0f0f0')
        self.output_label.pack(anchor='w', pady=(10, 5))
        self.output_text = tk.Text(main_frame, height=6, font=("Arial", 12),
                                    wrap=tk.WORD, relief=tk.GROOVE, borderwidth=2, bg='#fef9e4')
        self.output_text.pack(fill=tk.X, pady=(0, 10))
        self.speak_btn = tk.Button(main_frame, text="🔊 Listen",
                                    command=self.speak_output, bg='#8e44ad', fg='white',
                                    font=("Arial", 10, "bold"), padx=15, pady=5)
        self.speak_btn.pack(anchor='w', pady=(0, 10))

        self.status_label = tk.Label(self.root, text="Ready", fg="blue",
                                      font=("Arial", 10), bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

        hist_frame = tk.Frame(main_frame, bg='#f0f0f0')
        hist_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        tk.Label(hist_frame, text="History (Double-click to reuse):",
                 font=("Arial", 10, "bold"), bg='#f0f0f0').pack(anchor='w')
        scroll = tk.Scrollbar(hist_frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.history_listbox = tk.Listbox(hist_frame, height=5,
                                           font=("Arial", 9), yscrollcommand=scroll.set)
        self.history_listbox.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=self.history_listbox.yview)
        self.history_listbox.bind('<Double-Button-1>', self.load_history)

        stats = (f"📊 Dataset: {len(sentence_map)} sentences, {len(word_map)} words  |  "
                 f"CTG markers: {len(CTG_VOCAB)} words + {len(CTG_PATTERNS)} patterns")
        tk.Label(main_frame, text=stats, font=("Arial", 9), bg='#f0f0f0', fg='gray').pack(pady=5)
        tk.Label(main_frame,
                 text="💡 Ctrl+Enter: Convert | Ctrl+Shift+C: Clear | Ctrl+Shift+V: Voice Input",
                 font=("Arial", 9), bg='#f0f0f0', fg='gray').pack()

    def setup_shortcuts(self):
        self.root.bind('<Control-Return>',  lambda e: self.convert())
        self.root.bind('<Control-Shift-C>', lambda e: self.clear())
        self.root.bind('<Control-Shift-V>', lambda e: self.voice_input())

    def update_status(self, text, color):
        self.root.after(0, lambda: self.status_label.config(text=text, fg=color))

    def show_error(self, title, message):
        self.root.after(0, lambda: messagebox.showerror(title, message))

    def update_dialect_ui(self, text):
        result = detect_dialect(text)
        self._last_dialect_result = result
        if result is None:
            self.dialect_label.config(text="— চেনা যায়নি —", fg='#aaa')
            self.dialect_detail.config(text="")
            self.dialect_words_label.config(text="")
            self.dialect_score_var.set("")
            return
        color_map = {"high": "#1a7a3c", "medium": "#b07d00", "low": "#8e3a00"}
        fg = color_map.get(result["confidence"], "#333")
        self.dialect_label.config(
            text=f"{result['dialect']}   {result['confidence_label']}", fg=fg)
        detail = ""
        if result["runner_up"] and result["confidence"] != "high":
            detail = f"দ্বিতীয় সম্ভাবনা: {result['runner_up']}"
        self.dialect_detail.config(text=detail)
        if result.get("ctg_hits"):
            hits = "চেনা শব্দ: " + "  ".join(f"「{w}」" for w, _ in result["ctg_hits"])
            self.dialect_words_label.config(text=hits)
        else:
            self.dialect_words_label.config(text="")
        self._refresh_score_display()

    def _refresh_score_display(self):
        if not self._last_dialect_result or not self.show_scores:
            self.dialect_score_var.set("")
            return
        lines = []
        for d, score in sorted(self._last_dialect_result["all_scores"].items(),
                                key=lambda x: x[1], reverse=True):
            if score > 0:
                bar = "█" * min(int(score), 20)
                lines.append(f"  {d[:24]:<26} {bar}  ({score:.1f})")
        self.dialect_score_var.set("\n".join(lines))

    def toggle_score_details(self):
        self.show_scores = not self.show_scores
        self.score_btn.config(
            text="▲ স্কোর লুকান" if self.show_scores else "▼ বিস্তারিত স্কোর")
        self._refresh_score_display()

    def convert(self):
        text = self.input_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Warning", "Please enter some text")
            return
        self.output_text.delete("1.0", tk.END)
        self.update_status("🔄 Translating...", "orange")
        reverse = self.direction_var.get() == "bn_to_ctg"

        def do_translate():
            result = smart_match(text, reverse=reverse)
            self.root.after(0, lambda: self._show_result(text, result))

        threading.Thread(target=do_translate, daemon=True).start()

    def update_direction_labels(self):
        if self.direction_var.get() == "bn_to_ctg":
            self.input_label.config(text="বাংলা লিখুন:")
            self.output_label.config(text="চাটগাঁইয়া:")
        else:
            self.input_label.config(text="চাটগাঁইয়া লিখুন:")
            self.output_label.config(text="Standard বাংলা:")
       

    def speak_output(self):
        text = self.output_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Warning", "কোনো টেক্সট নেই শোনানোর জন্য")
            return
        speak_text(text)

    

    def _show_result(self, text, result):
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, result)
        self.add_to_history(text, result)
        self.update_status("✓ Translation complete", "green")
        self.update_dialect_ui(text)

    def voice_input(self):
        self.voice_btn.config(state=tk.DISABLED, text="🎤 Recording...")

        def on_result(text, translation):
            self.root.after(0, lambda: self.update_voice_result(text, translation))
            self.root.after(0, lambda: self.voice_btn.config(
                state=tk.NORMAL, text="🎤 Voice Input"))

        def on_error(title, msg):
            self.show_error(title, msg)
            self.root.after(0, lambda: self.voice_btn.config(
                state=tk.NORMAL, text="🎤 Voice Input"))

        self.voice_handler.start_recording(self.update_status, on_result, on_error)

    def update_voice_result(self, text, translation):
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert(tk.END, text)
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, translation)
        self.add_to_history(text, translation)
        self.update_status("✓ Voice input successful!", "green")
        self.update_dialect_ui(text)

    def clear(self):
        self.input_text.delete("1.0", tk.END)
        self.output_text.delete("1.0", tk.END)
        self.dialect_label.config(text="— লিখুন বা ভয়েস দিন —", fg='#555')
        self.dialect_detail.config(text="")
        self.dialect_words_label.config(text="")
        self.dialect_score_var.set("")
        self._last_dialect_result = None
        self.update_status("Cleared", "blue")

    def add_to_history(self, original, translated):
        ts = datetime.now().strftime("%H:%M:%S")
        self.history.append((ts, original[:40], translated[:40]))
        if len(self.history) > 30:
            self.history.pop(0)
        self.update_history_display()

    def update_history_display(self):
        self.history_listbox.delete(0, tk.END)
        for ts, orig, trans in reversed(self.history):
            self.history_listbox.insert(tk.END, f"[{ts}] {orig} → {trans}")

    def load_history(self, event):
        selection = self.history_listbox.curselection()
        if selection:
            idx = len(self.history) - 1 - selection[0]
            if 0 <= idx < len(self.history):
                _, orig, _ = self.history[idx]
                self.input_text.delete("1.0", tk.END)
                self.input_text.insert(tk.END, orig)
                self.convert()

    def on_closing(self):
        self.root.destroy()

# ================= MAIN =================
if __name__ == "__main__":
    root = tk.Tk()
    app  = TranslatorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()