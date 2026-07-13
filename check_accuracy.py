"""
Chittagong -> Bangla Translator Accuracy Checker
--------------------------------------------------
এই script main.py-এর মতোই dictionary + sentence-map + mT5 model
ব্যবহার করে translation করে, তারপর তোমার দেওয়া সঠিক answer-এর সাথে
মিলিয়ে accuracy আর BLEU score বের করে।

চালানোর আগে:
1. এই ফাইলটা main.py, model.py, preprocessor.py, dictionary.csv এর
   একই ফোল্ডারে রাখো (D:\\idp project এর ভেতরে)
2. test_set.csv বানাও এই ফরম্যাটে (header সহ):
       chittagong,correct_bangla
       তুঁই কি খাইছস?,তুই কি খেয়েছিস?
       ...
3. রান করো:  python check_accuracy.py
"""

import csv
import os
import re
import difflib
import sys

# ================= CONFIG =================
TEST_SET_PATH = "test_set.csv"
DICT_PATH     = "dictionary.csv"
SENTENCE_DATASETS = ["dictionary.csv", "Dataset_Chittagong_2.0.csv"]
MODEL_DIR     = "chittagong_model"
COVERAGE_THRESHOLD = 0.8   # main.py-এর সাথে মিলিয়ে রাখো
# ============================================


def load_data():
    word_map = {}
    sentence_map = {}
    for file_name in SENTENCE_DATASETS:
        if not os.path.exists(file_name):
            continue
        with open(file_name, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            first_row = next(reader, None)
            if first_row and len(first_row) >= 2:
                bn, ctg = first_row[0].strip(), first_row[1].strip().lower()
                if ctg and bn and not ctg.startswith('chittagong'):
                    sentence_map[ctg] = bn
                    if len(ctg.split()) == 1:
                        word_map[ctg] = bn
            for row in reader:
                if len(row) >= 2:
                    bn, ctg = row[0].strip(), row[1].strip().lower()
                    if ctg and bn:
                        sentence_map[ctg] = bn
                        if len(ctg.split()) == 1:
                            word_map[ctg] = bn
    return word_map, sentence_map


def try_load_model():
    """mT5 model লোড করার চেষ্টা করে; ব্যর্থ হলে None, None, None ফেরত দেয়।"""
    try:
        import torch
        from transformers import AutoTokenizer, MT5ForConditionalGeneration
        from preprocessor import ChittagongPreprocessor

        if not os.path.exists(MODEL_DIR):
            print(f"[Warning] {MODEL_DIR}/ পাওয়া যায়নি — শুধু dictionary দিয়ে টেস্ট হবে।")
            return None, None, None

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = MT5ForConditionalGeneration.from_pretrained(MODEL_DIR)
        model.to(device)
        model.eval()
        preprocessor = ChittagongPreprocessor(DICT_PATH)
        print("mT5 model লোড সফল হয়েছে।\n")
        return (model, tokenizer, device), preprocessor, torch
    except Exception as e:
        print(f"[Warning] mT5 model লোড ব্যর্থ: {e} — শুধু dictionary দিয়ে টেস্ট হবে।")
        return None, None, None


def mbart_translate(text, mt5_bundle, preprocessor, torch_module):
    model, tokenizer, device = mt5_bundle
    preprocessed = preprocessor.preprocess(text) if preprocessor else text
    inputs = tokenizer(
        "translate Chittagong to Bangla: " + preprocessed,
        return_tensors="pt", max_length=96, truncation=True
    ).to(device)
    with torch_module.no_grad():
        generated = model.generate(
            **inputs, max_length=96, num_beams=5,
            length_penalty=1.0, early_stopping=True, no_repeat_ngram_size=3,
        )
    return tokenizer.decode(generated[0], skip_special_tokens=True)


def smart_match(text, word_map, sentence_map, mt5_bundle, preprocessor, torch_module):
    text = text.strip().lower()

    if text in sentence_map:
        return sentence_map[text], "sentence_map"

    matches = difflib.get_close_matches(text, sentence_map.keys(), n=1, cutoff=0.6)
    if matches:
        return sentence_map[matches[0]], "fuzzy_sentence"

    tokens = re.findall(r'[\u0980-\u09FF]+|[^\u0980-\u09FF\s]|\s+', text)
    result, known_count, total_words = [], 0, 0
    for token in tokens:
        if not token.strip() or not re.search(r'[\u0980-\u09FF]', token):
            result.append(token)
            continue
        total_words += 1
        clean_token = token.strip().lower()
        if clean_token in word_map:
            result.append(word_map[clean_token])
            known_count += 1
        else:
            wm = difflib.get_close_matches(clean_token, word_map.keys(), n=1, cutoff=0.75)
            if wm:
                result.append(word_map[wm[0]])
                known_count += 1
            else:
                result.append(token)

    dictionary_result = "".join(result)
    coverage = known_count / total_words if total_words > 0 else 0

    if coverage >= COVERAGE_THRESHOLD:
        return dictionary_result, f"dictionary({coverage:.0%})"

    if mt5_bundle is not None:
        mt5_result = mbart_translate(text, mt5_bundle, preprocessor, torch_module)
        if mt5_result and mt5_result.strip():
            return mt5_result, "mT5"

    return dictionary_result, f"dictionary_fallback({coverage:.0%})"


def simple_char_similarity(a, b):
    """sacrebleu না থাকলে fallback হিসেবে সাধারণ similarity ব্যবহার হবে।"""
    return difflib.SequenceMatcher(None, a, b).ratio()


def main():
    if not os.path.exists(TEST_SET_PATH):
        print(f"'{TEST_SET_PATH}' পাওয়া যায়নি। test_set_template.csv থেকে কপি করে "
              f"'{TEST_SET_PATH}' নাম দিয়ে ভরে ফেলো, তারপর আবার রান করো।")
        sys.exit(1)

    word_map, sentence_map = load_data()
    print(f"Dataset: {len(sentence_map)} sentences, {len(word_map)} words\n")

    mt5_bundle, preprocessor, torch_module = try_load_model()

    try:
        import evaluate
        bleu_metric = evaluate.load("sacrebleu")
        use_bleu = True
    except Exception:
        bleu_metric = None
        use_bleu = False
        print("[Info] 'evaluate'/'sacrebleu' পাওয়া যায়নি — এর বদলে সাধারণ "
              "character-similarity স্কোর দেখানো হবে।\n")

    rows = []
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    exact_match = 0
    total_score = 0.0
    predictions, references = [], []

    print(f"{'ইনপুট':<30} {'প্রত্যাশিত':<25} {'পাওয়া গেছে':<25} {'source':<20} {'মিল'}")
    print("-" * 120)

    for row in rows:
        src = row["chittagong"].strip()
        expected = row["correct_bangla"].strip()
        predicted, source = smart_match(src, word_map, sentence_map, mt5_bundle, preprocessor, torch_module)

        is_exact = predicted.strip() == expected.strip()
        if is_exact:
            exact_match += 1

        sim = simple_char_similarity(predicted, expected)
        total_score += sim

        predictions.append(predicted)
        references.append([expected])

        mark = "✅" if is_exact else ("〜" if sim > 0.6 else "❌")
        print(f"{src[:28]:<30} {expected[:23]:<25} {predicted[:23]:<25} {source:<20} {mark}")

    n = len(rows)
    print("\n" + "=" * 60)
    print(f"মোট টেস্ট বাক্য: {n}")
    print(f"Exact-match accuracy: {exact_match}/{n} = {exact_match / n * 100:.1f}%")
    print(f"গড় character-similarity: {total_score / n * 100:.1f}%")

    if use_bleu:
        bleu_result = bleu_metric.compute(predictions=predictions, references=references)
        print(f"BLEU score: {bleu_result['score']:.2f}")

    print("=" * 60)


if __name__ == "__main__":
    main()
