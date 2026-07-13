import re
import csv
from pathlib import Path


class ChittagongPreprocessor:
    def __init__(self, dictionary_path: str = "dictionary.csv"):
        self.word_map = {}
        self._load_dictionary(dictionary_path)

    def _load_dictionary(self, path: str):
        p = Path(path)
        if not p.exists():
            print(f"[Preprocessor] Warning: {path} not found. Running without dictionary.")
            return

        with open(path, encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    standard_word   = row[0].strip()
                    chittagong_word = row[1].strip()
                    if chittagong_word and standard_word:
                        self.word_map[chittagong_word] = standard_word

        print(f"[Preprocessor] Loaded {len(self.word_map)} dictionary entries.")

    def preprocess(self, text: str) -> str:
        tokens = re.findall(r'[\u0980-\u09FF]+|[^\u0980-\u09FF\s]+|\s+', text)
        result = []
        for token in tokens:
            clean = token.strip()
            if clean in self.word_map:
                result.append(self.word_map[clean])
            else:
                result.append(token)
        return "".join(result)

    def preprocess_batch(self, texts: list) -> list:
        return [self.preprocess(t) for t in texts]