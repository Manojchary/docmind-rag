import time
import re


class TTLCache:
    def __init__(self, ttl_seconds: int = 180):
        self.ttl = ttl_seconds
        self.items = {}

    @staticmethod
    def normalize(question: str) -> str:
        return re.sub(r"\s+", " ", question.strip().lower())

    def get(self, question: str, corpus_version: str):
        key = (self.normalize(question), corpus_version)
        item = self.items.get(key)
        if not item:
            return None
        expires, value = item
        if expires < time.monotonic():
            self.items.pop(key, None)
            return None
        return value

    def set(self, question: str, corpus_version: str, value):
        self.items[(self.normalize(question), corpus_version)] = (time.monotonic() + self.ttl, value)
