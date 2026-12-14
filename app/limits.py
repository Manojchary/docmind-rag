import hashlib
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, limit: int = 30, window_seconds: int = 60):
        self.limit = limit
        self.window = window_seconds
        self.requests = defaultdict(deque)

    def allow(self, client_ip: str, optional_key: str = "") -> bool:
        identity = hashlib.sha256(f"{client_ip}:{optional_key}".encode()).hexdigest()
        now = time.monotonic()
        events = self.requests[identity]
        while events and events[0] <= now - self.window:
            events.popleft()
        if len(events) >= self.limit:
            return False
        events.append(now)
        return True
