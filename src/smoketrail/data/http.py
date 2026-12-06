import hashlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import time
from threading import Lock
import requests
from smoketrail.settings import RAW

_openaq_lock = Lock()
_openaq_next_request = 0.0

def pace_openaq():
    global _openaq_next_request
    with _openaq_lock:
        time.sleep(max(0, _openaq_next_request - time.monotonic()))
        _openaq_next_request = time.monotonic() + 1.9

class SourceError(RuntimeError):
    pass

def fetch(source, url, identity, parse, *, params=None, headers=None):
    key = hashlib.sha256(repr(identity).encode()).hexdigest()
    cache = RAW / source / key
    if cache.is_file():
        return parse(cache.read_text(encoding='utf-8'))
    for retry in range(6):
        delay = 2 ** retry
        try:
            if source == 'openaq':
                pace_openaq()
            response = requests.get(url, params=params, headers=headers, timeout=(15, 120))
        except requests.RequestException:
            response = None
        if response is not None:
            if response.ok:
                try:
                    result = parse(response.text)
                except (ValueError, KeyError) as exc:
                    raise SourceError(f'{source}: invalid response ({type(exc).__name__})') from None
                cache.parent.mkdir(parents=True, exist_ok=True)
                temp = cache.with_suffix('.tmp')
                temp.write_text(response.text, encoding='utf-8')
                temp.replace(cache)
                return result
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                raise SourceError(f'{source}: HTTP {response.status_code}')
            retry_after = response.headers.get('Retry-After', '') or (response.headers.get('x-ratelimit-reset', '') if response.status_code == 429 else '')
            if retry_after.isdigit():
                seconds = int(retry_after)
                delay = max(delay, seconds - time.time() if seconds > 1000000000 else seconds)
            elif retry_after:
                delay = max(delay, (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds())
        if retry < 5:
            time.sleep(delay)
    status = response.status_code if response is not None else 'connection failed'
    raise SourceError(f'{source}: retries exhausted ({status})')
