
import json, os, threading
LOCK = threading.Lock()
DATA_FILE = os.path.join(os.path.dirname(__file__), '..', 'data', 'observations.json')

def _read():
    try:
        with LOCK:
            if not os.path.exists(DATA_FILE):
                return []
            with open(DATA_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        return []

def _write(items):
    with LOCK:
        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)

def save_observation(obs):
    items = _read()
    items.insert(0, obs)
    _write(items)

def list_observations(limit=100):
    items = _read()
    return items[:limit]

def save_comment(obs_id, comment):
    items = _read()
    for it in items:
        if it.get('id') == obs_id:
            it.setdefault('comments', []).append(comment)
            break
    _write(items)
