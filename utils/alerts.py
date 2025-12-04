
import time, random
def generate_alerts():
    templates = [
        'Community: Possible pest outbreak reported in sector {s}',
        'Community: Disease symptoms observed in sector {s}',
        'System: Elevated NDVI stress in sector {s}',
        'System: Weather favors pest spread in sector {s}'
    ]
    out = []
    for i in range(6):
        out.append({'id': i, 'timestamp': int(time.time()) - i*600, 'level': random.choice(['info','warning','critical']), 'title': random.choice(templates).format(s=random.randint(1,12))})
    return out
