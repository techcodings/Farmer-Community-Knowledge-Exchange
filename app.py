
from flask import Flask, render_template, jsonify, request, send_from_directory
import os, time, json
from data.synthetic_community import SyntheticCommunity
from utils.storage import save_observation, list_observations, save_comment
from utils.alerts import generate_alerts

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_DIR

community = SyntheticCommunity(seed=42, n_locations=12)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/events')
def api_events():
    # Return recent community events and NDVI overlays (synthetic)
    events = list_observations(limit=200)
    overlays = community.get_ndvi_overlays()
    alerts = generate_alerts()
    return jsonify({'timestamp': int(time.time()), 'events': events, 'overlays': overlays, 'alerts': alerts})

@app.route('/api/submit', methods=['POST'])
def api_submit():
    # Accept JSON or multipart (with image)
    try:
        if 'file' in request.files:
            f = request.files['file']
            fname = f.filename
            path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
            f.save(path)
            data = request.form.to_dict()
            data['image'] = fname
        else:
            data = request.json or {}
        # minimal validation
        obs = {
            'id': int(time.time()*1000),
            't': int(time.time()),
            'lat': float(data.get('lat', community.random_lat())),
            'lon': float(data.get('lon', community.random_lon())),
            'text': data.get('text',''),
            'image': data.get('image',None),
            'tags': data.get('tags', '').split(',') if isinstance(data.get('tags',''), str) else data.get('tags', []),
            'comments': []
        }
        save_observation(obs)
        return jsonify({'status':'ok','obs':obs}), 201
    except Exception as e:
        return jsonify({'status':'error','error': str(e)}), 500

@app.route('/api/comment', methods=['POST'])
def api_comment():
    body = request.json or {}
    obs_id = body.get('obs_id')
    comment = body.get('comment')
    if not obs_id or not comment:
        return jsonify({'status':'bad_request'}), 400
    save_comment(obs_id, {'t': int(time.time()), 'text': comment})
    return jsonify({'status':'ok'})

@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/api/health')
def health():
    return jsonify({'status':'ok','time': int(time.time())})

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
