const map = L.map('map').setView([23.6850,90.3563], 7);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19}).addTo(map);

const feed = document.getElementById('feed');
const thread = document.getElementById('thread');
const alertsList = document.getElementById('alerts');
const refreshBtn = document.getElementById('refresh');
const postForm = document.getElementById('postForm');
const tagChartCtx = document.getElementById('tagChart').getContext('2d');
let tagChart = null;
let markers = [];

async function fetchEvents(){
  const res = await fetch('/api/events');
  const payload = await res.json();
  // map overlays (NDVI) - draw simple circles for overlays
  markers.forEach(m=>map.removeLayer(m)); markers = [];
  (payload.overlays || []).forEach(o=>{
    const c = L.circle([o.lat,o.lon], {radius: o.radius, color: o.color, fillOpacity:0.2}).addTo(map);
    markers.push(c);
  });
  // feed
  feed.innerHTML='';
  (payload.events || []).slice(0,80).forEach(e=>{
    const div = document.createElement('div');
    div.className='item';
    div.innerHTML = `<b>${new Date(e.t*1000).toLocaleString()}</b><br/>${e.text || ''}<br/>Tags: ${ (e.tags||[]).join(', ') } ${ e.image? '<br/><img src="/uploads/'+e.image+'" style="max-width:180px;margin-top:8px"/>' : '' }`;
    // comment box
    const cbox = document.createElement('div'); cbox.innerHTML = '<input placeholder="comment" /><button>Post</button>';
    const inp = cbox.querySelector('input'); const btn = cbox.querySelector('button');
    btn.addEventListener('click', ()=>{
      const comment = inp.value.trim(); if(!comment) return;
      fetch('/api/comment', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({obs_id: e.id, comment})}).then(()=>{ inp.value=''; alert('Comment posted'); });
    });
    div.appendChild(cbox);
    feed.appendChild(div);
  });
  // alerts
  alertsList.innerHTML='';
  (payload.alerts || []).forEach(a=>{ const li=document.createElement('li'); li.innerText = `${new Date(a.timestamp*1000).toLocaleString()} - ${a.title}`; alertsList.appendChild(li); });
  // tag analytics
  const tagCounts = {};
  (payload.events || []).forEach(e=>{ (e.tags||[]).forEach(t=>{ tagCounts[t] = (tagCounts[t]||0) + 1; }) });
  const labels = Object.keys(tagCounts); const data = labels.map(l=> tagCounts[l]);
  if(tagChart) tagChart.destroy();
  tagChart = new Chart(tagChartCtx, {type:'bar', data:{labels, datasets:[{label:'Tag count', data}]}, options:{responsive:true}});
}

postForm.addEventListener('submit', async (ev)=>{
  ev.preventDefault();
  const text = document.getElementById('obsText').value;
  const tags = document.getElementById('obsTags').value;
  const lat = document.getElementById('obsLat').value;
  const lon = document.getElementById('obsLon').value;
  const fileInput = document.getElementById('obsImage');
  const form = new FormData();
  form.append('text', text);
  form.append('tags', tags);
  if(lat) form.append('lat', lat);
  if(lon) form.append('lon', lon);
  if(fileInput && fileInput.files && fileInput.files.length>0) form.append('file', fileInput.files[0]);
  const res = await fetch('/api/submit', {method:'POST', body: form});
  if(res.status===201){ alert('Observation submitted'); postForm.reset(); fetchEvents(); }
  else { alert('Submit failed'); }
});

refreshBtn.addEventListener('click', ()=>fetchEvents());
// initial load
fetchEvents();
setInterval(fetchEvents, 10000);
