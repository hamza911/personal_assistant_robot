"""
dashboard.py  —  Personal Assistant Robot
==========================================
Drop-in replacement. Called from main_robot.py via:
    dashboard.start_dashboard()
    dashboard.update_status("Idle")
    dashboard.update_battery("72%")

Key fixes
----------
1. Flask runs with threaded=True  → MJPEG/snapshot no longer blocks /data or /
2. ONE dedicated capture thread; all routes just read _latest_jpeg from RAM
3. CAP_PROP_BUFFERSIZE=1 flushes stale hardware frames immediately
4. Browser polls /snapshot with hard cache-buster (most reliable across browsers)
5. /data also returns real Pi CPU temp
6. Status colours cover every state emitted by main_robot.py
7. Camera auto-reconnects if it drops
"""

from flask import Flask, render_template_string, Response, jsonify, request
import cv2, threading, time, base64

# ── Shared state ─────────────────────────────────────────────────────────────
battery_level = "Unknown"
robot_status  = "Idle"
serving_enabled = False
telemetry_messages = []
telemetry_seq = 0
_MAX_TELEMETRY_MESSAGES = 80
_manual_control_callback = None
_state_lock = threading.Lock()

# ── Camera capture thread ─────────────────────────────────────────────────────
_latest_jpeg = None
_frame_lock  = threading.Lock()

def _open_camera():
    for index in range(4):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            print(f"[Camera] opened /dev/video{index}")
            return cap
    print("[Camera] WARNING: no camera found")
    return None

def _capture_loop():
    global _latest_jpeg
    cap = _open_camera()
    params = [cv2.IMWRITE_JPEG_QUALITY, 75]
    while True:
        if cap is None or not cap.isOpened():
            time.sleep(1)
            cap = _open_camera()
            continue
        ok, frame = cap.read()
        if not ok:
            cap.release()
            cap = None
            time.sleep(1)
            continue
        _, buf = cv2.imencode('.jpg', frame, params)
        with _frame_lock:
            _latest_jpeg = buf.tobytes()

threading.Thread(target=_capture_loop, daemon=True, name="cam-capture").start()

# ── Flask ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Personal Assistant Robot</title>
    <link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
    <style>
        *,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
        :root{
            --bg:#0a0d14;--surface:#111620;--surface2:#171d2e;
            --border:rgba(99,179,237,0.12);--border-hi:rgba(99,179,237,0.35);
            --accent:#63b3ed;--accent-dim:rgba(99,179,237,0.15);
            --green:#68d391;--green-dim:rgba(104,211,145,0.15);
            --amber:#f6ad55;--red:#fc8181;
            --text:#e8edf5;--text-muted:#7b8aa0;--text-dim:#4a566a;
            --mono:'Space Mono',monospace;--sans:'DM Sans',sans-serif;--r:12px;
        }
        body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;overflow-x:hidden}
        body::before{content:'';position:fixed;inset:0;
            background-image:linear-gradient(rgba(99,179,237,0.03) 1px,transparent 1px),
                             linear-gradient(90deg,rgba(99,179,237,0.03) 1px,transparent 1px);
            background-size:48px 48px;pointer-events:none;z-index:0}
        .shell{position:relative;z-index:1;max-width:1200px;margin:0 auto;padding:28px 20px}

        /* Header */
        header{display:flex;align-items:center;justify-content:space-between;
               margin-bottom:28px;padding-bottom:20px;border-bottom:1px solid var(--border)}
        .logo{display:flex;align-items:center;gap:14px}
        .icon{width:42px;height:42px;background:var(--accent-dim);border:1px solid var(--border-hi);
              border-radius:10px;display:flex;align-items:center;justify-content:center}
        .icon svg{width:22px;height:22px}
        h1{font-family:var(--mono);font-size:17px;font-weight:700;letter-spacing:-0.3px}
        .sub{font-size:11px;color:var(--text-muted);letter-spacing:.07em;text-transform:uppercase;margin-top:3px}
        .hdr-r{display:flex;align-items:center;gap:12px}
        .badge{display:flex;align-items:center;gap:7px;background:var(--green-dim);
               border:1px solid rgba(104,211,145,.28);border-radius:20px;padding:5px 12px;
               font-family:var(--mono);font-size:10px;color:var(--green);letter-spacing:.09em}
        .pulse{width:7px;height:7px;background:var(--green);border-radius:50%;animation:pulse 2s ease-in-out infinite}
        @keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.35;transform:scale(.75)}}
        .clock{font-family:var(--mono);font-size:13px;color:var(--text-muted);letter-spacing:.04em}

        /* Grid */
        .grid{display:grid;grid-template-columns:1fr 300px;gap:18px;align-items:start}

        /* Card */
        .card{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);overflow:hidden;transition:border-color .2s}
        .card:hover{border-color:var(--border-hi)}
        .card-hdr{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid var(--border)}
        .lbl{font-family:var(--mono);font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--text-muted)}

        /* Camera */
        .cam-wrap{position:relative;background:#050810;min-height:200px}
        .cam-wrap img{display:block;width:100%;aspect-ratio:4/3;object-fit:cover}
        .overlay{position:absolute;inset:0;pointer-events:none}
        .corner{position:absolute;width:18px;height:18px;border-color:var(--accent);border-style:solid;opacity:.55}
        .ctl{top:10px;left:10px;border-width:2px 0 0 2px}
        .ctr{top:10px;right:10px;border-width:2px 2px 0 0}
        .cbl{bottom:10px;left:10px;border-width:0 0 2px 2px}
        .cbr{bottom:10px;right:10px;border-width:0 2px 2px 0}
        .scan{position:absolute;left:0;right:0;height:1px;
              background:linear-gradient(90deg,transparent,rgba(99,179,237,.45),transparent);
              animation:scan 3.5s linear infinite}
        @keyframes scan{0%{top:0}100%{top:100%}}
        .cam-bar{display:flex;align-items:center;justify-content:space-between;
                 padding:8px 12px;background:rgba(5,8,16,.85);
                 font-family:var(--mono);font-size:9px;color:var(--text-dim);letter-spacing:.06em}
        .cam-bar .t{color:var(--accent)}
        #cam-status{font-size:9px}
        #cam-status.ok{color:var(--green)}
        #cam-status.err{color:var(--red)}

        /* Sidebar */
        .sidebar{display:flex;flex-direction:column;gap:14px}
        .stat-box{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);
                  padding:16px 18px;transition:border-color .2s}
        .stat-box:hover{border-color:var(--border-hi)}
        .stat-lbl{font-family:var(--mono);font-size:9px;letter-spacing:.13em;text-transform:uppercase;
                  color:var(--text-muted);margin-bottom:9px}
        .stat-val{font-family:var(--mono);font-size:24px;font-weight:700;letter-spacing:-1px;
                  line-height:1;color:var(--text);transition:color .3s;word-break:break-word}
        .s-idle,.s-listening{color:var(--accent)}
        .s-wake,.s-assistant{color:var(--green)}
        .s-locating,.s-target,.s-moving{color:var(--amber)}
        .s-notfound,.s-error{color:var(--red)}
        .stat-hint{font-size:11px;color:var(--text-muted);margin-top:7px}
        .bat-track{margin-top:10px;height:3px;background:rgba(255,255,255,.07);border-radius:2px;overflow:hidden}
        .bat-fill{height:100%;border-radius:2px;background:var(--green);transition:width .6s ease,background .4s}

        /* Manual Controls */
        .ctrl-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px}
        .ctrl-btn{background:var(--surface2);border:1px solid var(--border-hi);border-radius:10px;color:var(--text);font-family:var(--mono);font-size:13px;font-weight:700;padding:12px 8px;cursor:pointer;transition:transform .08s,background .15s,border-color .15s}
        .ctrl-btn:hover{border-color:var(--accent);background:rgba(99,179,237,.12)}
        .ctrl-btn:active,.ctrl-btn.active{transform:scale(.96);border-color:var(--accent);background:rgba(99,179,237,.16)}
        .ctrl-btn.stop{grid-column:2;background:rgba(252,129,129,.14);border-color:rgba(252,129,129,.35);color:var(--red)}
        .keycap{display:block;font-size:10px;line-height:1;color:var(--accent);margin-bottom:4px;letter-spacing:.08em}
        .serve-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:12px}
        .serve-pill{font-family:var(--mono);font-size:10px;letter-spacing:.08em;border:1px solid var(--border);border-radius:999px;padding:7px 10px;color:var(--amber);background:rgba(246,173,85,.12)}
        .serve-pill.on{color:var(--green);background:var(--green-dim);border-color:rgba(104,211,145,.35)}
        .serve-toggle{border:1px solid var(--border-hi);border-radius:999px;background:var(--accent-dim);color:var(--accent);font-family:var(--mono);font-size:10px;font-weight:700;padding:8px 12px;cursor:pointer}

        /* Health */
        .hgrid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:4px}
        .hi{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:10px 11px}
        .hi-l{font-size:10px;color:var(--text-muted);margin-bottom:5px}
        .hi-v{display:flex;align-items:center;gap:6px;font-family:var(--mono);font-size:10px}
        .dot{width:6px;height:6px;border-radius:50%;background:var(--green);flex-shrink:0}
        .dot.amber{background:var(--amber)}.dot.red{background:var(--red)}.dot.blue{background:var(--accent)}

        /* Log */
        .log-box{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);overflow:hidden}
        .log-body{padding:10px 12px;height:148px;overflow-y:auto;scrollbar-width:thin;scrollbar-color:var(--border) transparent}
        .serial-body{height:126px}
        .lr{display:flex;gap:9px;font-family:var(--mono);font-size:10px;line-height:1.85;animation:fi .25s ease}
        @keyframes fi{from{opacity:0;transform:translateY(3px)}to{opacity:1}}
        .lt{color:var(--text-dim);flex-shrink:0}
        .lm{color:var(--text-muted)}.lm.ok{color:var(--green)}.lm.warn{color:var(--amber)}.lm.info{color:var(--accent)}

        footer{margin-top:24px;padding-top:18px;border-top:1px solid var(--border);
               display:flex;align-items:center;justify-content:space-between;
               font-family:var(--mono);font-size:9px;color:var(--text-dim);letter-spacing:.06em}

        @media(max-width:720px){.grid{grid-template-columns:1fr}.sidebar{flex-direction:row;flex-wrap:wrap}.sidebar>*{flex:1 1 140px}}
    </style>
</head>
<body>
<div class="shell">

    <header>
        <div class="logo">
            <div class="icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="#63b3ed" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="11" width="18" height="11" rx="2"/>
                    <path d="M9 11V8a3 3 0 0 1 6 0v3"/>
                    <circle cx="9" cy="16" r="1" fill="#63b3ed"/>
                    <circle cx="15" cy="16" r="1" fill="#63b3ed"/>
                    <path d="M12 2v2"/>
                </svg>
            </div>
            <div>
                <h1>Personal Assistant Robot</h1>
                <div class="sub">Control &amp; Monitoring Interface</div>
            </div>
        </div>
        <div class="hdr-r">
            <div class="badge"><div class="pulse"></div>LIVE</div>
            <div class="clock" id="clock">--:--:--</div>
        </div>
    </header>

    <div class="grid">
        <!-- Camera -->
        <div class="card">
            <div class="card-hdr">
                <span class="lbl">Camera Feed — Primary</span>
                <span id="cam-status" class="ok">&#9679; ACTIVE</span>
            </div>
            <div class="cam-wrap">
                <img id="cam" alt="camera feed">
                <div class="overlay">
                    <div class="scan"></div>
                    <div class="corner ctl"></div><div class="corner ctr"></div>
                    <div class="corner cbl"></div><div class="corner cbr"></div>
                </div>
            </div>
            <div class="cam-bar">
                <span><span class="t">RES</span> 640x480</span>
                <span><span class="t">FPS</span> <span id="fps">--</span></span>
                <span><span class="t">CODEC</span> JPEG</span>
                <span><span class="t">UP</span> <span id="uptime">00:00:00</span></span>
            </div>
        </div>

        <!-- Sidebar -->
        <div class="sidebar">
            <div class="stat-box">
                <div class="stat-lbl">Robot Status</div>
                <div class="stat-val s-idle" id="sval">Idle</div>
                <div class="stat-hint">Updated: <span id="sup">—</span></div>
            </div>

            <div class="stat-box">
                <div class="stat-lbl">Battery Level</div>
                <div class="stat-val" id="bval">—</div>
                <div class="bat-track"><div class="bat-fill" id="bbar" style="width:0%"></div></div>
                <div class="stat-hint" id="bhint">Awaiting telemetry…</div>
            </div>


            <div class="card" style="padding:14px 16px">
                <div class="lbl">Manual Movement</div>
                <div class="ctrl-grid">
                    <div></div><button class="ctrl-btn hold" data-cmd="forward"><span class="keycap">W</span>▲</button><div></div>
                    <button class="ctrl-btn hold" data-cmd="left"><span class="keycap">A</span>◀</button><button class="ctrl-btn stop" data-cmd="stop">STOP</button><button class="ctrl-btn hold" data-cmd="right"><span class="keycap">D</span>▶</button>
                    <div></div><button class="ctrl-btn hold" data-cmd="backward"><span class="keycap">S</span>▼</button><div></div>
                </div>
                <div class="serve-row">
                    <span class="serve-pill" id="serve-state">SERVING OFF</span>
                    <button class="serve-toggle" id="serve-toggle">TURN ON</button>
                </div>
                <div class="stat-hint">Use W/A/S/D. Release the key to stop. Space stops immediately.</div>
            </div>

            <div class="log-box">
                <div class="card-hdr">
                    <span class="lbl">Arduino Messages</span>
                    <span class="lbl" style="color:#4a566a">SERIAL</span>
                </div>
                <div class="log-body serial-body" id="serial-log"></div>
            </div>

            <div class="card" style="padding:14px 16px">
                <div class="lbl" style="margin-bottom:10px">System Health</div>
                <div class="hgrid">
                    <div class="hi"><div class="hi-l">Network</div><div class="hi-v"><div class="dot blue"></div>Online</div></div>
                    <div class="hi"><div class="hi-l">Camera</div><div class="hi-v"><div class="dot" id="cdot"></div><span id="chealth">Active</span></div></div>
                    <div class="hi"><div class="hi-l">Arduino</div><div class="hi-v"><div class="dot" id="adot"></div><span id="ahealth">Ready</span></div></div>
                    <div class="hi"><div class="hi-l">CPU Temp</div><div class="hi-v"><div class="dot amber"></div><span id="ctemp">—</span></div></div>
                </div>
            </div>

            <div class="log-box">
                <div class="card-hdr">
                    <span class="lbl">Activity Log</span>
                    <span class="lbl" style="color:#4a566a">TERMINAL</span>
                </div>
                <div class="log-body" id="log"></div>
            </div>
        </div>
    </div>

    <footer>
        <span>PAR-OS v3.0 — Raspberry Pi 4 / Ubuntu 22.04</span>
        <span>SESSION <span id="sid">---</span></span>
    </footer>
</div>

<script>
// Clock
(function tick(){document.getElementById('clock').textContent=new Date().toTimeString().slice(0,8);setTimeout(tick,1000)})();

// Uptime
const T0=Date.now();
(function up(){const s=Math.floor((Date.now()-T0)/1000);document.getElementById('uptime').textContent=[Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(n=>String(n).padStart(2,'0')).join(':');setTimeout(up,1000)})();

// Session
document.getElementById('sid').textContent=Math.random().toString(36).slice(2,10).toUpperCase();

// Log
function log(msg,cls='info'){
    const b=document.getElementById('log'),r=document.createElement('div');
    r.className='lr';
    r.innerHTML='<span class="lt">'+new Date().toTimeString().slice(0,8)+'</span><span class="lm '+cls+'">'+msg+'</span>';
    b.appendChild(r);b.scrollTop=b.scrollHeight;
    if(b.children.length>60)b.removeChild(b.firstChild);
}

// Camera snapshot polling — one request at a time, hard cache-buster
const cam=document.getElementById('cam');
let fpsN=0,fpsT=Date.now(),camOk=true,pending=false;
function fetchFrame(){
    if(pending)return;
    pending=true;
    const img=new Image();
    img.onload=function(){
        cam.src=img.src;pending=false;fpsN++;
        if(Date.now()-fpsT>=1000){document.getElementById('fps').textContent=fpsN;fpsN=0;fpsT=Date.now();}
        if(!camOk){
            camOk=true;
            document.getElementById('cam-status').textContent='● ACTIVE';
            document.getElementById('cam-status').className='ok';
            document.getElementById('cdot').className='dot';
            document.getElementById('chealth').textContent='Active';
            log('Camera restored','ok');
        }
        setTimeout(fetchFrame,60);
    };
    img.onerror=function(){
        pending=false;
        if(camOk){
            camOk=false;
            document.getElementById('cam-status').textContent='● ERROR';
            document.getElementById('cam-status').className='err';
            document.getElementById('cdot').className='dot red';
            document.getElementById('chealth').textContent='Error';
            log('Camera lost','warn');
        }
        setTimeout(fetchFrame,1000);
    };
    img.src='/snapshot?t='+Date.now();
}
fetchFrame();


// Manual movement + serving toggle
async function postJSON(url, body){
    const r = await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
    if(!r.ok) throw new Error(await r.text());
    return r.json();
}
function sendControl(cmd, quiet=false){
    postJSON('/control',{command:cmd})
        .then(()=>{if(!quiet)log('Manual → '+cmd,'info');})
        .catch(()=>log('Manual command failed','warn'));
}
function setButtonActive(cmd,on){
    document.querySelectorAll('.ctrl-btn[data-cmd="'+cmd+'"]').forEach(b=>b.classList.toggle('active',on));
}
document.querySelectorAll('.ctrl-btn').forEach(btn=>{
    const cmd=btn.dataset.cmd;
    if(cmd==='stop'){
        btn.addEventListener('click',()=>sendControl('stop'));
        return;
    }
    btn.addEventListener('pointerdown',e=>{e.preventDefault();setButtonActive(cmd,true);sendControl(cmd);});
    const stop=()=>{setButtonActive(cmd,false);sendControl('stop',true);};
    btn.addEventListener('pointerup',stop);
    btn.addEventListener('pointercancel',stop);
    btn.addEventListener('pointerleave',stop);
});

const KEY_CMDS={w:'forward',a:'left',s:'backward',d:'right'};
const activeKeys=new Set();
document.addEventListener('keydown',e=>{
    const tag=(document.activeElement&&document.activeElement.tagName||'').toLowerCase();
    if(tag==='input'||tag==='textarea'||tag==='select')return;
    const key=e.key.toLowerCase();
    if(key===' '){e.preventDefault();activeKeys.clear();document.querySelectorAll('.ctrl-btn.active').forEach(b=>b.classList.remove('active'));sendControl('stop');return;}
    if(!(key in KEY_CMDS))return;
    e.preventDefault();
    if(e.repeat||activeKeys.has(key))return;
    activeKeys.add(key);
    const cmd=KEY_CMDS[key];
    setButtonActive(cmd,true);
    sendControl(cmd);
});
document.addEventListener('keyup',e=>{
    const key=e.key.toLowerCase();
    if(!(key in KEY_CMDS)||!activeKeys.has(key))return;
    e.preventDefault();
    activeKeys.delete(key);
    setButtonActive(KEY_CMDS[key],false);
    sendControl('stop',true);
});
window.addEventListener('blur',()=>{
    if(activeKeys.size){
        activeKeys.clear();
        document.querySelectorAll('.ctrl-btn.active').forEach(b=>b.classList.remove('active'));
        sendControl('stop',true);
    }
});

document.getElementById('serve-toggle').addEventListener('click',()=>{
    const isOn=document.getElementById('serve-state').classList.contains('on');
    postJSON('/serving',{enabled:!isOn}).then(d=>{updateServe(d);log(d.serving_enabled?'Serving enabled':'Serving disabled','info');}).catch(()=>log('Serving toggle failed','warn'));
});
function updateServe(d){
    const pill=document.getElementById('serve-state'),btn=document.getElementById('serve-toggle');
    if(d.serving_enabled){pill.textContent='SERVING ON';pill.classList.add('on');btn.textContent='TURN OFF';}
    else{pill.textContent='SERVING OFF';pill.classList.remove('on');btn.textContent='TURN ON';}
}
fetch('/serving').then(r=>r.json()).then(updateServe).catch(()=>{});

let lastTelemetrySeq=-1;
function renderTelemetry(items){
    const b=document.getElementById('serial-log');
    if(!b)return;
    b.innerHTML='';
    if(!items||!items.length){
        const r=document.createElement('div');
        r.className='lr';
        const t=document.createElement('span');t.className='lt';t.textContent='--:--:--';
        const m=document.createElement('span');m.className='lm';m.textContent='Awaiting Arduino serial messages…';
        r.appendChild(t);r.appendChild(m);b.appendChild(r);return;
    }
    items.forEach(item=>{
        const r=document.createElement('div');r.className='lr';
        const t=document.createElement('span');t.className='lt';t.textContent=item.time||'';
        const m=document.createElement('span');m.className='lm '+(item.level||'info');m.textContent=item.message||'';
        r.appendChild(t);r.appendChild(m);b.appendChild(r);
    });
    b.scrollTop=b.scrollHeight;
}

// Status colour
const SC={'idle':'s-idle','listening':'s-listening','wake word':'s-wake','locating':'s-locating',
          'target':'s-target','moving':'s-moving','assistant':'s-assistant','not found':'s-notfound','error':'s-error'};
function sClass(s){const l=s.toLowerCase();for(const[k,v]of Object.entries(SC))if(l.includes(k))return v;return 's-idle';}

// Poll /data
let lastS=null,lastB=null;
function poll(){
    fetch('/data').then(r=>r.json()).then(d=>{
        document.getElementById('sup').textContent=new Date().toTimeString().slice(0,8);

        const s=d.status,sv=document.getElementById('sval');
        sv.textContent=s;sv.className='stat-val '+sClass(s);
        if(s!==lastS){log('Status → '+s,s.toLowerCase().match(/error|not found/)?'warn':'ok');lastS=s;}

        const bt=d.battery,bn=parseFloat(bt);
        document.getElementById('bval').textContent=bt;
        if(!isNaN(bn)){
            const bar=document.getElementById('bbar');
            bar.style.width=Math.min(bn,100)+'%';
            bar.style.background=bn>50?'#68d391':bn>20?'#f6ad55':'#fc8181';
            document.getElementById('bhint').textContent=bn>50?'Nominal':bn>20?'Moderate — charge soon':'Low — charge now!';
        }
        if(bt!==lastB){log('Battery: '+bt,'info');lastB=bt;}

        const ardOk=bt!=='Unknown'||(d.telemetry&&d.telemetry.length>0);
        document.getElementById('adot').className='dot'+(ardOk?'':' amber');
        document.getElementById('ahealth').textContent=ardOk?'Connected':'No data';

        const serialItems=d.telemetry||[];
        if(d.telemetry_seq!==lastTelemetrySeq){renderTelemetry(serialItems);lastTelemetrySeq=d.telemetry_seq;}

        if(d.serving_enabled!==undefined)updateServe(d);
        if(d.cpu_temp)document.getElementById('ctemp').textContent=d.cpu_temp;
    }).catch(()=>log('Telemetry error','warn'));
}
setInterval(poll,1000);poll();

setTimeout(()=>log('Dashboard online','ok'),500);
setTimeout(()=>log('Camera initialising…','info'),900);
</script>
</body>
</html>
"""

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/data')
def data():
    return jsonify({
        "status":   robot_status,
        "battery":  battery_level,
        "cpu_temp": _read_cpu_temp(),
        "serving_enabled": is_serving_enabled(),
        "telemetry": get_telemetry_messages(),
        "telemetry_seq": get_telemetry_seq(),
    })

@app.route('/snapshot')
def snapshot():
    with _frame_lock:
        jpeg = _latest_jpeg
    if jpeg is None:
        # 1x1 black JPEG fallback so img.onload fires and the loop continues
        black = base64.b64decode(
            '/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsL'
            'DBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/'
            'wAALCAABAAEBAREAAh8A/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAA'
            'AAAAAAAAAAAAAP/2gAIAQEAAT8AVn//2Q==')
        return Response(black, mimetype='image/jpeg',
                        headers={'Cache-Control': 'no-store'})
    return Response(jpeg, mimetype='image/jpeg',
                    headers={'Cache-Control': 'no-store, no-cache, must-revalidate',
                             'Pragma': 'no-cache'})


@app.route('/control', methods=['POST'])
def control():
    payload = request.get_json(silent=True) or {}
    command = str(payload.get('command', '')).strip().lower()
    allowed = {'forward', 'backward', 'left', 'right', 'stop'}
    if command not in allowed:
        return jsonify({'ok': False, 'error': 'invalid command'}), 400
    cb = _manual_control_callback
    if cb is None:
        return jsonify({'ok': False, 'error': 'manual control not registered'}), 503
    try:
        cb(command)
        return jsonify({'ok': True, 'command': command})
    except Exception as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 500

@app.route('/serving', methods=['GET', 'POST'])
def serving():
    global serving_enabled
    stop_requested = False
    if request.method == 'POST':
        payload = request.get_json(silent=True) or {}
        new_value = bool(payload.get('enabled'))
        with _state_lock:
            serving_enabled = new_value
        stop_requested = not new_value
        update_telemetry('Serving ON' if new_value else 'Serving OFF', 'ok' if new_value else 'warn')

    # When serving is switched OFF, stop the drive motors immediately. The
    # main loop also observes this flag and cancels wake-word / approach /
    # Realtime serving as soon as it can.
    if stop_requested and _manual_control_callback is not None:
        try:
            _manual_control_callback('stop')
        except Exception:
            pass
    return jsonify({'serving_enabled': is_serving_enabled()})

# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_cpu_temp():
    for p in ('/sys/class/thermal/thermal_zone0/temp',
              '/sys/devices/virtual/thermal/thermal_zone0/temp'):
        try:
            with open(p) as f:
                return f"{int(f.read().strip()) / 1000:.1f}°C"
        except Exception:
            pass
    return None

# ── Public API ────────────────────────────────────────────────────────────────


def set_manual_control_callback(callback):
    """Register a callback that receives: forward/backward/left/right/stop."""
    global _manual_control_callback
    _manual_control_callback = callback

def set_serving_enabled(enabled: bool):
    global serving_enabled
    with _state_lock:
        serving_enabled = bool(enabled)

def is_serving_enabled():
    with _state_lock:
        return bool(serving_enabled)

def update_telemetry(message, level='info'):
    """Append one Arduino/serial message for the dashboard message block."""
    global telemetry_seq
    msg = str(message).strip()
    if not msg:
        return
    if level not in ('info', 'ok', 'warn'):
        level = 'info'
    with _state_lock:
        telemetry_messages.append({
            'time': time.strftime('%H:%M:%S'),
            'message': msg,
            'level': level,
        })
        if len(telemetry_messages) > _MAX_TELEMETRY_MESSAGES:
            del telemetry_messages[:-_MAX_TELEMETRY_MESSAGES]
        telemetry_seq += 1

def get_telemetry_messages():
    with _state_lock:
        return list(telemetry_messages)

def get_telemetry_seq():
    with _state_lock:
        return telemetry_seq

def get_latest_frame():
    """Return the latest camera frame decoded as BGR for main_robot.py."""
    with _frame_lock:
        jpeg = _latest_jpeg
    if jpeg is None:
        return None
    try:
        import numpy as np
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None

def start_dashboard(host='0.0.0.0', port=5000):
    """Start Flask in a background thread. threaded=True is critical —
    without it the snapshot loop starves /data and the page hangs."""
    def _run():
        app.run(host=host, port=port, debug=False,
                use_reloader=False, threaded=True)
    threading.Thread(target=_run, daemon=True, name="flask-dashboard").start()
    print(f"[Dashboard] http://{host}:{port}")

def update_status(status: str):
    global robot_status
    robot_status = status

def update_battery(value):
    global battery_level
    battery_level = str(value)

