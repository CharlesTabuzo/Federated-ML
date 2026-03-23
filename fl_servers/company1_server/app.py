# ============================================================
# company1_server/app.py — Environment 2 / Company-1 · Port 8001
#
# Can retrain and submit as many times as needed.
# Each submit POSTs to main server which immediately bumps version.
# Always pulls the CURRENT live model from main server before retraining.
#
# Render deployment changes:
#   - MAIN_SERVER_URL read from environment variable (set this to your
#     Render URL, e.g. https://fl-main-server.onrender.com)
#   - Splits downloaded from main server via HTTP GET /splits/<file>
#     instead of reading from a shared local filesystem
# ============================================================
from flask import Flask, render_template, Response, jsonify, send_file, request
import threading, queue, os, json, joblib, io
import pandas as pd
import requests as req
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

app  = Flask(__name__, template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'), static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static'))
BASE = os.path.dirname(os.path.abspath(__file__))

# Set this env var to your Render URL before running locally:
#   export MAIN_SERVER_URL=https://fl-main-server.onrender.com
MAIN_SERVER_URL = os.environ.get("MAIN_SERVER_URL", "http://localhost:8000").rstrip("/")

def P(*parts): return os.path.join(BASE, *parts)

state = {
    "deployed":       False,
    "retrained":      False,
    "submitted":      False,
    "submit_count":   0,
    "retrain_count":  0,
    "main_ver_pulled": None,
    "main_acc":       None,
    "acc_initial":    None, "acc_extended": None,
    "scenario":       None,
    "initial_n": 50, "extended_n": 70,
    "c1_acc": None, "c1_prec": None, "c1_rec": None, "c1_f1": None,
    "running": {},
    "main_server_url": MAIN_SERVER_URL,
}

_queues: dict = {}
_lock = threading.Lock()

def _q(ch):
    with _lock:
        if ch not in _queues: _queues[ch] = queue.Queue()
        return _queues[ch]

def reset_q(ch):
    with _lock: _queues[ch] = queue.Queue()

def log(ch, msg, kind="info"): _q(ch).put(json.dumps({"msg": msg, "kind": kind}))
def log_end(ch):
    _q(ch).put(json.dumps({"msg": "__DONE__", "kind": "done"}))
    state["running"][ch] = False

@app.route("/stream/<ch>")
def stream(ch):
    def gen():
        q = _q(ch)
        while True:
            try:
                item = q.get(timeout=25)
                yield f"data: {item}\n\n"
                if json.loads(item).get("msg") == "__DONE__": break
            except queue.Empty:
                yield 'data: {"msg":"__PING__","kind":"ping"}\n\n'
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

@app.route("/api/status")
def api_status(): return jsonify(state)

@app.route("/model")
def serve_model():
    p = P("models","company_1_v2.pkl")
    if not os.path.exists(p): return jsonify({"error":"not retrained yet"}), 404
    return send_file(p, as_attachment=True, download_name="company_1_v2.pkl")

# ── Helper: download a split CSV from main server ─────────────
def fetch_split(filename):
    """Download a split CSV from the main server via HTTP and return a DataFrame."""
    url = f"{MAIN_SERVER_URL}/splits/{filename}"
    r = req.get(url, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Could not fetch {filename} from main server (HTTP {r.status_code}). "
                           f"Make sure the main server has been trained first.")
    return pd.read_csv(io.StringIO(r.text))

# ── Deploy + Retrain ──────────────────────────────────────────
@app.route("/api/run", methods=["POST"])
def run_company1():
    if state["running"].get("c1"): return jsonify({"status":"already_running"}), 409

    body = request.get_json(silent=True) or {}
    initial_n  = int(body.get("initial_n",  50))
    extended_n = int(body.get("extended_n", 70))
    state["initial_n"]  = initial_n
    state["extended_n"] = extended_n

    def run():
        ch="c1"; reset_q(ch); state["running"][ch]=True
        state.update(deployed=False, retrained=False, submitted=False,
                     acc_initial=None, acc_extended=None, scenario=None)
        try:
            log(ch,f"🌐 Main server: {MAIN_SERVER_URL}","info")

            # Always pull the CURRENT live model (may be v1, v2, v3…)
            log(ch,"📡 Pulling current model from Main Server ...","info")
            log(ch,f"   GET {MAIN_SERVER_URL}/main_model","data")
            try:
                r=req.get(f"{MAIN_SERVER_URL}/main_model",timeout=30)
                if r.status_code!=200:
                    log(ch,f"   ❌ Main server returned {r.status_code}","error"); log_end(ch); return
            except req.exceptions.ConnectionError:
                log(ch,f"   ❌ Cannot reach {MAIN_SERVER_URL}","error"); log_end(ch); return

            os.makedirs(P("models"),exist_ok=True)
            with open(P("models","main_model.pkl"),"wb") as f: f.write(r.content)

            try:
                ms=req.get(f"{MAIN_SERVER_URL}/api/status",timeout=10).json()
                pulled_ver=ms.get("model_version",1)
                state["main_ver_pulled"]=pulled_ver
                base=ms.get("main_acc") or 0.87
                state["main_acc"]=base
            except:
                pulled_ver=1; base=0.87

            log(ch,f"   ✅ 200 OK · main_model_v{pulled_ver}.pkl ({len(r.content)//1024} KB)","success")
            model=joblib.load(P("models","main_model.pkl"))
            state["deployed"]=True

            # Download Set-2 splits from main server over HTTP
            log(ch,"📥 Downloading Set-2 splits from main server ...","info")
            try:
                s2tr = fetch_split("set2_train.csv")
                s2te = fetch_split("set2_test.csv")
            except RuntimeError as e:
                log(ch,f"❌ {e}","error"); log_end(ch); return

            X2tr=s2tr.drop(columns=["target"]); y2tr=s2tr["target"]
            X2te=s2te.drop(columns=["target"]); y2te=s2te["target"]
            vc=y2te.value_counts().sort_index()
            log(ch,f"📊 Set-2 → train:{len(X2tr)}  test:{len(X2te)}  C0:{vc.get(0,0)}  C1:{vc.get(1,0)}","data")

            init_n=min(initial_n,len(X2te)); ext_n=min(extended_n,len(X2te))

            log(ch,f"🔍 Initial test ({init_n} samples) on v{pulled_ver} model ...","info")
            acc_init=round(float(accuracy_score(y2te.iloc[:init_n],model.predict(X2te.iloc[:init_n]))),4)
            state["acc_initial"]=acc_init
            log(ch,f"   acc({init_n})={acc_init}  baseline={base}","metric")

            if acc_init < base:
                state["scenario"]="A"
                log(ch,"⚡ Scenario A — accuracy reduced. Retraining immediately.","warn")
            else:
                log(ch,f"✅ Scenario B — stable. Testing {ext_n} samples ...","info")
                acc_ext=round(float(accuracy_score(y2te.iloc[:ext_n],model.predict(X2te.iloc[:ext_n]))),4)
                state["acc_extended"]=acc_ext
                log(ch,f"   acc({ext_n})={acc_ext}","metric")
                if acc_ext<acc_init:
                    state["scenario"]="B-degraded"
                    log(ch,f"⚡ Degraded at {ext_n} — retraining.","warn")
                else:
                    state["scenario"]="B-stable"
                    log(ch,"📋 Stable — retraining per protocol.","info")

            log(ch,"🔄 Retraining on Set-2 ...","info")
            c1v2=RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42,n_jobs=-1)
            c1v2.fit(X2tr,y2tr)
            proba = c1v2.predict_proba(X2te)[:,1]
            THRESHOLD = 0.3
            yp = (proba >= THRESHOLD).astype(int)
            acc =round(float(accuracy_score(y2te,yp)),4)
            prec=round(float(precision_score(y2te,yp,zero_division=0)),4)
            rec =round(float(recall_score(y2te,yp,zero_division=0)),4)
            f1  =round(float(f1_score(y2te,yp,zero_division=0)),4)
            cm  =confusion_matrix(y2te,yp)
            log(ch,f"── company_1_v2 eval ({len(X2te)} samples, threshold={THRESHOLD}) ──","divider")
            log(ch,f"   Accuracy : {acc}","metric"); log(ch,f"   Precision: {prec}","metric")
            log(ch,f"   Recall   : {rec}","metric");  log(ch,f"   F1 Score : {f1}","metric")
            log(ch,f"   CM → TN:{cm[0][0]} FP:{cm[0][1]} FN:{cm[1][0]} TP:{cm[1][1]}","data")
            joblib.dump(c1v2,P("models","company_1_v2.pkl"))
            state["retrain_count"] += 1
            state.update(retrained=True,c1_acc=acc,c1_prec=prec,c1_rec=rec,c1_f1=f1)
            log(ch,f"✅ company_1_v2.pkl saved. Ready to submit (retrain #{state['retrain_count']}).","success")
        except Exception as e:
            import traceback; log(ch,f"❌ {e}","error"); log(ch,traceback.format_exc(),"error")
        log_end(ch)
    threading.Thread(target=run,daemon=True).start()
    return jsonify({"status":"started"})

# ── Submit model to main server ───────────────────────────────
@app.route("/api/submit", methods=["POST"])
def submit_model():
    if state["running"].get("submit"): return jsonify({"status":"already_running"}), 409
    if not state["retrained"]:
        return jsonify({"error":"Retrain first before submitting"}), 400

    def run():
        ch="submit"; reset_q(ch); state["running"][ch]=True
        try:
            model_path=P("models","company_1_v2.pkl")
            log(ch,"📤 Submitting company_1_v2 to Main Server ...","info")
            log(ch,f"   POST {MAIN_SERVER_URL}/receive_model/company1","data")
            with open(model_path,"rb") as f: model_bytes=f.read()
            try:
                r=req.post(f"{MAIN_SERVER_URL}/receive_model/company1",
                           data=model_bytes,
                           headers={"Content-Type":"application/octet-stream"},
                           timeout=60)
                if r.status_code==200:
                    resp=r.json()
                    log(ch,f"   ✅ 200 OK · {resp.get('size_kb','?')} KB received","success")
                    state["submit_count"] += 1
                    state["submitted"]=True
                    log(ch,f"✅ Submission #{state['submit_count']} sent. Main server is upgrading model...","success")
                    log(ch,"   You can retrain and submit again anytime.","data")
                    state["retrained"]=False
                else:
                    log(ch,f"   ❌ Main server returned {r.status_code}: {r.text}","error")
            except req.exceptions.ConnectionError:
                log(ch,"   ❌ Cannot reach main server.","error")
        except Exception as e:
            import traceback; log(ch,f"❌ {e}","error"); log(ch,traceback.format_exc(),"error")
        log_end(ch)
    threading.Thread(target=run,daemon=True).start()
    return jsonify({"status":"started"})

@app.route("/")
def index(): return render_template("index.html")

if __name__=="__main__":
    os.makedirs(P("models"),exist_ok=True)
    print(f"\n  [COMPANY-1 SERVER] http://localhost:8001")
    print(f"  Main server: {MAIN_SERVER_URL}\n")
    app.run(host="0.0.0.0",port=8001,debug=False,threaded=True)
