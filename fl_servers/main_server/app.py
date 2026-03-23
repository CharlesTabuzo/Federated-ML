# ============================================================
# main_server/app.py — Environment 1 · Port 8000
#
# Version logic:
#   v1       = initial main_model after Step 1&2
#   v2       = FedAvg(v1, first company submission)
#   v3       = FedAvg(v2, next company submission)
#   v4, v5…  = every subsequent submission from either company
#
# Each POST to /receive_model/<company> immediately triggers
# FedAvg with whatever the CURRENT live model is.
#
# Render deployment changes:
#   - PORT read from environment (Render sets this automatically)
#   - GET /splits/<filename> endpoint added so company servers
#     can download split CSVs over HTTP (no shared filesystem)
#   - _auto_train() uses the correct local port via PORT env var
# ============================================================
from flask import Flask, render_template, Response, jsonify, send_file, request
import threading, queue, os, json, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

app  = Flask(__name__, template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'), static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static'))
BASE = os.path.dirname(os.path.abspath(__file__))

def P(*parts): return os.path.join(BASE, *parts)

PORT = int(os.environ.get("PORT", 8000))

state = {
    "main_trained":  False,
    "model_version": 0,
    "aggregating":   False,
    "main_acc":  None, "main_prec": None, "main_rec": None, "main_f1": None,
    "v2_acc":    None, "v2_prec":   None, "v2_rec":   None, "v2_f1":   None,
    "split_summary": None,
    "running": {},
    "history": [],
}

_queues: dict = {}
_lock  = threading.Lock()
_agg_lock = threading.Lock()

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

# ── Serve CURRENT live model to companies ─────────────────────
@app.route("/main_model")
def serve_main_model():
    if not state["main_trained"]:
        return jsonify({"error": "main model not trained yet"}), 404
    p = P("models","main_model.pkl")
    if not os.path.exists(p):
        return jsonify({"error": "model file missing from disk"}), 404
    ver = state.get("model_version", 1)
    return send_file(p, as_attachment=True, download_name=f"main_model_v{ver}.pkl")

# ── Serve split CSVs to company servers over HTTP ─────────────
# This replaces the old shared-filesystem approach.
# Company servers call GET /splits/set2_train.csv etc.
@app.route("/splits/<filename>")
def serve_split(filename):
    allowed = {
        "set1_train.csv", "set1_test.csv",
        "set2_train.csv", "set2_test.csv",
        "set3_train.csv", "set3_test.csv",
    }
    if filename not in allowed:
        return jsonify({"error": "not found"}), 404
    p = P("splits", filename)
    if not os.path.exists(p):
        return jsonify({"error": "splits not ready — train first"}), 404
    return send_file(p, as_attachment=False, mimetype="text/csv")

# ─────────────────────────────────────────────────────────────
# Receive & immediately aggregate with current model
# ─────────────────────────────────────────────────────────────
@app.route("/receive_model/<company>", methods=["POST"])
def receive_model(company):
    if company not in ("company1","company2"):
        return jsonify({"error":"unknown company"}), 400
    if not state["main_trained"]:
        return jsonify({"error":"main model not trained yet"}), 400

    data = request.get_data()
    if not data: return jsonify({"error":"no model data"}), 400

    os.makedirs(P("models"), exist_ok=True)
    fname_in = f"incoming_{company}.pkl"
    with open(P("models", fname_in), "wb") as f: f.write(data)

    threading.Thread(
        target=run_fedavg,
        args=(company, fname_in),
        daemon=True
    ).start()

    return jsonify({"status":"received","company":company,"size_kb":len(data)//1024})

# ─────────────────────────────────────────────────────────────
# FedAvg: current_model + incoming → new version
# ─────────────────────────────────────────────────────────────
def run_fedavg(company, fname_in):
    with _agg_lock:
        ch = "aggregate"
        state["running"][ch] = True
        state["aggregating"]  = True
        cur_ver = state["model_version"]
        new_ver = cur_ver + 1
        label   = "Company-1" if company == "company1" else "Company-2"

        try:
            log(ch, f"{'─'*52}", "divider")
            log(ch, f"📨 Received from {label} → starting FedAvg ...", "info")
            log(ch, f"   Current model : v{cur_ver}", "data")
            log(ch, f"   Incoming model: {label} retrained", "data")

            current_model  = joblib.load(P("models","main_model.pkl"))
            incoming_model = joblib.load(P("models", fname_in))

            cur_trees = current_model.estimators_
            inc_trees = incoming_model.estimators_
            log(ch, f"   Pooling: {len(cur_trees)} (v{cur_ver}) + {len(inc_trees)} ({label}) = {len(cur_trees)+len(inc_trees)} trees", "data")

            merged = RandomForestClassifier(
                n_estimators=len(cur_trees)+len(inc_trees),
                class_weight="balanced", random_state=42, n_jobs=-1)
            dummy = pd.read_csv(P("splits","set1_train.csv")).iloc[:20]
            merged.fit(dummy.drop(columns=["target"]), dummy["target"])
            merged.estimators_    = cur_trees + inc_trees
            merged.n_estimators   = len(merged.estimators_)
            merged.n_features_in_ = current_model.n_features_in_
            merged.classes_       = current_model.classes_
            merged.n_classes_     = current_model.n_classes_

            joblib.dump(merged, P("models", f"main_model_v{new_ver}.pkl"))
            joblib.dump(merged, P("models", "main_model.pkl"))
            log(ch, f"✅ main_model_v{new_ver}.pkl saved ({merged.n_estimators} trees total).", "success")

            if company == "company1":
                te = pd.read_csv(P("splits","set2_test.csv"))
            else:
                te = pd.read_csv(P("splits","set3_test.csv"))
            Xte = te.drop(columns=["target"]); yte = te["target"]

            THRESHOLD = 0.3
            proba = merged.predict_proba(Xte)[:,1]
            yp = (proba >= THRESHOLD).astype(int)
            acc  = round(float(accuracy_score(yte,yp)),4)
            prec = round(float(precision_score(yte,yp,zero_division=0)),4)
            rec  = round(float(recall_score(yte,yp,zero_division=0)),4)
            f1   = round(float(f1_score(yte,yp,zero_division=0)),4)
            cm   = confusion_matrix(yte,yp)

            log(ch, f"── v{new_ver} eval on {label} test ({len(Xte)} samples) ──", "divider")
            log(ch, f"   Accuracy : {acc}",  "metric")
            log(ch, f"   Precision: {prec}", "metric")
            log(ch, f"   Recall   : {rec}",  "metric")
            log(ch, f"   F1 Score : {f1}",   "metric")
            log(ch, f"   CM → TN:{cm[0][0]} FP:{cm[0][1]} FN:{cm[1][0]} TP:{cm[1][1]}", "data")

            state.update(
                model_version=new_ver,
                aggregating=False,
                v2_acc=acc, v2_prec=prec, v2_rec=rec, v2_f1=f1
            )
            state["history"].append({
                "version": new_ver, "from": label,
                "acc": acc, "prec": prec, "rec": rec, "f1": f1
            })

            log(ch, f"🔼 Model version: v{cur_ver} → v{new_ver}  (submitted by {label})", "success")
            log(ch, f"   Live model now serves v{new_ver} to companies.", "data")

        except Exception as e:
            import traceback
            log(ch, f"❌ {e}", "error")
            log(ch, traceback.format_exc(), "error")
            state["aggregating"] = False

        state["running"][ch] = False
        log(ch, f"{'─'*52}", "divider")

def eval_log(ch, model, X, y):
    yp=model.predict(X)
    a=round(float(accuracy_score(y,yp)),4); p=round(float(precision_score(y,yp,zero_division=0)),4)
    r=round(float(recall_score(y,yp,zero_division=0)),4); f=round(float(f1_score(y,yp,zero_division=0)),4)
    cm=confusion_matrix(y,yp)
    log(ch,f"   Accuracy : {a}","metric"); log(ch,f"   Precision: {p}","metric")
    log(ch,f"   Recall   : {r}","metric"); log(ch,f"   F1 Score : {f}","metric")
    log(ch,f"   CM → TN:{cm[0][0]} FP:{cm[0][1]} FN:{cm[1][0]} TP:{cm[1][1]}","data")
    return a,p,r,f

# ── Step 1 & 2 ───────────────────────────────────────────────
@app.route("/api/train_main", methods=["POST"])
def train_main():
    if state["running"].get("main"): return jsonify({"status":"already_running"}), 409
    def run():
        ch="main"; reset_q(ch); state["running"][ch]=True
        try:
            data_path=P("data.csv")
            if not os.path.exists(data_path):
                log(ch,"❌ data.csv not found in main_server/","error"); log_end(ch); return
            log(ch,"📂 Loading data.csv ...","info")
            df=pd.read_csv(data_path); df.columns=df.columns.str.strip()
            df.rename(columns={"Bankrupt?":"target"},inplace=True)
            vc=df["target"].value_counts().sort_index()
            log(ch,f"✅ {len(df):,} rows · {df.shape[1]-1} features","success")
            log(ch,f"   Class 0: {vc.get(0,0):,}  Class 1: {vc.get(1,0):,}","data")

            log(ch,"✂️  Stratified split ...","info")
            X=df.drop(columns=["target"]); y=df["target"]
            Xs1,Xr,ys1,yr       =train_test_split(X,y,test_size=0.36,random_state=42,stratify=y)
            Xs2,Xs3,ys2,ys3     =train_test_split(Xr,yr,test_size=0.52,random_state=42,stratify=yr)
            X1tr,X1te,y1tr,y1te =train_test_split(Xs1,ys1,test_size=0.22,random_state=42,stratify=ys1)
            X2tr,X2te,y2tr,y2te =train_test_split(Xs2,ys2,test_size=0.20,random_state=42,stratify=ys2)
            X3tr,X3te,y3tr,y3te =train_test_split(Xs3,ys3,test_size=0.22,random_state=42,stratify=ys3)

            os.makedirs(P("splits"),exist_ok=True)
            pd.concat([X1tr,y1tr],axis=1).to_csv(P("splits","set1_train.csv"),index=False)
            pd.concat([X1te,y1te],axis=1).to_csv(P("splits","set1_test.csv"), index=False)
            pd.concat([X2tr,y2tr],axis=1).to_csv(P("splits","set2_train.csv"),index=False)
            pd.concat([X2te,y2te],axis=1).to_csv(P("splits","set2_test.csv"), index=False)
            pd.concat([X3tr,y3tr],axis=1).to_csv(P("splits","set3_train.csv"),index=False)
            pd.concat([X3te,y3te],axis=1).to_csv(P("splits","set3_test.csv"), index=False)

            def cvc(a,b):
                v=pd.concat([a,b]).value_counts().sort_index(); return int(v.get(0,0)),int(v.get(1,0))
            c01,c11=cvc(y1tr,y1te); c02,c12=cvc(y2tr,y2te); c03,c13=cvc(y3tr,y3te)
            state["split_summary"]={
                "set1":{"train":len(X1tr),"test":len(X1te),"c0":c01,"c1":c11},
                "set2":{"train":len(X2tr),"test":len(X2te),"c0":c02,"c1":c12},
                "set3":{"train":len(X3tr),"test":len(X3te),"c0":c03,"c1":c13},
            }
            log(ch,f"   Set-1 train:{len(X1tr):,} test:{len(X1te):,} C0:{c01} C1:{c11}","data")
            log(ch,f"   Set-2 train:{len(X2tr):,} test:{len(X2te):,} C0:{c02} C1:{c12}","data")
            log(ch,f"   Set-3 train:{len(X3tr):,} test:{len(X3te):,} C0:{c03} C1:{c13}","data")

            log(ch,"🤖 Training Random Forest (100 trees, balanced) ...","info")
            os.makedirs(P("models"),exist_ok=True)
            model=RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42,n_jobs=-1)
            model.fit(X1tr,y1tr)
            log(ch,"── Evaluation on Set-1 test ──────────────────────────","divider")
            acc,prec,rec,f1=eval_log(ch,model,X1te,y1te)
            joblib.dump(model,P("models","main_model.pkl"))
            joblib.dump(model,P("models","main_model_v1.pkl"))
            state.update(main_trained=True,model_version=1,
                         main_acc=acc,main_prec=prec,main_rec=rec,main_f1=f1)
            state["history"]=[{"version":1,"from":"Initial","acc":acc,"prec":prec,"rec":rec,"f1":f1}]
            log(ch,"✅ main_model_v1.pkl saved. Version set to v1.","success")
            log(ch,"   Companies can now pull: GET <your-render-url>/main_model","data")
        except Exception as e:
            import traceback; log(ch,f"❌ {e}","error"); log(ch,traceback.format_exc(),"error")
        log_end(ch)
    threading.Thread(target=run,daemon=True).start()
    return jsonify({"status":"started"})

def _auto_train():
    """Wait for Flask to be ready, then auto-trigger Step 1 & 2."""
    import time as _t, requests as _req
    _t.sleep(3)
    try:
        _req.post(f"http://localhost:{PORT}/api/train_main", timeout=5)
    except Exception:
        pass

@app.route("/")
def index(): return render_template("index.html")

if __name__=="__main__":
    os.makedirs(P("models"),exist_ok=True); os.makedirs(P("splits"),exist_ok=True)
    print(f"\n  [MAIN SERVER] http://0.0.0.0:{PORT}")
    print("  Step 1 & 2 will auto-run on startup.\n")
    threading.Thread(target=_auto_train, daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
