# Federated Learning — Render + Local Setup

## Architecture

```
[Render cloud]  main_server      — auto-trains on startup, runs FedAvg
[Your machine]  company1_server  — pulls model & splits from Render, retrains locally
[Your machine]  company2_server  — pulls model & splits from Render, retrains locally
```

Company servers never share a filesystem with main.
All data exchange happens over HTTPS.

---

## Step 1 — Push to GitHub

```bash
cd fl_servers
git init
git add .
git commit -m "initial commit"
git remote add origin https://github.com/YOU/fl-servers.git
git push -u origin main
```

`data.csv` **is included in git** (11 MB, well under GitHub's limit).
This means Render will auto-train immediately on first deploy — no manual upload needed.

---

## Step 2 — Deploy main server to Render

1. Go to **https://render.com** → New → **Web Service**
2. Connect your GitHub repo
3. Configure:
   - **Build command**: `pip install -r requirements.txt`
   - **Start command**: `python main_server/app.py`
4. Add a **Disk** (so models & splits survive restarts):
   - Mount path: `/opt/render/project/src/main_server`
   - Size: 1 GB
5. Click **Deploy**

Render sets `PORT` automatically — the app reads it from the environment.
On first boot, `_auto_train()` fires and trains the model.
Your public URL will look like: `https://federated-ml-1.onrender.com`

---

## Step 3 — Run company servers locally

**macOS / Linux:**
```bash
export MAIN_SERVER_URL=https://fl-main-server.onrender.com
python company1_server/app.py   # → http://localhost:8001
python company2_server/app.py   # → http://localhost:8002
```

**Windows (cmd):**
```cmd
set MAIN_SERVER_URL=https://fl-main-server.onrender.com
python company1_server\app.py
```

**Windows (PowerShell):**
```powershell
Company 1:
$env:MAIN_SERVER_URL="https://federated-ml-1.onrender.com"
python company1_server\app.py

Company 2:
$env:MAIN_SERVER_URL="https://federated-ml-1.onrender.com"
python company2_server\app.py
```

