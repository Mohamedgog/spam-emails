import json
import os
import re
import threading
import traceback

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, request, send_from_directory, session
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build as google_build
from markupsafe import escape
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")  # allows http://localhost (local use only)
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

CSV = "emails.csv"
LABELS = ["ham", "spam"]
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]  # read-only: cannot send, delete or move
REDIRECT = "http://localhost:5000/oauth2callback"
PENDING = {}  # login attempts in progress: state -> PKCE verifier
LOCK = threading.Lock()  # one feedback / retraining at a time
S = {}  # the current model and chart data, replaced after every retraining


def normalize(text):
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", str(text).lower())
    text = re.sub(r"\d+", " numtoken ", text)
    return re.sub(r"[£$€]", " currencytoken ", text)


def train():
    """Read emails.csv, train on 80%, test on 20%, and prepare the chart data."""
    global S
    raw = pd.read_csv(CSV)
    df = raw.dropna(subset=["Category", "Message"]).drop_duplicates()
    df = df.assign(label=df["Category"].astype(str).str.strip().str.lower())
    df = df[df["label"].isin(LABELS)].reset_index(drop=True)
    y = (df["label"] == "spam").astype(int).to_numpy()
    text = df["Message"].map(normalize)
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)

    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=100000)),
    ]).fit(text.iloc[tr])
    X = features.transform(text)
    model = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(X[tr], y[tr])
    svd = TruncatedSVD(n_components=1, random_state=42).fit(X[tr])  # only spreads the dots vertically in the chart

    # x = the model's own decision score (> 0 means spam)
    scores = model.decision_function(X)
    heights = svd.transform(X)[:, 0]
    wrong = te[(scores[te] > 0).astype(int) != y[te]]
    accuracy = 1 - len(wrong) / len(te)
    dot = lambda i: [round(float(scores[i]), 2), round(float(heights[i]), 3)]
    S = {
        "features": features, "model": model, "svd": svd,
        "cols": raw.columns.tolist(), "messages": set(df["Message"].str.strip()),
        "graph": {"points": [dot(i) + [int(y[i])] for i in range(len(df))], "errors": [dot(i) for i in wrong],
                  "accuracy": round(accuracy * 100, 1), "error_rate": round((1 - accuracy) * 100, 1), "rows": len(df)},
    }
    print(f"Model ready: {len(df)} emails, accuracy on unseen emails {accuracy:.2%}")


def save_row(email, label, cols):
    """Append one confirmed email to the original CSV."""
    row = {c: "" for c in cols}
    row["Category"], row["Message"] = label, email
    with open(CSV, "rb") as f:  # make sure the file ends with a newline first
        f.seek(-1, 2)
        needs_newline = f.read(1) not in (b"\n", b"\r")
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        pd.DataFrame([row], columns=cols).to_csv(f, header=False, index=False)


def classify(texts):
    m = S  # one consistent snapshot, even if a retraining finishes meanwhile
    X = m["features"].transform([normalize(t) for t in texts])
    new_scores, probas, new_heights = m["model"].decision_function(X), m["model"].predict_proba(X), m["svd"].transform(X)[:, 0]
    out = []
    for s, p, h in zip(new_scores, probas, new_heights):
        k = int(s > 0)
        out.append({"label": LABELS[k], "confidence": round(float(p[k]) * 100, 1),
                    "score": round(float(s), 2), "height": round(float(h), 3)})
    return out


train()

# ---------- Web app ----------
app = Flask(__name__, static_folder=None)
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(24)


def make_flow(state=None):
    # Keep OAuth credentials outside source control. The default preserves the
    # original local setup; deployments can point at a mounted secrets file.
    client_secrets_file = os.environ.get("GOOGLE_CLIENT_SECRETS_FILE", "client_secret.json")
    return Flow.from_client_secrets_file(client_secrets_file, scopes=SCOPES, redirect_uri=REDIRECT, state=state)


def gmail():
    if "creds" not in session:
        return None
    info = json.loads(session["creds"])  # Google gives no refresh token here, so build the credentials directly
    creds = Credentials(token=info["token"], token_uri=info["token_uri"], client_id=info["client_id"],
                        client_secret=info["client_secret"], scopes=info.get("scopes"))
    return google_build("gmail", "v1", credentials=creds, cache_discovery=False)


@app.get("/")
def home():
    return send_from_directory(".", "index.html")


@app.post("/api/check")
def check():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Paste an email first."), 400
    return jsonify(classify([text])[0])


@app.get("/api/graph")
def graph():
    return jsonify(S["graph"])


@app.post("/api/feedback")
def feedback():
    """The user says whether the decision was right. Save the email with the correct label, then retrain."""
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()[:5000]
    predicted, correct = data.get("predicted"), data.get("correct")
    if not text or predicted not in LABELS or not isinstance(correct, bool):
        return jsonify(error="Missing feedback details."), 400
    label = predicted if correct else LABELS[1 - LABELS.index(predicted)]  # wrong -> use the opposite label
    with LOCK:
        if text in S["messages"]:
            return jsonify(saved=False, message="This email is already in the dataset.")
        save_row(text, label, S["cols"])
        train()
        g = S["graph"]
        return jsonify(saved=True, label=label, accuracy=g["accuracy"], rows=g["rows"])


@app.get("/login")
def login():
    flow = make_flow()
    url, state = flow.authorization_url(prompt="select_account")
    PENDING[state] = flow.code_verifier  # kept on the server, so it doesn't depend on the browser cookie
    return redirect(url)


@app.get("/oauth2callback")
def callback():
    state = request.args.get("state")
    try:
        if request.args.get("error"):
            raise RuntimeError("Google returned: " + request.args["error"])
        if state not in PENDING:
            raise RuntimeError("The login attempt expired. Open http://localhost:5000 and click Connect Google again.")
        flow = make_flow(state)
        flow.code_verifier = PENDING.pop(state)
        flow.fetch_token(authorization_response=request.url)
        session["creds"] = flow.credentials.to_json()
        return redirect("/")
    except Exception as e:
        traceback.print_exc()  # full details appear in the terminal that runs app.py
        return f"Sign-in failed: {escape(str(e))}", 400


@app.get("/logout")
def logout():
    session.clear()
    return redirect("/")


@app.get("/api/status")
def status():
    try:
        svc = gmail()
        if svc:
            return jsonify(connected=True, email=svc.users().getProfile(userId="me").execute()["emailAddress"])
    except Exception:
        traceback.print_exc()  # shows the real reason in the terminal
        session.clear()  # expired or revoked
    return jsonify(connected=False)


@app.get("/api/inbox")
def inbox():
    svc = gmail()
    if not svc:
        return jsonify(error="Connect Google first."), 401
    try:
        ids = svc.users().messages().list(userId="me", labelIds=["INBOX"], maxResults=20).execute().get("messages", [])
        emails = []
        for item in ids:
            msg = svc.users().messages().get(userId="me", id=item["id"], format="metadata",
                                             metadataHeaders=["From", "Subject"]).execute()
            h = {x["name"]: x["value"] for x in msg["payload"]["headers"]}
            emails.append({"from": h.get("From", ""), "subject": h.get("Subject", ""),
                           "text": f"{h.get('Subject', '')}. {msg.get('snippet', '')}"})
        results = classify([e["text"] for e in emails]) if emails else []
        return jsonify(emails=[{**e, **r} for e, r in zip(emails, results)])
    except Exception:
        traceback.print_exc()
        return jsonify(error="Google didn't return your inbox. Disconnect and connect again."), 502


if __name__ == "__main__":
    app.run(port=5000)
