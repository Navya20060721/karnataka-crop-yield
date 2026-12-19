"""Karnataka crop-yield prediction website (with user login).

Data: official district-wise crop statistics of Karnataka, crop year 2021-22
(Planning and Statistics Department, Karnataka Open Data portal).
Models: Linear Regression and Random Forest.
"""

import os
import re
import secrets
import sqlite3
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, g, redirect, render_template, request,
                   send_from_directory, session, url_for)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "karnataka_crop_yield_2021_22.csv"
SOIL_FILE = BASE_DIR / "karnataka_30_district_soil_dataset.csv"   # District, Soil_Name
WEATHER_FILE = BASE_DIR / "weather_2021_22.csv"   # optional (District, Season, Rain_mm, Temp_C, Humidity)
DB_FILE = Path(os.environ.get("DB_PATH", BASE_DIR / "users.db"))

app = Flask(__name__)
# Set SECRET_KEY as an environment variable on the server so logins survive restarts.
def _load_secret_key():
    """Use SECRET_KEY if set, otherwise keep one random key in a file so that
    restarting (or running two copies of) the server does not break logins."""
    key = os.environ.get("SECRET_KEY")
    if key:
        return key
    key_file = BASE_DIR / ".secret_key"
    try:
        if key_file.exists():
            return key_file.read_text().strip()
        key = secrets.token_hex(32)
        key_file.write_text(key)
        return key
    except OSError:
        return secrets.token_hex(32)


app.secret_key = _load_secret_key()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")

SEASONS = ["Kharif", "Rabi", "Summer"]
CATEGORICAL = ["District", "Crop", "Season"]
WEATHER_COLS = ["Rain_mm", "Temp_C", "Humidity_%"]
# One 0/1 column per soil type. A district can have 1-3 soils, so each flag says
# "this district has this soil".
SOIL_FLAGS = {"Black soil": "Soil_Black", "Red soil": "Soil_Red",
              "Lateritic soil": "Soil_Lateritic", "Coastal sandy soil": "Soil_Coastal",
              "Forest/mountain soil": "Soil_Forest"}
SOIL_COLS = list(SOIL_FLAGS.values())


# ----------------------------------------------------------------- data + models
def load_data():
    df = pd.read_csv(DATA_FILE)
    df = df.rename(columns={"Area_ha": "Area_Ha"})
    df["Yield"] = df["Yield_kg_per_ha"] / 1000.0          # tonnes per hectare
    df["District"] = df["District"].str.strip()
    soil = pd.read_csv(SOIL_FILE).dropna()
    soil["District"] = soil["District"].str.strip()
    soil["Soil_Name"] = soil["Soil_Name"].str.strip()
    for name, col in SOIL_FLAGS.items():
        soil[col] = (soil["Soil_Name"] == name).astype(int)
    soil_flags = soil.groupby("District")[SOIL_COLS].max().reset_index()
    df = df.merge(soil_flags, on="District", how="left")
    use_weather = False
    global WEATHER_NOTE
    WEATHER_NOTE = "File weather_2021_22.csv was not found in this folder. Run: python get_weather.py"
    if WEATHER_FILE.exists():
        weather = pd.read_csv(WEATHER_FILE)
        if "Humidity_%" not in weather.columns:
            weather["Humidity_%"] = np.nan
        df = df.merge(weather[["District", "Season"] + WEATHER_COLS],
                      on=["District", "Season"], how="left")
        use_weather = df[WEATHER_COLS].notna().all().all()
        if not use_weather:
            WEATHER_NOTE = ("weather_2021_22.csv is incomplete (some District/Season rows or columns "
                            "are missing). Delete it and run: python get_weather.py")
            df = df.drop(columns=WEATHER_COLS)
        else:
            WEATHER_NOTE = ""
    features = CATEGORICAL + ["Area_Ha"] + SOIL_COLS + (WEATHER_COLS if use_weather else [])
    df = df.dropna(subset=features + ["Yield"]).reset_index(drop=True)
    return df, features, use_weather


def make_pipeline(model, numeric):
    return Pipeline([
        ("features", ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("number", "passthrough", numeric),
        ])),
        ("model", model),
    ])


def train_all():
    df, features, use_weather = load_data()
    numeric = [c for c in features if c not in CATEGORICAL]
    X, y = df[features], df["Yield"]
    models = {
        "Linear Regression": make_pipeline(LinearRegression(), numeric),
        "Random Forest": make_pipeline(
            RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1),
            numeric),
    }
    # Honest test: every district is held out once, so the model is always tested
    # on districts it has never seen during training.
    cv = GroupKFold(n_splits=5)
    metrics = {}
    for name, model in models.items():
        pred = cross_val_predict(model, X, y, groups=df["District"], cv=cv)
        metrics[name] = {"r2": round(r2_score(y, pred), 3),
                         "mae": round(mean_absolute_error(y, pred), 3)}
        model.fit(X, y)
    soil_names = {d: [n for n, c in SOIL_FLAGS.items() if r[c] == 1]
                  for d, r in df.groupby("District")[SOIL_COLS].max().iterrows()}
    info = {
        "soils": soil_names,
        "rows": len(df),
        "districts": sorted(df["District"].unique()),
        "crops": sorted(df["Crop"].unique()),
        "known": set(zip(df["District"], df["Crop"], df["Season"])),
        "use_weather": use_weather,
        "defaults": df.groupby(["District", "Season"])[WEATHER_COLS].mean().round(1).to_dict("index")
        if use_weather else {},
    }
    return models, metrics, features, info


WEATHER_NOTE = ""
_STATE = {}


def get_state():
    if not _STATE:
        _STATE["value"] = train_all()
    return _STATE["value"]


# ----------------------------------------------------------------- users (SQLite)
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_FILE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    with sqlite3.connect(DB_FILE) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP)""")


def create_demo_user():
    """Ready-made login so the site can be tried without registering.
    Change or remove it by setting DEMO_USER / DEMO_PASS (empty DEMO_USER = no demo account)."""
    user = os.environ.get("DEMO_USER", "navya")
    password = os.environ.get("DEMO_PASS", "navya123")
    if not user:
        return
    with sqlite3.connect(DB_FILE) as db:
        db.execute("INSERT OR IGNORE INTO users (username, password_hash) VALUES (?, ?)",
                   (user, generate_password_hash(password)))


init_db()
create_demo_user()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


# ----------------------------------------------------------------- CSRF protection
@app.context_processor
def inject_globals():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return {"csrf_token": session["csrf"], "current_user": session.get("user")}


@app.before_request
def check_csrf():
    if request.method == "POST":
        sent = request.form.get("csrf_token", "")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            abort(400, "Invalid form token. Reload the page and try again.")


# ----------------------------------------------------------------- pages
@app.route("/manifest.webmanifest")
def manifest():
    return send_from_directory(app.static_folder, "manifest.webmanifest",
                               mimetype="application/manifest+json")


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(app.static_folder, "sw.js", mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


USERNAME_RE = re.compile(r"^[A-Za-z0-9_.]{3,30}$")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        error = None
        if not USERNAME_RE.match(username):
            error = "Login ID must be 3-30 characters: letters, numbers, dot or underscore."
        elif len(password) < 6:
            error = "Password must have at least 6 characters."
        elif password != confirm:
            error = "The two passwords do not match."
        else:
            try:
                db = get_db()
                db.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                           (username, generate_password_hash(password)))
                db.commit()
            except sqlite3.IntegrityError:
                error = "This login ID is already taken. Choose another one."
        if error:
            flash(error, "error")
            return render_template("register.html", username=username)
        flash("Account created. Please log in.", "ok")
        return redirect(url_for("login"))
    return render_template("register.html", username="")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        row = get_db().execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            session.clear()
            session["user"] = row["username"]
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("index"))
        flash("Wrong login ID or password.", "error")
        return render_template("login.html", username=username)
    return render_template("login.html", username="")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You are logged out.", "ok")
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    models, metrics, features, info = get_state()
    result = warning = error = None
    form = request.form if request.method == "POST" else {}

    if request.method == "POST":
        try:
            district, crop, season = form["district"], form["crop"], form["season"]
            if district not in info["districts"] or crop not in info["crops"] or season not in SEASONS:
                raise ValueError("Please choose values from the lists.")
            area = float(form["area"])
            if not 0 < area < 10_000_000:
                raise ValueError("Area must be a positive number of hectares.")
            sample = {"District": district, "Crop": crop, "Season": season, "Area_Ha": area}
            if info["use_weather"]:
                sample["Rain_mm"] = float(form["rain"])
                sample["Temp_C"] = float(form["temperature"])
                sample["Humidity_%"] = float(form["humidity"])
                if not 0 <= sample["Humidity_%"] <= 100:
                    raise ValueError("Humidity must be between 0 and 100.")
            for name, col in SOIL_FLAGS.items():
                sample[col] = 1 if name in info["soils"][district] else 0
            row = pd.DataFrame([sample])[features]
            result = {name: round(max(float(m.predict(row)[0]), 0), 3) for name, m in models.items()}
            if (district, crop, season) not in info["known"]:
                warning = (f"There is no 2021-22 record of {crop} in {district} ({season}). "
                           "The value is only an estimate from similar districts.")
        except (KeyError, ValueError) as exc:
            error = str(exc) if isinstance(exc, ValueError) else "Please fill in all the fields."

    return render_template("index.html", districts=info["districts"], crops=info["crops"],
                           seasons=SEASONS, result=result, error=error, warning=warning,
                           metrics=metrics, use_weather=info["use_weather"], rows=info["rows"], weather_note=WEATHER_NOTE,
                           defaults={f"{d}|{se}": v for (d, se), v in info["defaults"].items()},
                           soils=info["soils"], form=form)


@app.route("/dashboard")
@login_required
def dashboard():
    models, metrics, features, info = get_state()
    df, _, use_weather = load_data()
    top = lambda ser, n=10: {"labels": [str(i) for i in ser.index[:n]], "values": [round(float(v), 2) for v in ser.values[:n]]}
    by_district = df.groupby("District")["Yield"].mean().sort_values(ascending=False)
    by_crop = df.groupby("Crop")["Yield"].mean().sort_values(ascending=False)
    by_season = df.groupby("Season")["Yield"].mean().reindex(SEASONS).dropna()
    area_crop = df.groupby("Crop")["Area_Ha"].sum().sort_values(ascending=False)
    soil_avg = {}
    for name, col in SOIL_FLAGS.items():
        sub = df[df[col] == 1]
        if len(sub):
            soil_avg[name] = round(float(sub["Yield"].mean()), 2)
    soil_count = {name: int(sum(name in v for v in info["soils"].values())) for name in SOIL_FLAGS}
    data = {
        "district": top(by_district), "crop": top(by_crop), "season": top(by_season, 3),
        "area": top(area_crop, 8),
        "soil": {"labels": list(soil_avg), "values": list(soil_avg.values())},
        "soilcount": {"labels": list(soil_count), "values": list(soil_count.values())},
        "models": {"labels": list(metrics), "r2": [m["r2"] for m in metrics.values()],
                   "mae": [m["mae"] for m in metrics.values()]},
    }
    kpi = {"rows": len(df), "districts": df["District"].nunique(), "crops": df["Crop"].nunique(),
           "best": max(metrics, key=lambda k: metrics[k]["r2"]),
           "bestr2": max(m["r2"] for m in metrics.values())}
    return render_template("dashboard.html", data=data, kpi=kpi)


if __name__ == "__main__":
    app.run(debug=False)
