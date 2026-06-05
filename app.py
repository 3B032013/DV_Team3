"""
app.py — local dev server for DV Team 3
  python app.py           → http://localhost:8080
  python app.py --port 5000
"""

import argparse
import ast
import os

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data", "processed")
RECIPES_CSV = os.path.join(DATA_DIR, "recipes_base.csv")
RAW_CSV     = os.path.join(BASE_DIR, "data", "RAW_recipes.csv")
INTER_CSV   = os.path.join(BASE_DIR, "data", "RAW_interactions.csv")

app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")

# ── In-memory caches ──────────────────────────────────────────────────────────
_recipes_df     : pd.DataFrame | None = None
_raw_recipes_df : pd.DataFrame | None = None
_interactions_df: pd.DataFrame | None = None


def get_recipes_df() -> pd.DataFrame:
    global _recipes_df
    if _recipes_df is None:
        print("Loading recipes_base.csv…")
        _recipes_df = pd.read_csv(
            RECIPES_CSV,
            usecols=[
                "id", "name", "cuisine",
                "minutes_clean", "n_steps", "n_ingredients",
                "avg_rating", "review_count",
                "calories", "protein", "carbs", "total_fat",
                "is_vegan", "is_vegetarian", "has_meat",
                "ingredients_list", "technique_list",
            ],
            dtype={"id": str},
        )
        _recipes_df["_ingr_str"] = _recipes_df["ingredients_list"].fillna("").str.lower()
        _recipes_df["_tech_str"] = _recipes_df["technique_list"].fillna("").str.lower()
        print(f"  Loaded {len(_recipes_df):,} recipes.")
    return _recipes_df


def get_raw_recipes_df() -> pd.DataFrame:
    """Cache RAW_recipes.csv (id + steps only) for detail lookups."""
    global _raw_recipes_df
    if _raw_recipes_df is None:
        print("Loading RAW_recipes.csv (steps)…")
        _raw_recipes_df = pd.read_csv(
            RAW_CSV,
            usecols=["id", "steps"],
            dtype={"id": str},
        )
        print(f"  Loaded {len(_raw_recipes_df):,} raw recipes.")
    return _raw_recipes_df


def get_interactions_df() -> pd.DataFrame:
    """Cache RAW_interactions.csv for review lookups."""
    global _interactions_df
    if _interactions_df is None:
        print("Loading RAW_interactions.csv…")
        _interactions_df = pd.read_csv(
            INTER_CSV,
            usecols=["user_id", "recipe_id", "date", "rating", "review"],
            dtype={"recipe_id": str, "user_id": str},
        )
        # Pre-filter out rows with no review text
        _interactions_df = _interactions_df[
            _interactions_df["review"].notna() &
            (_interactions_df["review"].str.strip() != "")
        ]
        print(f"  Loaded {len(_interactions_df):,} interactions with review text.")
    return _interactions_df


# ── Static file routes ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(BASE_DIR, filename)


# ── API: recipe list (heatmap cell click) ─────────────────────────────────────
@app.route("/api/recipes")
def api_recipes():
    ingredient = request.args.get("ingredient", "").strip().lower()
    cuisine    = request.args.get("cuisine",    "").strip().lower()
    technique  = request.args.get("technique",  "").strip().lower()
    limit      = int(request.args.get("limit", 1000))
    sort_by    = request.args.get("sort", "rating")

    if not ingredient:
        return jsonify({"error": "ingredient param is required"}), 400
    if not cuisine and not technique:
        return jsonify({"error": "provide either cuisine or technique param"}), 400

    df   = get_recipes_df()
    mask = df["_ingr_str"].str.contains(ingredient, regex=False)

    if cuisine:
        mask &= df["cuisine"].str.lower() == cuisine
    elif technique:
        mask &= df["_tech_str"].str.contains(technique, regex=False)

    result = df[mask].copy()

    if sort_by == "calories":
        result = result.sort_values("calories", ascending=True, na_position="last")
    elif sort_by == "time":
        result = result.sort_values("minutes_clean", ascending=True, na_position="last")
    else:
        result = result.sort_values("avg_rating", ascending=False, na_position="last")

    result = result.head(limit)

    def v(x):
        return None if pd.isna(x) else x

    records = [
        {
            "id"           : row["id"],
            "name"         : row["name"],
            "cuisine"      : row["cuisine"],
            "minutes"      : None if pd.isna(row["minutes_clean"]) else int(row["minutes_clean"]),
            "n_steps"      : None if pd.isna(row["n_steps"])       else int(row["n_steps"]),
            "n_ingredients": None if pd.isna(row["n_ingredients"])  else int(row["n_ingredients"]),
            "avg_rating"   : None if pd.isna(row["avg_rating"])     else round(float(row["avg_rating"]), 2),
            "review_count" : None if pd.isna(row["review_count"])   else int(row["review_count"]),
            "calories"     : None if pd.isna(row["calories"])       else round(float(row["calories"]), 1),
            "protein"      : None if pd.isna(row["protein"])        else round(float(row["protein"]), 1),
            "carbs"        : None if pd.isna(row["carbs"])          else round(float(row["carbs"]), 1),
            "total_fat"    : None if pd.isna(row["total_fat"])      else round(float(row["total_fat"]), 1),
            "is_vegan"     : bool(row["is_vegan"]),
            "is_vegetarian": bool(row["is_vegetarian"]),
            "has_meat"     : bool(row["has_meat"]),
            "ingredients"  : row["ingredients_list"] if pd.notna(row["ingredients_list"]) else "",
        }
        for _, row in result.iterrows()
    ]

    return jsonify({
        "count"     : len(records),
        "ingredient": ingredient,
        "filter"    : {"cuisine": cuisine} if cuisine else {"technique": technique},
        "recipes"   : records,
    })


# ── API: recipe steps ─────────────────────────────────────────────────────────
@app.route("/api/recipe-detail")
def api_recipe_detail():
    """GET /api/recipe-detail?id=12345 → { steps: [...] }"""
    recipe_id = request.args.get("id", "").strip()
    if not recipe_id:
        return jsonify({"error": "id required"}), 400

    raw = get_raw_recipes_df()
    row = raw[raw["id"] == recipe_id]

    if row.empty:
        return jsonify({"steps": []})

    try:
        steps_raw = row.iloc[0]["steps"]
        steps = ast.literal_eval(steps_raw)
        # RAW_recipes steps 是純文字 list，每個元素是一個步驟句子
        # e.g. ["combine flour and sugar in a bowl .", "add eggs one at a time ."]
        steps = [s.strip() for s in steps if isinstance(s, str) and s.strip()]
    except Exception:
        steps = []

    return jsonify({"steps": steps})


# ── API: recipe reviews ───────────────────────────────────────────────────────
@app.route("/api/recipe-reviews")
def api_recipe_reviews():
    """GET /api/recipe-reviews?id=12345&limit=20 → { reviews: [...] }"""
    recipe_id = request.args.get("id", "").strip()
    limit     = int(request.args.get("limit", 20))
    if not recipe_id:
        return jsonify({"error": "id required"}), 400

    inter = get_interactions_df()

    rows = (
        inter[inter["recipe_id"] == recipe_id]
        .sort_values("date", ascending=False)
        .head(limit)
    )

    reviews = []
    for _, r in rows.iterrows():
        review_text = str(r["review"]).strip()
        if not review_text or review_text.lower() == "nan":
            continue
        reviews.append({
            "user"  : f"User {r['user_id']}",
            "rating": int(r["rating"]) if pd.notna(r["rating"]) else 0,
            "review": review_text,
            "date"  : str(r["date"])[:10] if pd.notna(r["date"]) else "",
        })

    return jsonify({
        "count"  : len(reviews),
        "reviews": reviews,
    })


# ── Warmup: pre-load all three datasets on startup ───────────────────────────
def warmup():
    if os.path.exists(RECIPES_CSV):
        get_recipes_df()
    else:
        print(f"[warn] {RECIPES_CSV} not found — run preprocess.py first")

    if os.path.exists(RAW_CSV):
        get_raw_recipes_df()
    else:
        print(f"[warn] {RAW_CSV} not found")

    if os.path.exists(INTER_CSV):
        get_interactions_df()
    else:
        print(f"[warn] {INTER_CSV} not found")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",      type=int, default=8080)
    parser.add_argument("--host",      type=str, default="127.0.0.1")
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip pre-loading CSVs on startup")
    args = parser.parse_args()

    if not args.no_warmup:
        warmup()

    print(f"\n  DV Team 3 server running at  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False)