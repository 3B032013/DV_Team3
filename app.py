"""
app.py — local dev server for DV Team 3
  python app.py           → http://localhost:8080
  python app.py --port 5000

Static files are served from the project root.
API endpoint /api/recipes bypasses the 131 MB client-side CSV parse:
  GET /api/recipes?cuisine=italian&ingredient=garlic
  GET /api/recipes?technique=bake&ingredient=butter
"""

import argparse
import os
import ast

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data", "processed")
RECIPES_CSV = os.path.join(DATA_DIR, "recipes_base.csv")

app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")

# ── In-memory recipe cache (loaded once on first API request) ─────────────────
_recipes_df: pd.DataFrame | None = None

def get_recipes_df() -> pd.DataFrame:
    global _recipes_df
    if _recipes_df is None:
        print("Loading recipes_base.csv into memory… (one-time, ~10-20 s)")
        _recipes_df = pd.read_csv(
            RECIPES_CSV,
            usecols=[
                "id", "name", "cuisine",
                "minutes_clean", "n_steps", "n_ingredients",
                "avg_rating", "review_count",
                "calories", "protein", "carbs", "total_fat",
                "ingredients_list", "technique_list",
            ],
            dtype={"id": str},
        )
        # Pre-lower the ingredients/technique strings for fast filtering
        _recipes_df["_ingr_str"] = (
            _recipes_df["ingredients_list"].fillna("").str.lower()
        )
        _recipes_df["_tech_str"] = (
            _recipes_df["technique_list"].fillna("").str.lower()
        )
        print(f"  Loaded {len(_recipes_df):,} recipes.")
    return _recipes_df


# ── Static file routes ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(BASE_DIR, filename)


# ── API: recipe lookup ────────────────────────────────────────────────────────
@app.route("/api/recipes")
def api_recipes():
    """
    Query params:
      ingredient  (required) — ingredient name to filter by
      cuisine     — filter by cuisine  (mutually exclusive with technique)
      technique   — filter by cooking technique
      limit       — max results (default 100)
      sort        — "rating" (default) | "calories" | "time"
    """
    ingredient = request.args.get("ingredient", "").strip().lower()
    cuisine    = request.args.get("cuisine",    "").strip().lower()
    technique  = request.args.get("technique",  "").strip().lower()
    limit      = min(int(request.args.get("limit", 100)), 500)
    sort_by    = request.args.get("sort", "rating")

    if not ingredient:
        return jsonify({"error": "ingredient param is required"}), 400
    if not cuisine and not technique:
        return jsonify({"error": "provide either cuisine or technique param"}), 400

    df = get_recipes_df()

    # Filter
    mask = df["_ingr_str"].str.contains(ingredient, regex=False)

    if cuisine:
        mask &= df["cuisine"].str.lower() == cuisine
    elif technique:
        mask &= df["_tech_str"].str.contains(technique, regex=False)

    result = df[mask].copy()

    # Sort
    if sort_by == "calories":
        result = result.sort_values("calories", ascending=True, na_position="last")
    elif sort_by == "time":
        result = result.sort_values("minutes_clean", ascending=True, na_position="last")
    else:  # rating (default)
        result = result.sort_values("avg_rating", ascending=False, na_position="last")

    result = result.head(limit)

    # Serialize
    records = []
    for _, row in result.iterrows():
        records.append({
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
        })

    return jsonify({
        "count"     : len(records),
        "ingredient": ingredient,
        "filter"    : {"cuisine": cuisine} if cuisine else {"technique": technique},
        "recipes"   : records,
    })


# ── Warmup (optional): pre-load recipes on startup ────────────────────────────
def warmup():
    if os.path.exists(RECIPES_CSV):
        get_recipes_df()
    else:
        print(f"[warn] {RECIPES_CSV} not found — run preprocess.py first")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",   type=int, default=8080)
    parser.add_argument("--host",   type=str, default="127.0.0.1")
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip pre-loading recipes_base.csv on startup")
    args = parser.parse_args()

    if not args.no_warmup:
        warmup()

    print(f"\n  DV Team 3 server running at  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False)
