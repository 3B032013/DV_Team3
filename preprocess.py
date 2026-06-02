"""
files:
  recipes_base.csv            - recipes with cuisine + dietary tags parsed
  recipes_nutrition.csv       - per-recipe nutrition values (numeric)
  recipes_avg_rating.csv      - per-recipe average rating + review count
  recipes_techniques.csv      - per-recipe cooking techniques (from PP_recipes)
  cuisine_ingredient_freq.csv - top ingredients per cuisine
  ingredient_cooccurrence.csv - ingredient pair co-occurrence counts per cuisine
  seasoning_cooccurrence.csv      - seasoning pair co-occurrence counts per cuisine
  cuisine_nutrition_avg.csv       - average macros per cuisine
  ingredient_cuisine_matrix.csv   - ingredient presence across cuisines (Q4, Q10)
  ingredient_technique_freq.csv   - ingredient frequency per cooking technique (heatmap X=technique)
"""

import ast
import os
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd

# ── paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUT_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)

def out(name):
    return os.path.join(OUT_DIR, name)

# ── cuisine taxonomy ───────────────────────────────────────────────────────────
# Tags that directly name a cuisine (ordered: more specific first)
CUISINE_TAGS = [
    "italian", "mexican", "chinese", "japanese", "indian", "french",
    "thai", "greek", "spanish", "korean", "german", "middle-eastern",
    "african", "south-american", "central-american",
    "canadian", "american", "european", "asian", "north-american",
]

# Eastern vs Western grouping (Q5)
EASTERN_CUISINES = {"chinese", "japanese", "korean", "thai", "asian"}
WESTERN_CUISINES = {"american", "italian", "french", "mexican", "greek", "spanish",
                    "european", "north-american", "canadian", "german"}

# Seasoning keywords (Q2)
SEASONING_KEYWORDS = {
    "salt", "pepper", "garlic", "onion", "ginger", "cumin", "paprika",
    "oregano", "basil", "thyme", "rosemary", "cinnamon", "turmeric",
    "chili", "chilli", "cayenne", "coriander", "cardamom", "saffron",
    "bay leaf", "bay leaves", "clove", "cloves", "nutmeg", "allspice",
    "dill", "parsley", "sage", "tarragon", "fennel", "mustard",
    "vinegar", "soy sauce", "fish sauce", "oyster sauce", "miso",
    "sesame", "lemongrass", "lime", "lemon zest", "curry",
    "star anise", "five spice", "sumac", "za'atar", "harissa",
    "sriracha", "wasabi", "tahini",
}

def is_seasoning(ingredient: str) -> bool:
    ing = ingredient.lower()
    return any(kw in ing for kw in SEASONING_KEYWORDS)

# ── helpers ────────────────────────────────────────────────────────────────────
def parse_list_col(series: pd.Series) -> pd.Series:
    """Parse a column of stringified Python lists into actual lists."""
    def _parse(x):
        if pd.isna(x):
            return []
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return series.map(_parse)

def extract_cuisine(tags: list) -> str:
    """Return the most specific cuisine tag found, or 'other'."""
    tag_set = set(tags)
    for cuisine in CUISINE_TAGS:
        if cuisine in tag_set:
            return cuisine
    return "other"

def extract_dietary(tags: list) -> dict:
    return {
        "is_vegetarian": "vegetarian" in tags,
        "is_vegan": "vegan" in tags,
        "has_meat": "meat" in tags,
    }

# ── load raw data ──────────────────────────────────────────────────────────────
print("Loading RAW_recipes.csv …")
recipes = pd.read_csv(os.path.join(DATA_DIR, "RAW_recipes.csv"))

print("Loading RAW_interactions.csv …")
interactions = pd.read_csv(os.path.join(DATA_DIR, "RAW_interactions.csv"))

print("Loading PP_recipes.csv …")
pp_recipes = pd.read_csv(os.path.join(DATA_DIR, "PP_recipes.csv"))

# ── Step 1: parse tags → cuisine + dietary ────────────────────────────────────
print("Parsing tags …")
recipes["tags_list"] = parse_list_col(recipes["tags"])
recipes["ingredients_list"] = parse_list_col(recipes["ingredients"])

recipes["cuisine"] = recipes["tags_list"].map(extract_cuisine)
dietary_df = recipes["tags_list"].map(extract_dietary).apply(pd.Series)
recipes = pd.concat([recipes, dietary_df], axis=1)

# east/west classification
def ew_class(cuisine):
    if cuisine in EASTERN_CUISINES:
        return "eastern"
    elif cuisine in WESTERN_CUISINES:
        return "western"
    return "other"

recipes["ew_class"] = recipes["cuisine"].map(ew_class)

# ── Step 2: parse nutrition → numeric columns ─────────────────────────────────
print("Parsing nutrition …")
NUTRITION_COLS = ["calories", "total_fat", "sugar", "sodium", "protein", "sat_fat", "carbs"]

def parse_nutrition(x):
    try:
        vals = ast.literal_eval(x)
        return dict(zip(NUTRITION_COLS, vals))
    except Exception:
        return dict(zip(NUTRITION_COLS, [None] * 7))

nutrition_df = recipes["nutrition"].map(parse_nutrition).apply(pd.Series)
recipes = pd.concat([recipes, nutrition_df], axis=1)

# ── Step 3: filter outliers (minutes) ────────────────────────────────────────
recipes["minutes_clean"] = recipes["minutes"].clip(upper=1440)  # max 24 hours

# ── Step 4: avg rating per recipe ─────────────────────────────────────────────
print("Computing avg ratings …")
# exclude rating=0 (means no rating, not a real 0)
rated = interactions[interactions["rating"] > 0]
avg_rating = (
    rated.groupby("recipe_id")
    .agg(avg_rating=("rating", "mean"), review_count=("rating", "count"))
    .reset_index()
    .rename(columns={"recipe_id": "id"})
)

# ── Step 5: merge techniques from PP_recipes ──────────────────────────────────
print("Merging techniques …")
TECHNIQUE_NAMES = [
    "bake", "barbecue", "blanch", "blend", "boil", "braise", "brine", "broil",
    "caramelize", "combine", "cook", "cool", "cover", "cut", "deep-fry", "drain",
    "dry", "emulsify", "ferment", "freeze", "fry", "grate", "griddle", "grill",
    "heat", "hull", "julienne", "knead", "let", "marinate", "mash", "melt", "mix",
    "oil", "pan-fry", "peel", "pickle", "poach", "pour", "pressure-cook", "puree",
    "refrigerate", "roast", "saute", "season", "simmer", "skillet", "slow-cook",
    "smoke", "spread", "steam", "stew", "stir", "stir-fry", "strain",
    "tenderize", "toast", "whip",
]

def parse_technique_vector(x):
    try:
        vec = ast.literal_eval(x)
        return [TECHNIQUE_NAMES[i] for i, v in enumerate(vec) if v == 1]
    except Exception:
        return []

pp_recipes["technique_list"] = pp_recipes["techniques"].map(parse_technique_vector)
tech_df = pp_recipes[["id", "technique_list", "calorie_level"]].copy()

# ── Step 6: assemble base table ───────────────────────────────────────────────
print("Assembling base table …")
BASE_COLS = [
    "id", "name", "minutes_clean", "n_steps", "n_ingredients",
    "cuisine", "ew_class", "is_vegetarian", "is_vegan", "has_meat",
    "submitted", "contributor_id",
    "calories", "total_fat", "sugar", "sodium", "protein", "sat_fat", "carbs",
    "ingredients_list", "tags_list",
]
base = recipes[BASE_COLS].copy()
base = base.merge(avg_rating, on="id", how="left")
base = base.merge(tech_df, on="id", how="left")

# keep only known cuisines (drop 'other' for cuisine-specific analyses)
base_known = base[base["cuisine"] != "other"].copy()

print(f"  Total recipes: {len(base):,}")
print(f"  Recipes with known cuisine: {len(base_known):,}")
print(f"  Cuisine distribution:\n{base_known['cuisine'].value_counts().head(15)}")

# save base
base.to_csv(out("recipes_base.csv"), index=False)
print("  Saved recipes_base.csv")

# ── Step 7: cuisine_nutrition_avg.csv (Q6) ───────────────────────────────────
print("Building cuisine nutrition averages …")
cuisine_nutrition = (
    base_known.groupby("cuisine")[["calories", "total_fat", "protein", "carbs", "sugar"]]
    .median()
    .reset_index()
)
cuisine_nutrition.to_csv(out("cuisine_nutrition_avg.csv"), index=False)
print("  Saved cuisine_nutrition_avg.csv")

# ── Step 8: cuisine_ingredient_freq.csv (Q1, Q4, Q8) ─────────────────────────
print("Building ingredient frequency per cuisine …")
rows = []
for _, row in base_known.iterrows():
    cuisine = row["cuisine"]
    for ing in row["ingredients_list"]:
        ing_clean = ing.lower().strip()
        rows.append({"cuisine": cuisine, "ingredient": ing_clean})

ingr_long = pd.DataFrame(rows)
cuisine_ingr_freq = (
    ingr_long.groupby(["cuisine", "ingredient"])
    .size()
    .reset_index(name="count")
)
# also compute cuisine totals to get relative frequency
cuisine_totals = base_known["cuisine"].value_counts().reset_index()
cuisine_totals.columns = ["cuisine", "recipe_count"]
cuisine_ingr_freq = cuisine_ingr_freq.merge(cuisine_totals, on="cuisine")
cuisine_ingr_freq["freq_pct"] = cuisine_ingr_freq["count"] / cuisine_ingr_freq["recipe_count"]

cuisine_ingr_freq.to_csv(out("cuisine_ingredient_freq.csv"), index=False)
print("  Saved cuisine_ingredient_freq.csv")

# ── Step 9: seasoning_cooccurrence.csv (Q2) ───────────────────────────────────
print("Building seasoning co-occurrence …")
seasoning_rows = []
for _, row in base_known.iterrows():
    cuisine = row["cuisine"]
    seasonings = [ing.lower().strip() for ing in row["ingredients_list"] if is_seasoning(ing)]
    for a, b in combinations(sorted(set(seasonings)), 2):
        seasoning_rows.append({"cuisine": cuisine, "s1": a, "s2": b})

if seasoning_rows:
    sea_co = pd.DataFrame(seasoning_rows)
    sea_co = sea_co.groupby(["cuisine", "s1", "s2"]).size().reset_index(name="count")
    sea_co.to_csv(out("seasoning_cooccurrence.csv"), index=False)
    print("  Saved seasoning_cooccurrence.csv")

# ── Step 10: ingredient_cooccurrence.csv (Q1, Q9) ─────────────────────────────
print("Building ingredient co-occurrence (top ingredients only, for performance) …")
# use only ingredients that appear ≥20 times globally to limit matrix size
top_ingrs = set(
    ingr_long["ingredient"]
    .value_counts()
    .head(500)
    .index
)

co_rows = []
for _, row in base_known.iterrows():
    cuisine = row["cuisine"]
    ingrs = [i.lower().strip() for i in row["ingredients_list"] if i.lower().strip() in top_ingrs]
    for a, b in combinations(sorted(set(ingrs)), 2):
        co_rows.append({"cuisine": cuisine, "i1": a, "i2": b})

if co_rows:
    co_df = pd.DataFrame(co_rows)
    co_df = co_df.groupby(["cuisine", "i1", "i2"]).size().reset_index(name="count")
    co_df.to_csv(out("ingredient_cooccurrence.csv"), index=False)
    print("  Saved ingredient_cooccurrence.csv")

# ── Step 11: ingredient_cuisine_matrix.csv (Q4, Q10) ─────────────────────────
print("Building ingredient × cuisine matrix …")
pivot = (
    ingr_long[ingr_long["ingredient"].isin(top_ingrs)]
    .groupby(["ingredient", "cuisine"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)
pivot.to_csv(out("ingredient_cuisine_matrix.csv"), index=False)
print("  Saved ingredient_cuisine_matrix.csv")

# ── Step 12: technique_cuisine.csv (Q3) ──────────────────────────────────────
print("Building technique × cuisine table …")
tech_rows = []
for _, row in base_known.iterrows():
    cuisine = row["cuisine"]
    techs = row["technique_list"]
    if not isinstance(techs, list):
        continue
    for t in techs:
        tech_rows.append({"cuisine": cuisine, "technique": t})

if tech_rows:
    tech_long = pd.DataFrame(tech_rows)
    tech_cuisine = tech_long.groupby(["cuisine", "technique"]).size().reset_index(name="count")
    tech_cuisine = tech_cuisine.merge(cuisine_totals, on="cuisine")
    tech_cuisine["freq_pct"] = tech_cuisine["count"] / tech_cuisine["recipe_count"]
    tech_cuisine.to_csv(out("technique_cuisine.csv"), index=False)
    print("  Saved technique_cuisine.csv")

# ── Step 13: high_rated_ingredients.csv (Q8) ─────────────────────────────────
print("Building high-rated ingredient table …")
rated_base = base_known[base_known["avg_rating"].notna() & (base_known["review_count"] >= 5)].copy()

hi_rated_rows = []
for _, row in rated_base.iterrows():
    for ing in row["ingredients_list"]:
        hi_rated_rows.append({
            "ingredient": ing.lower().strip(),
            "avg_rating": row["avg_rating"],
            "cuisine": row["cuisine"],
        })

if hi_rated_rows:
    hi_df = pd.DataFrame(hi_rated_rows)
    hi_summary = (
        hi_df.groupby(["cuisine", "ingredient"])
        .agg(mean_recipe_rating=("avg_rating", "mean"), appearance_count=("avg_rating", "count"))
        .reset_index()
    )
    hi_summary.to_csv(out("high_rated_ingredients.csv"), index=False)
    print("  Saved high_rated_ingredients.csv")

# ── Step 14: rare_combos_rated.csv (Q9) ──────────────────────────────────────
print("Building rare ingredient combo + rating table …")
# rare = ingredient pair that appears in 2–15 recipes but avg rating ≥ 4.5
rare_rows = []
for _, row in rated_base.iterrows():
    ingrs = [i.lower().strip() for i in row["ingredients_list"]]
    for a, b in combinations(sorted(set(ingrs)), 2):
        rare_rows.append({"i1": a, "i2": b, "avg_rating": row["avg_rating"], "recipe_id": row["id"], "cuisine": row["cuisine"]})

if rare_rows:
    rare_df = pd.DataFrame(rare_rows)
    rare_summary = (
        rare_df.groupby(["i1", "i2", "cuisine"])
        .agg(pair_count=("recipe_id", "count"), mean_rating=("avg_rating", "mean"))
        .reset_index()
    )
    rare_combos = rare_summary[(rare_summary["pair_count"].between(2, 15)) & (rare_summary["mean_rating"] >= 4.5)]
    rare_combos = rare_combos.sort_values("mean_rating", ascending=False)
    rare_combos.to_csv(out("rare_combos_rated.csv"), index=False)
    print("  Saved rare_combos_rated.csv")

# ── Step 15: ingredient_technique_freq.csv (heatmap X=烹飪方式) ───────────────
print("Building ingredient × technique frequency …")
# Limit to top_ingrs (已在 Step 10 定義，全域出現次數前 500 名) 以控制檔案大小
ti_rows = []
for _, row in base_known.iterrows():
    techs = row["technique_list"]
    if not isinstance(techs, list) or not techs:
        continue
    ingrs = {
        i.lower().strip()
        for i in row["ingredients_list"]
        if i.lower().strip() in top_ingrs
    }
    for t in techs:
        for ing in ingrs:
            ti_rows.append({"technique": t, "ingredient": ing})

if ti_rows:
    ti_df = pd.DataFrame(ti_rows)

    # count: 每個 (technique, ingredient) 組合出現在幾道食譜裡
    ti_freq = (
        ti_df.groupby(["technique", "ingredient"])
        .size()
        .reset_index(name="count")
    )

    # technique totals: 每個烹飪方式出現在幾道食譜裡（複用 Step 12 的 tech_rows）
    tech_totals_global = (
        pd.DataFrame(tech_rows)
        .groupby("technique")
        .size()
        .reset_index(name="recipe_count")
    )

    ti_freq = ti_freq.merge(tech_totals_global, on="technique")
    # freq_pct = 使用這個烹飪方式的食譜中，含有此食材的比例
    ti_freq["freq_pct"] = ti_freq["count"] / ti_freq["recipe_count"]
    ti_freq.to_csv(out("ingredient_technique_freq.csv"), index=False)
    print(f"  Saved ingredient_technique_freq.csv ({len(ti_freq):,} rows)")

# ── Done ───────────────────────────────────────────────────────────────────────
print("\nAll done. Output files in:", OUT_DIR)
print("\nFile sizes:")
for f in sorted(os.listdir(OUT_DIR)):
    size_kb = os.path.getsize(os.path.join(OUT_DIR, f)) // 1024
    print(f"  {f}: {size_kb:,} KB")
