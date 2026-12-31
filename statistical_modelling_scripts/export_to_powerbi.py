import pandas as pd
import numpy as np
import sqlite3
from scipy.stats import norm
from pathlib import Path


"""
This file combines the results from tagged_reviews script and statistical analysis which includes hyposthesis testing using 
cohen's d and ANOVA analysis as well as chi-square and severity ranking distribution etc. and exports them to powerBI for a presention
through analysis dashboards 
"""
REVIEWS_XLSX = "tagged_reviews.xlsx"
STAT_XLSX  = "statistical_report.xlsx"
THEME_XLSX   = "theme_report.xlsx"
OUT_DIR    = Path("powerbi_exports")
OUT_DIR.mkdir(exist_ok=True)

def load_input():
    reviews = pd.read_excel(REVIEWS_XLSX, sheet_name = "tagged_reviews")
    reviews = reviews[reviews["keep"].astype(str).str.lower() == "yes"].copy()

    theme_summary = pd.read_excel(THEME_XLSX, sheet_name = "theme_rankings")

    #Read all sheets in statistical_analysis
    stat_sheets = {}
    for sheet in ["prevalence_ci", "chi_square_source","cohens_d", "severity_dist"]:
        try:
            stat_sheets[sheet] = pd.read_excel(STAT_XLSX, sheet_name = sheet)
        except Exception:
            print(f"sheet {sheet} not found in {STAT_XLSX}")
    stats = []
    for stat in stats:
        if stat.contains(reviews):
            stats.append(stat)
        else:
            stat_sheets.append(stat)
            print("----Lookup error found. Continuing to next sheet---")
            continue
    return reviews, theme_summary, stat_sheets

def export_fact_table(reviews):
    '''
    Master reviews fact table: one row per review 
    Columns: all review metadata + tag booleans + sentiment + severity
    '''
    
    fact_cols = [
        "id", "source", "subreddit", "data_type", "date",
        "title", "text_content", "score", "num_comments",
        "auto_tags", "manual_tags", "primary_theme", "fc_role",
        "severity", "sentiment_compound", "sentiment_label"
    ] + [c for c in reviews.columns if c.startswith("tag_")]

    fact = reviews[[c for c in fact_cols if c in reviews.columns]].copy()

    #Convert date column cleanly into datetime object
    fact["date"] = pd.to_datetime(fact["date"], errors = "coerce")
    fact["year_month"] = fact["date"].dt.to_period("M").astype(str)
    fact.to_excel(OUT_DIR/"fact_reviews.xlsx", index = False)
    print(f"Exported fact_reviews.xlsx ({len(fact)} rows)")
    return fact

def export_theme_dimension(theme_summary, stat_sheets):
    '''
    One row per theme joins theme rankings with statistical outputs 
    '''

    dim = theme_summary.copy()

    #Join prevalence_ci (Left Join)
    if "prevalence_ci" in stat_sheets:
        prev = stat_sheets["prevalence_ci"][["theme", "ci_lower_95", "ci_upper_95"]]
        dim = dim.merge(prev, on= "theme", how = "left")

    #Join Cohens_d (Left Join)
    if "cohens_d" in stat_sheets:
        cohen = stat_sheets["cohens_d"][ ["theme", "cohen_d_vs_baseline", "effect_magnitude"]]
        dim = dim.merge(cohen, on="theme", how= "left")

    #Join severity 
    if "severity_dist" in stat_sheets:
        severity = stat_sheets["severity_dist"][
            ["theme", "pct_high", "pct_medium", "pct_low"]
        ]
        dim = dim.merge(severity, on="theme", how="left")

    
    dim.to_excel(OUT_DIR/"dim_themes.xlsx", index = False)
    print("Exported dim_themes.xlsx")
    return dim

def sentiment_time_series(fact):
    '''
    Tracks sentiment over time 
    Monthly average sentiment per source- will be displayed as line chart in powerbi
    Using groupby on fact table
    '''

    ts = (
        fact.groupby(["year_month", "source"])["sentiment_compound"].agg(avg_sentiment = "mean", n_reviews = "count").reset_index()
    )
    ts.to_excel(OUT_DIR/"sentiment_time_series.xlsx", index = False)
    print("Exported sentiment_time_series.xlsx")


def role_theme_bridge(fact):
    '''
    Theme Bridge between FC role and theme counts to understand which roles are most affected by each theme
    This is important for persona selection and top_role
    '''
    
    tag_cols = [c for c in fact.columns if c.startswith("tag_")]
    rows = []
    for col in tag_cols:
        tag = col.replace("tag_", "")
        for role in fact["fc_role"].fillna("unknown").unique():
            rows.append({
                "theme": tag, "role": role, "count": int(fact[(fact[col]==True) & (fact["fc_role"].fillna("unknown")== role)].shape[0])
            })
    bridge = pd.DataFrame(rows)
    bridge.to_excel(OUT_DIR/"bridge_role_themes.xlsx", index = False)
    print("Exported bridge_role_themes.xlsx")

def print_powerbi_instructions(dim):
    '''
    Print the PowerBI data model setup instructions.
    '''
    print("\n--- PowerBI Setup ---")
    print("1. Open PowerBI Desktop → Get Data → Excel Workbook")
    print("   Load each file from powerbi_exports/:")
    for f in sorted(OUT_DIR.glob("*.xlsx")):
        print(f"     {f.name}")
    print("\n2. In Model view, create these relationships:")
    print("   fact_reviews[primary_theme] → dim_themes[theme]")
    print("   bridge_source_theme[theme]  → dim_themes[theme]")
    print("   bridge_role_theme[theme]    → dim_themes[theme]")
    print("\n3. Dashboard pages:")
    print("   Page 1 — Executive Summary")
    print("     KPI cards: total reviews, themes found, top theme")
    print("     Bar chart: dim_themes[weighted_score] sorted desc")
    print("     Donut: fact_reviews[sentiment_label] distribution")
    print("   Page 2 — Theme Deep Dive (add slicer on theme)")
    print("     Stacked bar: bridge_source_theme counts")
    print("     CI chart: dim_themes[pct_of_reviews] with ci_lower/upper")
    print("     Table: top verbatim quotes from fact_reviews")
    print("   Page 3 — Sentiment Analysis")
    print("     Line: sentiment_time_series avg_sentiment by source")
    print("     Scatter: dim_themes[mean_sentiment] vs [pct_high]")
    print("       → bottom-left = most acute pain points → persona candidates")
    print("   Page 4 — Methodology")
    print("     Tables: chi_sq_p_bh, cohen_d_vs_baseline, effect_magnitude")

    
    #Print top persona candidates based on cohen's d
    if "cohen_d_vs_baseline" in dim.columns:
        candidates = (dim.dropna(subset=["cohen_d_vs_baseline"]).sort_values("cohen_d_vs_baseline").head(3))

        print("Top Persona candidates (most negative Cohens d)")
        for _, row in candidates.iterrows():
            print(f"  {row['theme']:<28} "
                  f"d={row['cohen_d_vs_baseline']:.3f} "
                  f"({row.get('effect_magnitude','?')})")
            

def main():
    reviews, theme_summary, stat_sheets = load_input()
    if reviews is None:
        return
    print(f"Loaded {len(reviews)} reviewed rows")
    print(f"Loaded {len(theme_summary)} themes from theme_report")
    print(f"Loaded statistical sheets: {list(stat_sheets.keys())}\n")

    fact = export_fact_table(reviews)
    dim = export_theme_dimension(theme_summary, stat_sheets)
    sentiment_time_series(fact)
    role_theme_bridge(fact)

    print_powerbi_instructions(dim)



if __name__ == "__main__":
    main()

    

