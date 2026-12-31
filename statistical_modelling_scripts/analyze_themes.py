#Produces a ranked table with weighted scores based on tagged reviews

import pandas as pd
import sqlite3
import numpy as pd

DB_PATH     = "fc_reviews.db"
INPUT_XLSX  = "tagged_reviews.xlsx"
OUTPUT_XLSX = "theme_report.xlsx"

SEVERITY_WEIGHT = {"high": 3, "medium": 2, "low": 1, "unscored" : 1}

def load_reviewed(input = INPUT_XLSX):
    '''
    Reads the manually reviewed excel file.
    Uses manual_tags but considers auto_tags as fallback
    '''
    df = pd.read_excel(input, sheet_name = "tagged_reviews")
    df = df[df["keep"].astype(str).str.lower() == 'yes'].copy()
    print(f"Loaded {len(df)} reviewed rows")

    df["final_tags"] = (df["manual_tags"].fillna("").replace("", None).combine_first(df["auto_tags"].fillna("")))
    df["weight"] = df["severity"].map(SEVERITY_WEIGHT).fillna(1)
    return df

def theme_stats(df):
    '''
    For each theme, Returns a dataframe with raw_count, prevalence, weighted_score, source_count, high severity count
    '''
    theme_stats = {}

    for _, row in df.iterrows():
        for tag in str(row["final_tags"]).split("|"):
            tag = tag.strip()
            if not tag or tag in ("untagged", "nan", ""):
                continue
            if tag not in theme_stats:
                theme_stats[tag] = {
                    "raw_count" : 0,
                    "weighted_score" : 0,
                    "sources" : set(),
                    "high_count" : 0,
                    "roles" : []
                }
            theme_stats[tag]["raw_count"]  += 1
            theme_stats[tag]["weighted_score"] += 1
            theme_stats[tag]["sources"].add(row.get("source", ""))
            theme_stats[tag]["roles"].append(
                str(row.get("fc_role", "unknown"))
            )
            if row.get("severity") == "high":
                theme_stats[tag]["high_count"] += 1
    rows = []
    total = len(df)
    for tag, stats in theme_stats.items():
        rows.append({
            "theme": tag, "raw_count": stats["raw_count"],
            "pct_of_reviews": round(stats["raw_count"] / total * 100, 1),
            "weighted_score":stats["weighted_score"], "high_severity_count": stats["high_count"],
            "pct_high_severity": round(stats["high_count"] / max(stats["raw_count"],1) * 100, 1),
            "source_count": len(stats["sources"]), "cross_source_validated": len(stats["sources"]) >= 2,
            "top_role":  pd.Series(stats["roles"]).mode()[0] if stats["roles"] else "unknown"
        })

    return pd.DataFrame(rows).sort_values("weighted_score", ascending = False).reset_index(drop = True)


def main():
    df = load_reviewed()
    theme_df = theme_stats(df)

    print(f"Top Themes by Weighted Scores:")
    print(theme_df[["theme", "raw_count", "pct_of_reviews", "weighted_scores", "cross_source_validated"].head(10).to_string(index=False)])

    #Top Quotes per theme
    with pd.ExcelWriter(OUTPUT_XLSX, engine = "openpyxl") as writer:
        theme_df.to_excel(writer, sheet_name = "theme rankings", index = False)

        for tag in theme_df["theme"].head(8):
            mask = df["final_tags"].str.contains(tag, na=False)
            samples = df[mask].nsmallest(5, "sentiment_compound")[
                ["source", "fc_role", "severity", "sentiment_compound", "text_content"]
            ]
            samples.to_excel(writer, sheet_name = f"q_{tag[:26]}", index = False)

    print(f"Theme report saved: {OUTPUT_XLSX}")
    return df, theme_df

if __name__ == "__main__":
    main()
    


