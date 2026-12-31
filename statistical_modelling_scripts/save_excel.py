import sqlite3
import pandas as pd
import re

DB_PATH     = "fc_reviews.db"
OUTPUT_XLSX = "tagged_reviews.xlsx"


def strip_illegal_chars(text):
    """
    Removes characters openpyxl cannot write to Excel.
    Zero-width spaces, control characters, non-printable Unicode.
    """
    if not isinstance(text, str):
        return text
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text


def main():
    # Load from SQLite — already has all tags and severity scores
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql("SELECT * FROM tagged_reviews", conn)
    conn.close()
    print(f"Loaded {len(df)} rows from tagged_reviews table")

    # Clean all text columns for Excel
    df_excel = df.copy()
    for col in df_excel.select_dtypes(include="object").columns:
        df_excel[col] = df_excel[col].apply(strip_illegal_chars)

    # Tag frequency summary
    tag_counts = {}
    for tags_str in df["auto_tags"]:
        for tag in str(tags_str).split("|"):
            tag = tag.strip()
            if tag and tag != "untagged":
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

    summary = pd.DataFrame(
        sorted(tag_counts.items(), key=lambda x: -x[1]),
        columns=["tag", "count"]
    )
    summary["pct_of_total"] = (summary["count"] / len(df) * 100).round(1)

    # Severity distribution
    severity_dist = (
        df.groupby("severity").agg(
            count         = ("severity", "count"),
            avg_sentiment = ("sentiment_compound", "mean")
        ).round(3).reset_index()
    )

    # Write Excel
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        df_sorted = df_excel.sort_values(
            by=["auto_tags", "severity"],
            ascending=[True, False]
        ).reset_index(drop=True)

        df_sorted.to_excel(
            writer, sheet_name="tagged_reviews", index=False
        )
        summary.to_excel(
            writer, sheet_name="tag_frequency", index=False
        )
        severity_dist.to_excel(
            writer, sheet_name="severity_distribution", index=False
        )

        # Top 5 most severe quotes per theme for manual review context
        for tag in list(tag_counts.keys())[:6]:
            mask    = df["auto_tags"].str.contains(tag, na=False)
            samples = df[mask].nsmallest(5, "sentiment_compound")[
                ["source", "fc_role", "severity",
                 "sentiment_compound", "text_content"]
            ].copy()
            for col in samples.select_dtypes(include="object").columns:
                samples[col] = samples[col].apply(strip_illegal_chars)
            samples.to_excel(
                writer, sheet_name=f"ex_{tag[:25]}", index=False
            )

    print(f"Excel saved → {OUTPUT_XLSX}")
    print(f"\nTag frequency:")
    print(summary.to_string(index=False))
    print(f"\nSeverity distribution:")
    print(severity_dist.to_string(index=False))
    print(f"\nNext: open {OUTPUT_XLSX} and do manual review")


if __name__ == "__main__":
    main()