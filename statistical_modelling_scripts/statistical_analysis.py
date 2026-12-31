import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2_contingency, ttest_ind, f_oneway
from scipy.stats import shapiro
from statsmodels.stats.proportion import proportion_confint


INPUT_XLSX  = "tagged_reviews.xlsx"
OUTPUT_XLSX = "statistical_report.xlsx"
ALPHA = 0.05

def load_data(input = INPUT_XLSX):
    df = pd.read_excel(input, sheet_name = "tagged_reviews")
    df = df[df["keep"].astype(str).str.lower() == "yes"].copy()
    df["final_tags"] = (
        df["manual_tags"].fillna("").replace("", None).combine_first(df["auto_tags"].fillna(""))
    )
    return df

#TEST 1: Prevalence with Wilson 95% confidence intervals
#HO: theme_prevalence = 0
#How prevalent is each theme and the uncertainty around that estimate given our sample size

def wilson_ci(count, total, confidence = 0.95):
    '''
    Wilson score confidence interval for a proportion 
    Using Wilson as it is more accurate than normal approximation at low prevalence
    - using statsmodels 
    '''
    lower, upper = proportion_confint(count, total, ALPHA, method = "wilson")
    print(f"95% CI: [{lower*100:.1f}%, {upper*100:.1f}%]")
    return lower, upper

def prevalence_analysis(df):
    '''
    Estimating Theme Prevalence with a 95% confidence interval
    '''
    print("TEST 1 — Prevalence with 95% Wilson Confidence Intervals")

    tag_cols = [c for c in df.columns if c.startswith("tag_")]
    rows = []
    total = len(df)

    for col in tag_cols:
        tag = col.replace("tag_", "")
        count = int(df[col].sum())
        if count == 0:
            continue
        lower, upper = wilson_ci(count, total)
        prev = round(count/total * 100, 1)
        rows.append({
            "theme": tag,"count": count,
            "prevalence_pct": prev,"ci_lower_95": lower,"ci_upper_95": upper,
        })
        print(f"{tag:<28} {count:>6} {prev:>5.1f}%  "
              f"[{lower:>5.1f}%, {upper:>5.1f}%]")
        return (pd.DataFrame(rows).sort_values("prevalence_pct", ascendig = False))

#Cohen's D Test
#Measures the pratical effect size of each theme's sentiment difference from the baseline 
# Checks how much more emotinally intense (painful) is a theme over average posts
# Key Metric from persona selection
# Interpretation of values: 0.2: small, 0.5: medium, 0.8: large, >1.0: very large
def cohen_d(group, baseline):
    '''
    returns standardised difference between group and baseline 
    d= (mean_group-mean_baseline)/pooled sd
    Negative d means the group is more negative than the baseline
    '''
    n1, n2 = len(group), len(baseline)
    if n1<2 or n2<2:
        return np.nan
    mean_diff = group.mean() - baseline.mean()
    pooled_sd = np.sqrt(((n1-1) * group.std()**2 + (n2-1) * baseline.std()**2)
        / (n1 + n2 - 2))
    return mean_diff/pooled_sd if pooled_sd != 0 else np.nan

def interpret_d(d):
    if np.isnan(d):
        return "n/a"
    abs_d = abs(d)
    if abs_d >= 1.0:
        return "very large"
    elif abs_d >= 0.8:
        return "large"
    elif abs_d >= 0.5:
        return "medium"
    elif abs_d >= 0.2:
        return "small"
    return "negligible"


def sentiment_analysis(df):
    print("Cohens_d: Practical effect size vs corpus baseline")

    tag_cols = [c for c in df.columns if c.startswith("tag_")]
    groups = []
    labels = []
    baseline = df["sentiment_compound"].dropna()
    
    for col in tag_cols:
        tag = col.repalce("tag_", "")
        subset = df[df[col] == True]["sentiment_compound"].dropna()
        if len(subset) >= 5:
            groups.append(subset.values)
            labels.append(tag)
        
    cohen_rows = []
    #Cohen's d per theme vs baseline
    print(f"\n{'Theme':<28} {'n':>6} {'Mean':>8} {'Std':>7} "
          f"{'Cohen d':>9} {'Magnitude'}")
    
    for col, label in zip([c for c in df.columns if c.startswith("tag_")], labels):
        subset = df[df[col]==True]["sentiment_compound"].dropna()
        d = cohen_d(subset, baseline)
        mag = interpret_d(d)
        cohen_rows.append({
            "theme": label, "n": len(subset), "mean_sentiment": round(subset.mean(), 3), "std_sentiment":round(subset.std(), 3),
            "cohen_d_vs_baseline": round(d, 3) if not np.isnan(d) else None, "effect_magnitude": mag
        })
        cohens_df = (pd.DataFrame(cohen_rows).sort_values("cohen_d_vs_baseline", ascending = False))
        return cohens_df



#Severity distribution per theme
def severity_analysis(df):
    '''
    Calculates severity distribtion per theme and analyzes which themes generate the most high severity responses
    Ranking themes by emotional intensity not only frequency
    '''
    print("severity distribution per theme")

    tag_cols = [c for c in df.columns if c.startswith("tag_")]
    rows = []

    for cols in tag_cols:
        tag = cols.replace("tag_", "")
        subset = df[df[cols] == True]
        if len(subset) < 5:
            continue
        pct_high = round((subset["severity"] == "high").mean()*100, 1)
        pct_medium = round((subset["severity"] == "medium").mean()*100, 1)
        pct_low = round((subset["severity"] == "low").mean()*100, 1)

        rows.append( {
            "theme": tag, "n": len(subset), "pct_high": pct_high, "pct_medium": pct_medium, "pct_low": pct_low, 
            "mean_sentiment":round(subset["sentiment_compound"].mean(), 3)
        })
        print(f"{tag:<28} {len(subset):>6} "
              f"{pct_high:>6.1f}% {pct_medium:>6.1f}% {pct_low:>6.1f}%")
        return (pd.DataFrame(rows).sort_values("pct_high", ascending= False))
    

#Test: Chi_sq 
# HO: Theme prevalence is independent of data source
#Answering the question if each theme is equally prevalent across all sources or not
def chi_square_analysis(df):
    print(f"HO: theme prevalence is independent of source| alpha = {ALPHA}")

    tag_cols = [c for c in tag_cols if c.startswith("tag_")]
    rows = []
    for col in tag_cols:
        tag = col.replace("tag_", "")
        contingency = pd.crosstab(df["source"], df[col])

        if contingency.shape[1] < 2:
            continue
        try: 
            chi2, p, dof, _ = chi2_contingency(contingency)
            rows.append({
                "theme": tag, "chi2":round(chi2, 3),"dof": dof,"p_raw": round(p, 4),
            })
        except Exception:
            continue

    chi_df = pd.DataFrame(rows)
    return chi_df



def main():
    df = load_data()
    if "sentiment_compound" not in df.columns:
        print("ERROR: sentiment_compound column missing.")
        return
    prev_df = prevalence_analysis(df)
    chi_df = chi_square_analysis(df)
    cohens_df = sentiment_analysis(df)
    sev_df = severity_analysis(df)
    
    with pd.ExcelWriter(OUTPUT_XLSX, engine = "openpyxl") as writer:
        prev_df.to_excel(writer, sheet_name = "prevalence_ci", index = False)
        cohens_df.to_excel(writer, sheet_name="cohens_d" , index=False)
        sev_df.to_excel(writer, sheet_name="severity_dist",index=False)

    print(f"\nStatistical report saved: {OUTPUT_XLSX}")

    if __name__ == "__main__":
        main()
