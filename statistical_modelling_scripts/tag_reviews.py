import sqlite3
from pathlib import Path
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re, time
from sentence_transformers import SentenceTransformer, util
import torch
from joblib import Parallel, delayed

'''
Uses a hybrid approach for tagging reviews: First regex for clear cut pain point acronyms, then similarity embeddings as second layer
which are calculated relative to LABEL_DESCRIPTIONS uncovered through BERTopic scan. Uses vader for severity considerations of reviews
'''

DB_PATH = "fc_reviews.db"
OUTPUT_XLSX = "tagged_reviews.xlsx"

THRESHOLD = 0.45 #Threshold for cosine similarity based embedding 

#Label description to be updated after BERTopic discovered topics 
LABEL_DESCRIPTIONS = {
    #Pass 1
    "scheduling_pay": (
        "shift hours cut, UPT balance low, PTO denied, pay disputes, "
        "schedule changes without notice, not enough hours, overtime, "
        "time off unpaid, UPT negative, pto request denied"
    ),
    "rate_pressure": (
        "picking rate, stow rate, pack rate, rate targets, UPH, "
        "units per hour, can't make rate, fired for rate, "
        "write up for rate, items per hour, rate anxiety, pace too fast"
    ),
    "medical_leave": (
        "LOA denied, leave of absence, doctor note required, "
        "COVID leave, FMLA, return to work, disability accommodation, "
        "injury leave, medical documentation, intermittent leave"
    ),
    "management_hr": (
        "manager told me, HR said, supervisor unfair, favoritism, "
        "write up, disciplinary action, no communication from manager, "
        "last minute changes, manager inconsistent, HR ignored me"
    ),
    "vto_hours": (
        "VTO offered, forced VTO, hours cut, shift cancelled, "
        "MTO, not enough work, sent home early, unpaid, "
        "voluntary time off, mandatory time off, tariffs reducing hours"
    ),
    "facility_conditions": (
        "bathroom access denied, toilet conditions, break room, "
        "smell in bathroom, TOT, time off task, no time for bathroom, "
        "warehouse temperature, unsafe facility, stall broken"
    ),
    "badge_conversion": (
        "blue badge, white badge, seasonal to permanent, "
        "not converted to full time, badge status, rehire seasonal, "
        "seasonal ended, temp to perm, conversion denied"
    ),
    "termination_rehire": (
        "fired from amazon, terminated, got rehired, reapply after firing, "
        "UPT exhausted terminated, negative UPT, rehire eligibility, "
        "termination appeal, let go, separation"
    ),
    "physical_strain": (
        "foot pain, shoes hurt, standing all day, insoles needed, "
        "back pain, wrist pain, repetitive strain, safety shoes zappos, "
        "toe pain, body aches, injury from standing, plantar fasciitis"
    ),

    #Pass 2
    "write_ups": (
        "written up, write up received, coached, formal warning, "
        "disciplinary write up, write up for attendance, "
        "write up for rate, write up unfair, coaching session"
    ),
    "mental_health": (
        "mental health struggling, feel like giving up, exhausted emotionally, "
        "depressed at work, anxiety about job, burnout, can't cope, "
        "mental breakdown, crying at work, feel invisible, drained"
    ),
    "meal_break_policy": (
        "lunch break denied, meal break too short, food in bag checked, "
        "metal detector lunch, break room conditions, "
        "not enough time to eat, skipping lunch, break policy"
    ),
    "pregnancy_benefits": (
        "pregnant at amazon, maternity leave, pregnancy accommodation, "
        "light duty denied, pregnancy discrimination, "
        "insurance coverage pregnancy, FMLA pregnancy, prenatal"
    ),
    "bereavement_leave": (
        "bereavement leave denied, death in family, funeral proof required, "
        "obituary for leave, family member passed away, "
        "bereavement policy, days off for death, grief leave"
    ),
    "pto_vet_time": (
        "VET time, vacation time denied, PTO balance, "
        "personal time off, vacation request rejected, "
        "school time off, education leave, VET hours"
    ),
    "atoz_app_issues": (
        "A to Z app broken, AtoZ login issues, password reset failed, "
        "amazon account locked, schedule not showing, "
        "app not working, can't access AtoZ, email not received"
    ),
    "peak_season": (
        "peak season stress, prime day, MET day mandatory, "
        "peak schedule forced, holiday season overworked, "
        "peak no VTO, mandatory overtime peak, Q4 exhaustion"
    ),
    "career_development": (
        "tuition reimbursement denied, Career Choice program, "
        "classes while working, education benefit, skill development, "
        "promotion denied, no growth, career path unclear"
    ),
    "union_voa": (
        "Voice of Associate, VOA ignored, union organizing, "
        "union vote, worker rights, collective bargaining, "
        "associate feedback ignored, VOA board, union sentiment"
    )
}

#For straightforward amazon workplace acronyms, using regex approach for tagging 
REGEX = {
    "facility_conditions": [r"\btot\b", r"\btime off task\b"],
    "rate_pressure":       [r"\buph\b", r"\bunits per hour\b"],
    "termination_rehire":  [r"\bupt\b.*\bnegative\b", r"\bnegative upt\b"],
    "atoz_app_issues":     [r"\batoz\b", r"\ba to z app\b"],
    "peak_season":         [r"\bmet day\b", r"\bprime day\b"],
    "bereavement_leave":   [r"\bbereavement\b"],
    "pto_vet_time":        [r"\bvet time\b", r"\bvet hours\b"],
}

#VADER severity thresholds
#compound_score ranges from -1.0 (negative) to +1.0 (positive)
SEVERITY_HIGH = -0.6
SEVERITY_LOW = -0.05
SEVERITY_MED = -0.2

def strip_illegal_char(text):
    '''
    Removes illegal characters like non-printable unicode, zero width spaces etc that cannot be rendered to excel 
    '''
    if not isinstance(text, str):
        return text
    # Remove zero-width spaces and other invisible Unicode
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", text)
    # Remove ASCII control characters (except tab, newline, carriage return)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text



def load_corpus(db_path = DB_PATH, collection_pass = "broad"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM broad_corpus WHERE collection_pass = ?", conn, params= (collection_pass,))
    conn.close()
    print(f"Loaded {len(df)} rows (pass: {collection_pass})")
    return df

def get_device():
    '''
    Utilising Apple's M series chip feature for faster performance by Sentence Transformer
    Sentence transformers on MacBookAir already uses Apple's MPS (Metal Perfromance Shaders) acceleration after setup
    which is arguably faster than multiprocessing - 3-5x faster than single core cpu 
    '''
    if torch.backends.mps.is_available():
        return "mps" #Apple's silicon gpu acceleration
    elif torch.cuda.is_available():
        return "cuda" #NVIDIA gpu
    else:
        return "cpu"


#Using VADER for senitment analysis as it natively handles nuances of social media communication including emphasis with all caps,
#and punctuation intensity with minial text cleaning neccessity

analyzer = SentimentIntensityAnalyzer()

def compute_sentiment(text):
    '''
    Returns VADER compund score and severity label 
    '''
    if not isinstance(text, str) or not text.strip():
        return 0.0, "unscored"
    
    compound = analyzer.polarity_scores(text)["compound"]

    if compound <= SEVERITY_HIGH:
        severity = "high"
    elif compound <= SEVERITY_MED:
        severity = "medium"
    elif compound <= SEVERITY_LOW:
        severity = "low"
    else:
        severity = "unscored"
    return compound, severity


def build_severity_col(df):
    print("Computing VADER sentiment scores using parallel approach")

    #Parallel across all CPU cores, n_jobs=-1 uses all available cpu cores ( 8 cores-Mac): 5-6x faster for large corpora (enabling scaling)
    results = Parallel(n_jobs = -1, backend="loky")(
        delayed(compute_sentiment)(text) for text in df["text_content"].fillna("")
    )
    df["sentiment_compound"] = [result[0] for result in results]
    df["severity"] = [result[1] for result in results]
    df["sentiment_label"] = df["sentiment_compound"].apply(
        lambda c: "positive" if c>=0.05 else ("negative" if c <= -0.05 else "neutral")
    )
    #Not inlcuding the previous way
    '''
    results = df["text_content"].apply(
        lambda t: pd.Series(
            compute_sentiment(t), index = ["senitment_compound", "severity"]
        )
    )
    df["sentiment_compound"] = results["sentiment_compound"]
    df["severity"] = results["severity"]
    df["sentiment_label"] = df["sentiment_compound"].apply(
        lambda c: "positive" if c >= 0.05
        else( "negative" if c <= -0.05  else "neutral")
    )
    '''
    #Printing distribution
    dist = df["severity"].value_counts()
    print(f"Severity Distribution : {dist.to_dict()}")
    return df

#HYBRID Tagging
def layer1_regex(df):
    for tag, patterns in REGEX.items():
        combined = "|".join(patterns)
        df[f"tag_{tag}"] = df["text_content"].str.contains(
            combined, case = False, regex=True, na = False
        )
    return df

def layer2_embedding(df, threshold = THRESHOLD):
    '''
    Embedding semantic similarity and assigning tags when cosine_similarity >= threshold.
    Similarity calculated relative to label descriptions (treated as vectors). 
    Does not employ fuzzy matching or approx sting matching principles as it is not viable for large datasets and we
    priortize semantic similarity over character matches for our purpose.
    Moreover, this is better than regex as it understands negation and paraphrase
    '''
    print("Loading sentence transformer model as used in BERTopic")
    model = SentenceTransformer("all-MiniLM-L6-v2", device=get_device())
    labels = list(LABEL_DESCRIPTIONS.keys())
    descs = list(LABEL_DESCRIPTIONS.values())

    print("Vectorizing label descriptions")
    descs_embeddings = model.encode(descs, show_progress_bar=True, convert_to_tensor=True)
    docs = df["text_content"].fillna("").tolist()
    print(f"Encoding {len(docs)} documents")

    docs_embeddings = model.encode(docs, show_progress_bar=True, convert_to_tensor=True, batch_size=32)

    #Using single matrix operation for implementing cosine similarity matrix
    similarities = util.cos_sim(docs_embeddings, descs_embeddings)
    tag_matrix = (similarities>=threshold).cpu().numpy()

    for i, label in enumerate(labels):
        col = f"tag_{label}"
        if col not in df.columns:
            df[col] = False
        df[col] = df[col]|tag_matrix[:, i]

    tagged = df[[f"tag_{label}" for label in labels]].any(axis=1).sum()
    print(f"Embedding layer tagged {tagged}/{len(df)} rows")
    return df


def build_auto_col(df):
    '''
    Combines boolean tag columns into pipe-separated strings, to be used in Excel manual review step
    '''
    labels = list(LABEL_DESCRIPTIONS.keys())
    tag_cols = [f"tag_{label}" for label in labels]

    df["auto_tags"] = df[tag_cols].apply(
        lambda row: "|".join(label.replace(f"tag_", "") for label in tag_cols if row[label]) or "untagged", axis=1
    )

    n_tagged = (df["auto_tags"]!="untagged").sum()
    n_untagged = (df["auto_tags"] == "untagged").sum()
    print(f"\nTagging complete: {n_tagged} tagged | "
          f"{n_untagged} untagged ({n_untagged/len(df)*100:.1f}%)")
    return df

def build_hybrid_col(df):
    for label in LABEL_DESCRIPTIONS.keys():
        df[f"tag_{label}"] = False

    df = layer1_regex(df)
    df = layer2_embedding(df, threshold = THRESHOLD)
    df = build_auto_col(df)
    return df

def add_manual_col(df):
    '''
    Columns created for manual review in Excel
    '''
    df["manual_tags"] = "" #For correcting or extending auto_tags
    df["primary_theme"] = "" #one dominant theme idenitifed
    df["fc_role"] = "" #e.g stow, picker, manager
    df["keep"] = "yes"  #Could be marked no to remove noise
    return df

def save_outputs(df):

    #For SQL
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("tagged_reviews", conn, if_exists="replace", index=False)
    conn.close()

    print(f"SAVED TO SQL: 'tagged_reviews' ")

    df_excel = df.copy()
    #Cleaning text xolumns for excel using strip_illegal_chars
    for col in df_excel.select_dtypes(include = "object").columns: 
        df_excel[col] = df_excel[col].apply(strip_illegal_char)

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


    #Severity distribution
    severity_dist = (df.groupby("severity").agg(
        count = ("severity", "count"), 
        avg_sentiment = ("sentiment_compound", "mean")
    ).round(3).reset_index()
    )

    #Excel
    with pd.ExcelWriter(OUTPUT_XLSX, engine = "openpyxl") as writer:
        #First comes untagged reviews for manual reviewing
        df_sorted = df.sort_values(by= ["auto_tags", "severity"], ascending = [True, False]).reset_index(drop=True)
        df_sorted.to_excel(writer, sheet_name = "tagged_reviews", index=False )
        summary.to_excel(
            writer, sheet_name="tag_frequency", index=False
        )
        severity_dist.to_excel(writer, sheet_name = "severity_distribution", index=False)

        #Top 5 Example Quotes per theme for contextual checking during manual review
        for tag in list(tag_counts.keys())[:6]:
            mask    = df["auto_tags"].str.contains(tag, na=False)
            samples = df[mask].nsmallest(5, "sentiment_compound")[
                ["source", "fc_role", "severity",
                 "sentiment_compound", "text_content"]
            ]
            samples.to_excel(
                writer, sheet_name=f"ex_{tag[:25]}", index=False
            )

        print(f"Excel saved to {OUTPUT_XLSX}")


def main():
    df = load_corpus(DB_PATH, collection_pass = "broad")
    df = df[df["text_content"].str.len().fillna(0) >=30].copy()
    df = df.reset_index(drop = True)

    df = build_severity_col(df)
    df = build_hybrid_col(df)
    df = add_manual_col(df)

    save_outputs(df)

    print(f"Next: open {OUTPUT_XLSX}")
    print(f"  Fill in: fc_role, primary_theme, manual_tags")
    print(f"  Mark noise rows: keep = no")
    print(f"  Then run: analyze_themes.py")

if __name__ == "__main__":
    main()




