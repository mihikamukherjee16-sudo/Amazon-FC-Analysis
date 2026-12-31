import pandas as pd
import sqlite3
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from sklearn.feature_extraction.text import CountVectorizer
'''
Uses BERTopic for unsupervised topic modelling i.e to conduct a semantic analysis and find common themes in the data gathered
from youtube and reddit scraping on AmazonFC. 
Reason for using BERtopic instead of LDA: (Latent Dirichlet Allocation) is probabilitic and word-occurence-frequency based, requires
heavy text cleaning and lemmatization so not ideal for handling raw social media data and needs predetermined no. of topics whie Bertopic 
finds the optimal number of topics on its own which is important for exploratory analysis like this project. LDA employs soft clustering so a single document can belong multiple topics statistically
but since our goal is to ultimately find one representative theme (core workplace pain points ranked from most severe), BERtopic fits better
with its hard clustering. Bertopic is transformer based (DL-clustering-HDBSCAN and vector embeddings and dimensionality reduction-UMAP ) so it 
is specialises in semantic precision, especially for short texts (high human-like interpretability). Tradeoff: Bertopic 
is computationally heavy so speed is very slow for large data but we are not dealing with large academic documents spanning several pages
, only short transcripts, comments, posts etc so it's tolerable. 
'''

DB_PATH = "fc_reviews.db"
TABLE = "broad_corpus"
MODEL_DIR = "bertopic_model"


EXCLUDE_CUSTOMERS = ( r"\b(my order|my package|my delivery|my shipment|prime delivery|"
    r"tracking number|order number|customer service|return policy|"
    r"delivered to wrong|missing package|where is my|refund|"
    r"amazon fresh|whole foods|prime video|kindle|alexa|echo dot|"
    r"amazon stock|amzn|investing|dividend|shareholder|"
    r"crush|ugly|pretty)\b")

def filter_fc(df):
    '''
    Returns filtered copy of df. 
    Using Exclusion Based Filtering: explicitly excluding terms related to consumer interactions, 
    relationship troubles, amazon investing/business, products, hemping remove obviously off topic content while 
    not making assumptions about pain points
    '''
    original = len(df)
    #Remove posts with no meaningful texts
    df = df[df["text_content"].str.len().fillna(0) >= 50].copy()
    print(f"Removed {original - len(df)} too short posts")

    #Remove obvious amazon customer posts
    customer_mask = df["text_content"].str.contains(EXCLUDE_CUSTOMERS, case = False, regex=True, na = False)
    df = df[~customer_mask].copy()
    print(f"After customer filter length: {len(df)}")

    #Remove deleted subreddit posts
    df = df[~df["text_content"].isin(["[deleted]", "[removed]", ""])].copy()

    print(f"Corpus ready for negative filetering: {len(df)}")

    return df



def filter_negative(df, threshold = -0.05):
    '''
    Filter to keep reviews, comments, testimonials etc with a negative compound sentiment score to allow BERTopic to discover topics 
    focused on workplace pain points and not irrelevant themes.
    '''
    analyzer = SentimentIntensityAnalyzer()
    df["sentiment"] = df["text_content"].fillna("").apply(
        lambda t: analyzer.polarity_scores(t)["compound"]
    )
    negative_df = df[df["sentiment"] < threshold].copy()
    print(f"Negaive sentiment docs: {len(negative_df)}")

    return negative_df

def clean_text(text):
    '''
    basic data cleaning to remove extreme noise (not including lemmatization or heavy strip due to native qualities of BERTopic)
    '''
    if not isinstance(text, str):
         return ""
    text = re.sub(r"https?\S+|www\.\S+", "", text) #urls
    text = re.sub(r"\*\*|__|~~|&amp;|&lt;|&gt;", "", text) #reddit markdown
    text = re.sub(r"\s+", " ", text).strip() #whitespace
    return text

def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {TABLE}", conn)
    conn.close()
    
    #data filtering applied
    print(f"Total docs loaded: {len(df)}")
    fc_filter_df = filter_fc(df)
    negative_df = filter_negative(fc_filter_df)
    docs = negative_df["text_content"].fillna("").apply(clean_text).tolist()
    docs = [d for d in docs if len(d.strip()) > 30]
    print(f"Running BERTopic on {len(docs)} docs")
    
    #Load vectorizer model for stop word removal
    #Requirement: stop words must occur in atleast 2 documents and ngram range allows for bigrams like "night shift" etc
    vectorizer_model = CountVectorizer(stop_words= "english", min_df= 2, ngram_range=(1,2)) 

    #Load a custom embedding model - industry standard
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


    #Pass 1: Broad-pass (To find dominant themes in the entire corpus)
    nr_topics= min(12, max(5, len(docs)//50)) #Approx 1 topic per 50 docs (enabling scaling)
    min_topic_size = max(3, len(docs)//100) #Approx 1% of corpus per topic (enabling dynamic scaling)
    topic_model1 = BERTopic(embedding_model = embedding_model, vectorizer_model= vectorizer_model, 
                           nr_topics= nr_topics, min_topic_size = min_topic_size, verbose = True)
 

    #Pass the embedding model into Bertopic 
    topics_1, _ = topic_model1.fit_transform(docs)
    topic_info1 = topic_model1.get_topic_info()
    meaningful = []
    print("Topics found in your data")
    
    outlier_count1 = 0
    for _, row in topic_info1.iterrows():
        if row["Topic"] == -1: #cluster label == -1 means noise so not considered in our analysis
            outlier_count = row["Count"]
            continue
        words = topic_model1.get_topic(row["Topic"]) #returns (top n words, c-tf-idf score) for a specific topic
        top_words = ", ".join([w for w, _ in words[:8]])

        print(f"Topic {row['Topic']:>2} ({row['Count']:>4} docs): {top_words}")

        meaningful.append({"pass":"pass1", "topic_id":row["Topic"],
            "doc_count":row["Count"],"top_words": top_words,"human_label": ""})
        
    print(f"Outlier Topic= -1 count : {outlier_count1}")
    topic_model1.save(MODEL_DIR)

    #Pass 2- To identify minority themes with lower thresholds (large nr_topic and smaller min_topic_size) on outlier docs

    outlier_docs = [doc for doc, t in zip(docs, topics_1) if t==-1]
    print(f"Pass 2: {len(outlier_docs)} outlier docs")

    nr_topics2 = min(15, max(5, len(outlier_docs)//30))
    min_topic_size2 = max(3, len(outlier_docs)//150)

    vectorizer_model2 = CountVectorizer(stop_words = "english", min_df = 2, ngram_range = (1,2) )
    topic_model2 = BERTopic(embedding_model=embedding_model, vectorizer_model=vectorizer_model2, nr_topics = nr_topics2, min_topic_size = min_topic_size2, verbose = True)
    topics2, _ = topic_model2.fit_transform(outlier_docs)
    topic_info2 = topic_model2.get_topic_info()

    print("Topics from Pass 2: Outliers")
    outlier_count2 = 0

    for _, row in topic_info2.iterrows():
            if row["Topic"] == -1:
                outlier_count2 = row["Count"]
                continue
            words     = topic_model2.get_topic(row["Topic"])
            top_words = ", ".join([w for w, _ in words[:8]])
            print(f"  Topic {row['Topic']:>2} ({row['Count']:>5} docs): {top_words}")
            meaningful.append({
                "pass":        "pass2",
                "topic_id":    row["Topic"],
                "doc_count":   row["Count"],
                "top_words":   top_words,
                "human_label": ""
            })

    print(f"  Outliers remaining after Pass 2: {outlier_count2}")
    topic_model2.save(MODEL_DIR + "_pass2")

         

    topic_df = pd.DataFrame(meaningful)
    topic_df.to_csv("bertopic_topics1.csv", index = False)
    print(f"Topic summery saved to 'bertopic_topics.csv'")
        

    topic_model1.save(MODEL_DIR)
    print(f"\nModel saved to ./{MODEL_DIR}/")
    print("\nNow do Step 5: read the topic labels above and update TAG_PATTERNS in tag_reviews.py")

if __name__ == "__main__":
    main()

#Will use set_topic_label() to manually name the representative topics

