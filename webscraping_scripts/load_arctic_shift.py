
# Reads the downloaded Arctic Shift JSONL file directly into SQLite
# For file parsing

import json
import sqlite3
import time
import pandas as pd
from pathlib import Path

ROOT_PATH = Path("/Users/mihikamukherjee/Documents/AmazonFC-Analysis")
DB_PATH   = ROOT_PATH / "fc_reviews.db"


POSTS_FILE    = ROOT_PATH / "r_AmazonFC_posts.jsonl"      
COMMENTS_FILE = ROOT_PATH / "r_AmazonFC_comments.jsonl"


def unix_to_date(timestamp):
    try:
        return time.strftime("%Y-%m-%d", time.gmtime(int(timestamp))) #Converts the timestamp (seconds since epoch) into time tuple expressing utc
    except:
        return ""


def parse_posts(filepath):
    rows = []
    path = Path(filepath)

    if not path.exists():
        print(f"File not found: {filepath}")
        return []

    print(f"Reading posts from {path.name}")
    with open(path, 'r' , encoding = 'utf-8') as file:
            for line in file:
                 line = line.strip()
                 if not line:
                      continue
                 try:
                      post = json.loads(line)

                 except json.JSONDecodeError:
                      continue
                 
                 body = post.get("selftext", "").strip()
                 if not body or body in ["[deleted]", "[removed]"]:
                      continue
                 if len(body) < 30:
                      continue
                 
                 rows.append({
                "source":          "reddit",
                "subreddit":       post.get("subreddit", "AmazonFC"),
                "data_type":       "post",
                "collection_pass": "broad",
                "date":            unix_to_date(post.get("created_utc")),
                "title":           post.get("title", ""),
                "text_content":    body,
                "score":           post.get("score", 0),
                "num_comments":    post.get("num_comments", 0),
                "author":          post.get("author", ""),
                "id":              post.get("id", ""),
                "url":             f"https://reddit.com{post.get('permalink', '')}",
                "search_term":     "bulk_download",
                "role":            "",
            })

    print(f"  Parsed {len(rows)} valid posts")
    return rows


def parse_comments(filepath):
    rows = []
    path = Path(filepath)

    if not path.exists():
         print(f"File not found")
         return []

    print(f"Reading comments from {path.name}")
    with open(path, 'r', encoding = 'utf-8') as file:
            for line in file:
                 line = line.strip()
                 if not line:
                      continue
                 try:
                      comment = json.loads(line)

                 except json.JSONDecodeError:
                      continue
                 
                 body = comment.get("selftext", "").strip()
                 if not body or body in ["[deleted]", "[removed]"]:
                      continue

    

                 rows.append({
                "source":          "reddit",
                "subreddit":       comment.get("subreddit", "AmazonFC"),
                "data_type":       "comment",
                "collection_pass": "broad",
                "date":            unix_to_date(comment.get("created_utc")),
                "title":           "",
                "text_content":    body,
                "score":           comment.get("score", 0),
                "num_comments":    0,
                "author":          comment.get("author", ""),
                "id":              comment.get("id", ""),
                "url":             f"https://reddit.com/r/AmazonFC/comments/{comment.get('link_id','').replace('t3_','')}",
                "search_term":     "bulk_download",
                "role":            "",
            })

    print(f"  Parsed {len(rows)} valid comments")
    return rows


def save_to_db(rows, table="broad_corpus"):
    if not rows:
        print("No rows to save.")
        return

    df = pd.DataFrame(rows)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql(table, conn, if_exists="append", index=False)
    conn.close()
    print(f"Saved {len(df)} rows to SQLite '{table}'")
    return df


def main():
    print("Loading Arctic Shift into SQLite\n")

    post_rows = parse_posts(POSTS_FILE)
    comment_rows = parse_comments(COMMENTS_FILE)
    rows = post_rows + comment_rows

    if not rows:
        print("\nNo data loaded. Check that the file paths are correct.")
        print(f"Expected posts file:    {POSTS_FILE}")
        print(f"Expected comments file: {COMMENTS_FILE}")
        return

    df = save_to_db(rows)
    print(f"\nTotal rows in database: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Posts: {(df['data_type']=='post').sum()} | "
          f"Comments: {(df['data_type']=='comment').sum()}")
    print("\nNext: run discover_topics.py")


if __name__ == "__main__":
    main()