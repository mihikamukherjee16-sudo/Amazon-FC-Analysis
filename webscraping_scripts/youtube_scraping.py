from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api import NoTranscriptFound
import yt_dlp
import csv, time, sqlite3
import pandas as pd
from pathlib import Path
from youtube_transcript_api.proxies import WebshareProxyConfig


RAW_PROXIES = ["http://ryxzgngi:kpfwi6wphby0@31.59.20.176:6754/", "http://ryxzgngi:kpfwi6wphby0@31.56.127.193:7684/", 
               "http://ryxzgngi:kpfwi6wphby0@45.38.107.97:6014/", "http://ryxzgngi:kpfwi6wphby0@198.105.121.200:6462/",
                "http://ryxzgngi:kpfwi6wphby0@64.137.96.74:6641/", "http://ryxzgngi:kpfwi6wphby0@198.23.243.226:6361/",
                 "http://ryxzgngi:kpfwi6wphby0@2.57.21.2:7239/", "http://ryxzgngi:kpfwi6wphby0@38.154.185.97:6370/",
                  "http://ryxzgngi:kpfwi6wphby0@142.111.67.146:5611/", "http://ryxzgngi:kpfwi6wphby0@191.96.254.138:6185/" ]

ROOT_PATH  = Path("/Users/mihikamukherjee/Documents/AmazonFC-Analysis")
OUTPUT_CSV = ROOT_PATH / "youtube_raw.csv"
DB_PATH    = ROOT_PATH / "fc_reviews.db"

HEADERS = {"User-Agent": "Mozilla/5.0 (fc_research project)"}

SEARCH_TERMS = [
    "amazon fulfillment center day in my life",
    "amazon warehouse review",
    "amazon warehouse reaction",
    "amazon fulfillment center experience",
    "amazon FC night shift",
    "amazon FC day shift"
    "amazon associate life",
    "amazon warehouse employee experience",
]

RESULTS_PER_TERM = 5

#Returns a list of tuples (video_id, title and upload_date) for a certain search query
#Uses yt-dlp Github rep: https://github.com/yt-dlp/yt-dlp/blob/master/README.md#embedding-yt-dlp as reference
def get_video_ids(query, limit=10):
    ydl_opts = {"quiet": True, "mo_warnings" : True, "extract_flat": True, "playlist_items": f"1:{limit}"}
    search_url = f"ytsearch{limit}:{query}"
    results = []
    try: 
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(search_url, download = False)
            for entry in info.get("entries", []):
                video_id = entry.get("id")
                title = entry.get("title", "")
                upload_date = entry.get("upload_date", "")
                if upload_date and len(upload_date) == 8:
                    upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                if video_id:
                    results.append((video_id, title, upload_date))
    except Exception as e:
            print(f"Search Error for {query}: {e}")

    return results



def get_transcript(video_id):
    try:
        fetched_transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        return " ".join([transcript.text for transcript in fetched_transcript])
    
    except NoTranscriptFound:
        return None
    except Exception as e:
        print(f"Transcript Error for {video_id}: {e}")
        return None


def scrape():
    rows = []
    seen_ids = set()

    for term in SEARCH_TERMS:
        videos = get_video_ids(term, limit = RESULTS_PER_TERM)
        
        for video_id, title, published in videos:
            if video_id in seen_ids:
                continue
            seen_ids.add(video_id)

            transcript = get_transcript(video_id)
            if not transcript:
                print(f"No transcript available, skipping {title}")
                continue

            rows.append({
                "source":          "youtube",
                "subreddit":       "",        # not applicable, kept for schema consistency
                "data_type":       "transcript",
                "collection_pass": "broad",   # YouTube is always broad pass
                "date":            published,
                "title":           title,
                "text_content":    transcript[:5000],
                "score":           0,         # not applicable
                "num_comments":    0,         # not applicable
                "author":          "",        # not applicable
                "id":              video_id,
                "url":             f"https://youtube.com/watch?v={video_id}",
                "search_term":     term,
                "role":            "",
            })

            time.sleep(5.0) #To prevent being blocked as a bot and simulate human time margin for web requests

    return rows


def save_outputs(rows):
    if not rows:
        print(f"No transcript rows found")
        return None
    
    #CSV OUTPUT FORMAT
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding = 'utf-8')
    print(f"CSV SAVED TO: {OUTPUT_CSV}")
    
    #SQL OUTPUT FORMAT
    df = pd.DataFrame(rows)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("broad_corpus", conn, if_exists = "append", index=False)
    conn.close()
    print(f"SQLITE SAVED TO: {DB_PATH}")


def main():
    rows = scrape()
    save_outputs(rows)
    print(f"YOUTUBE scraping - Broad Pass")

if __name__ == "__main__":
    main()
    

                
