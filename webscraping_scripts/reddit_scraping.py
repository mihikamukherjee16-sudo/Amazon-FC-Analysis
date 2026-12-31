import requests, time
import asyncio
import aiohttp
import ssl
import certifi

import pandas as pd
from pathlib import Path

FILE_NAME = "raw_reddit.csv"
ROOT_PATH = Path("/Users/mihikamukherjee/Documents/AmazonFC-Analysis")

#Reddit has publicly exposed json endpoints for subreddit title and body without requiring API key 
#Caveat: Cannot access comments in the subreddit r/AmazonFC

SUBREDDITS = ["AmazonFC", "AmazonFCEmployees", "whitecollar"]
HEADERS = {"User-Agent" : "Mozilla/5.0 (fc_research project)"}
POSTS_URL    = "https://arctic-shift.photon-reddit.com/api/posts/search"
COMMENTS_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
MAX_RECORD = 500
MAX_CONCURRENT = 1

BROAD_TERMS = [
    "working at amazon warehouse",
    "amazon associate life",
    "amazon fulfillment job",
    "amazon night shift",
    "amazon day shift",
    "warehouse",
    "associate",
    "stow",
    "picker",
    "pack",
    "night shift",
    "day shift",
    "rate",
    "manager",
    "quit",
    "injury",
    "UPT",
    "TOT",
    "burnout",
    "health"
    "tired",]

SPECIFIC_TERMS = ["burnout", "rate", "TOT", "recognition", "manager",
    "write up", "UPT", "mental health", "quit", "injury",
    "break", "night shift", "communication"]

async def test_connection():
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector   = aiohttp.TCPConnector(ssl=ssl_context)
    url    = "https://arctic-shift.photon-reddit.com/api/posts/search"
    params = {"subreddit": "AmazonFC", "title": "amazon", "limit": "2"}

    async with aiohttp.ClientSession(headers=HEADERS, connector=connector) as session:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as response:
            print(f"Status: {response.status}")
            data = await response.json()
            print(f"Records returned: {len(data.get('data', []))}")
            if data.get("data"):
                print(f"First title: {data['data'][0].get('title', 'N/A')}")

def unix_to_date(timestamp):
    try:
        return time.strftime("%Y-%m-%d", time.gmtime(int(timestamp)))
    except:
        return ""
    
async def safe_get(session, semaphore, url, params, retries = 3):
    for attempt in range(retries):
        try:
            async with semaphore:
                async with session.get(url, params=params, timeout = aiohttp.ClientTimeout(total = 15)) as response:
                    if response.status == 200:
                        return await response.json()
                    print(f"  HTTP {response.status}, attempt {attempt + 1}/{retries}")
        except aiohttp.ServerTimeoutError:
            print(f"Timeout, attempt {attempt + 1}/{retries}")
        except aiohttp.ClientConnectionError:
            print(f"  Connection error, attempt {attempt + 1}/{retries}")
        except Exception as e:
            print(f"Unexpected error: {e}, attempt {attempt + 1}/{retries}")

        await asyncio.sleep(5*(attempt+1))

    print("Gave up")
    return None


async def fetch_page(session, semaphore, url, subreddit, term, max_record, data_type):
    #semaphore limits how many requests run at once while using concurrency to run multiple simultaneous requests at once
    before = None
    results = []

    while len(results) < max_record:
        if data_type == "post":
            search_params = {"title": term}
        else:
            search_params = {"body": term}
        params = {
            "subreddit": subreddit,
            "limit": 100,
            "sort": "desc",
            "sort_type": "created_utc",
            **search_params,
        }

        if before:
            params["after"] = before

         #Enforce MAX_CONCURRENT_LIMIT to prevent API rate limiting (pullpush-community-driven server-Limited capacity)
        try:
            data = await safe_get(session, semaphore, url, params= params)
                    #aiohttp is asynchronous HTTP client and server framework, handle mutliple concurrent web requests without blocking my program
            if data is None:
                print(f"  Stopping pagination for '{term}' in r/{subreddit}.")
                break  
                    
            batch = data.get("data", [])
            if not batch:
                break


        except Exception as e:
                print(f"Error getting {term} : {e}")
                break
        
        if not batch:
            break
        results.extend(batch)
        before = int(batch[-1]["created_utc"])
        print(f"  r/{subreddit} | '{term}' | {len(results)} so far")
        await asyncio.sleep(4.0)

    return results[:max_record]


def parse_post(post, subreddit, term, collection_pass):
    body = post.get("selftext", "")
    if not body or body in ["[deleted]", "[removed]"]:
        return None
    return {
        "source":          "reddit",
        "subreddit":       subreddit,
        "data_type":       "post",
        "collection_pass": collection_pass,
        "date":            unix_to_date(post.get("created_utc")),
        "title":           post.get("title", ""),
        "text_content":    body,
        "score":           post.get("score", 0),
        "num_comments":    post.get("num_comments", 0),
        "author":          post.get("author", ""),
        "id":              post.get("id"),
        "url":             f"https://reddit.com{post.get('permalink', '')}",
        "search_term":     term,
        "role":            "",
    }


def parse_comment(comment, subreddit, term, collection_pass):
    body = comment.get("body", "")
    if not body or body in ["[deleted]", "[removed]"]:
        return None
    return {
        "source":          "reddit",
        "subreddit":       subreddit,
        "data_type":       "comment",
        "collection_pass": collection_pass,
        "date":            unix_to_date(comment.get("created_utc")),
        "title":           "",
        "text_content":    body,
        "score":           comment.get("score", 0),
        "num_comments":    0,
        "author":          comment.get("author", ""),
        "id":              comment.get("id"),
        "url":             f"https://reddit.com/r/{subreddit}/comments/{comment.get('link_id','').replace('t3_','')}",
        "search_term":     term,
        "role":            "",
    }

async def fetch_top_posts(session, semaphore, max_record=500):
    """Pull top r/AmazonFC posts with no keyword filter — pure discovery corpus."""
    identity_terms = ["amazon", "FC", "associate", "warehouse", "shift"]
    results = []
    seen = set()
    for term in identity_terms:
        if len(results) >= max_record:
            break
        before = None
        print(f"  Fetching posts with term: '{term}'")

        while len(results) < max_record:
            params = {
                "subreddit": "AmazonFC",
                "title":     term,
                "limit":     100,
                "sort":      "desc",
                "sort_type": "created_utc",
            }
            if before:
                params["after"] = before

            data = await safe_get(session, semaphore, POSTS_URL, params)
            if not data:
                print(f"    No data returned for '{term}', moving to next term.")
                break

            batch = data.get("data", [])
            if not batch:
                print(f"No more posts for '{term}'.")
                break

            new_count = 0
            for post in data.get("data", []):
               postid = post.get("id")
               if postid in seen:
                   continue
               seen.add(postid)
               results.append(post)
               new_count +=1
            
            print(f" '{term}' batch: {new_count} new | total unique: {len(results)}")

            if new_count == 0: #if entire batch was duplicates then no need for pagination using the loop 
                break
            
            before = int(batch[-1]["created_utc"])
            await asyncio.sleep(2.0)


    print(f"  fetch_top_posts complete: {len(results)} unique posts")
    return results[:max_record]

'''
collection_pass= BROAD_TERMS for unsupervised topic discovery and SPECIFC_TERMS for confirmatory extraction
'''
async def fetch_all_reddit(terms, collection_pass):
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    records = []
    seen_id = set()
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector   = aiohttp.TCPConnector(ssl=ssl_context)

    async with aiohttp.ClientSession(headers = HEADERS, connector=connector) as session:
        print("  Fetching raw top posts from r/AmazonFC...")
        top_posts = await fetch_top_posts(session, semaphore)
        for post in top_posts:
            postid = post.get("id")
            if postid in seen_id:
                continue
            seen_id.add(postid)
            record = parse_post(post, "AmazonFC", "raw_top", collection_pass)
            if record:
                records.append(record)


        tasks = [(sub, term, data_type, url ) for sub in SUBREDDITS for term in terms for data_type, url in [("post", POSTS_URL), ("comment", COMMENTS_URL)]]

         #Run all tasks concurrently 
        results = await asyncio.gather(*[fetch_page(session, semaphore, url, sub, term, MAX_RECORD, data_type) for sub, term, data_type, url in tasks])

        #parse and dedulplicating the results
        for (sub, term, data_type, _), raw_list in zip(tasks,results):
            parser = parse_post if data_type == "post" else parse_comment
            for item in raw_list:
                item_id = item.get("id")
                if item_id in seen_id:
                    continue
                seen_id.add(item_id)
                record = parser(item, sub, term, collection_pass)
                if record:
                    records.append(record)
        return pd.DataFrame(records)
    

def save_output(df, csv_path="reddit_raw.csv"):
        import sqlite3
        df.to_csv(csv_path, index=False, encoding = "utf-8")
        database = sqlite3.connect("fc_reviews.db")
        df.to_sql("broad_corpus", database, if_exists= "append", index=False)
        database.close()
        print(f"SQLITE SAVED: fc_reviews.db")

def main():
        #print(f"Testing connection to arctic shift")
        #asyncio.run(test_connection())
        print("Broad Pass- unsupervised topic discovery for Bert Analysis")
        df = asyncio.run(fetch_all_reddit(BROAD_TERMS, collection_pass = "broad"))
        save_output(df, csv_path="reddit_broad.csv")

if __name__ == "__main__":
    main()









                        





