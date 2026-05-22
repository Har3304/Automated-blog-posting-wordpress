"""
=============================================================
  WP AUTO BLOG — Trending Topic → Blog → WordPress Pipeline
=============================================================
  Fetches trending articles → Clusters topics → Picks hottest
  → Scrapes content → Summarizes → Generates blog via Phi-3
  → Posts to WordPress REST API → Repeats on schedule
=============================================================
"""

import os
import sys
import time
import json
import re
import getpass
import schedule
import threading

import feedparser
import requests
import pandas as pd
import numpy as np
import trafilatura
import nltk

from datetime import datetime
from collections import Counter
from urllib.parse import urljoin

# NLP / ML
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer

# Google Trends
from pytrends.request import TrendReq

# Summarizer + Generator
from transformers import pipeline as hf_pipeline

# ── Terminal colors ──────────────────────────────────────────
class C:
    HEADER  = "\033[95m"
    BLUE    = "\033[94m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    RED     = "\033[91m"
    BOLD    = "\033[1m"
    END     = "\033[0m"

def banner():
    print(f"""
{C.CYAN}{C.BOLD}
╔══════════════════════════════════════════════════════════╗
║          WP AUTO BLOG  —  Trending → Generate → Post    ║
╚══════════════════════════════════════════════════════════╝
{C.END}""")

def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    color = {
        "INFO":    C.BLUE,
        "OK":      C.GREEN,
        "WARN":    C.YELLOW,
        "ERROR":   C.RED,
        "STEP":    C.CYAN + C.BOLD,
    }.get(level, C.END)
    print(f"{C.BOLD}[{ts}]{C.END} {color}[{level}]{C.END} {msg}")


# =========================================================
# GLOBAL MODELS (loaded once, reused each cycle)
# =========================================================

embedding_model = None
summarizer      = None
generator       = None


def load_models():
    global embedding_model, summarizer, generator

    log("Loading SentenceTransformer (all-MiniLM-L6-v2) …", "STEP")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    log("Loading BART summarizer (facebook/bart-large-cnn) …", "STEP")
    summarizer = hf_pipeline(
        "summarization",
        model="facebook/bart-large-cnn"
    )

    log("Loading Phi-3-mini blog generator …", "STEP")
    generator = hf_pipeline(
        "text-generation",
        model="microsoft/Phi-3-mini-4k-instruct",
        device_map="auto"
    )

    log("All models loaded.", "OK")


# =========================================================
# RSS FEEDS
# =========================================================

FEEDS = {
    "medium_ai":      "https://medium.com/feed/tag/artificial-intelligence",
    "medium_python":  "https://medium.com/feed/tag/python",
    "devto_python":   "https://dev.to/feed/tag/python",
    "devto_ai":       "https://dev.to/feed/tag/ai",
    "hashnode_ai":    "https://hashnode.com/n/ai/rss",
    "techcrunch_ai":  "https://techcrunch.com/category/artificial-intelligence/feed/",
    "venturebeat_ai": "https://venturebeat.com/category/ai/feed/",
    "towardsdatascience": "https://towardsdatascience.com/feed",
}


# =========================================================
# STEP 1 — COLLECT ARTICLES (with links)
# =========================================================

def collect_articles():
    log("Collecting articles from RSS feeds …", "STEP")
    all_articles = []

    for source, url in FEEDS.items():
        try:
            feed = feedparser.parse(url)
            count = 0
            for entry in feed.entries:
                link = entry.get("link", "")
                if not link:
                    continue
                all_articles.append({
                    "source":    source,
                    "title":     entry.get("title", "").strip(),
                    "link":      link,
                    "published": entry.get("published", ""),
                    "summary":   entry.get("summary", ""),
                })
                count += 1
            log(f"  {source}: {count} articles", "OK")
        except Exception as e:
            log(f"  {source}: failed — {e}", "WARN")

    df = pd.DataFrame(all_articles).drop_duplicates(subset="title")
    df = df[df["title"].str.len() > 10].reset_index(drop=True)
    log(f"Total unique articles: {len(df)}", "OK")
    return df


# =========================================================
# STEP 2 — EXTRACT TRENDING KEYWORDS
# =========================================================

def extract_keywords(df, top_n=20):
    log("Extracting trending keywords from titles …", "STEP")
    titles = df["title"].tolist()

    vectorizer = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=200
    )
    X = vectorizer.fit_transform(titles)
    keywords  = vectorizer.get_feature_names_out()
    freqs     = X.sum(axis=0).A1

    trend_df = pd.DataFrame({"keyword": keywords, "score": freqs})
    trend_df.sort_values("score", ascending=False, inplace=True)
    trend_df.reset_index(drop=True, inplace=True)

    log(f"Top keywords: {trend_df.head(5)['keyword'].tolist()}", "OK")
    return trend_df


# =========================================================
# STEP 3 — EMBEDDINGS + CLUSTERING
# =========================================================

def cluster_articles(df):
    log("Generating title embeddings …", "STEP")
    embeddings = embedding_model.encode(df["title"].tolist(), show_progress_bar=False)

    log("Finding optimal cluster count …", "STEP")
    scores = []
    max_k  = min(10, len(df) - 1)
    for n in range(2, max_k + 1):
        km     = KMeans(n_clusters=n, random_state=42, n_init="auto")
        labels = km.fit_predict(embeddings)
        score  = silhouette_score(embeddings, labels)
        scores.append((n, score))

    best_n = max(scores, key=lambda x: x[1])[0]
    log(f"Best cluster count: {best_n}", "OK")

    km = KMeans(n_clusters=best_n, random_state=42, n_init="auto")
    df = df.copy()
    df["cluster"] = km.fit_predict(embeddings)
    return df, embeddings


# =========================================================
# STEP 4 — GOOGLE TRENDS VALIDATION
# =========================================================

def validate_with_trends(trend_df):
    log("Validating keywords with Google Trends …", "STEP")
    top_keywords = trend_df.head(5)["keyword"].tolist()

    try:
        pytrends = TrendReq(hl="en-US", tz=330)
        pytrends.build_payload(top_keywords, timeframe="today 3-m")
        trend_data = pytrends.interest_over_time()

        growth_scores = {}
        for kw in top_keywords:
            if kw in trend_data.columns:
                values = trend_data[kw].values
                if len(values) >= 2 and values[-2] != 0:
                    growth = ((values[-1] - values[-2]) / values[-2]) * 100
                else:
                    growth = float(values[-1]) if len(values) else 0
                growth_scores[kw] = growth

        if growth_scores:
            selected = max(growth_scores, key=growth_scores.get)
            log(f"Growth scores: {growth_scores}", "OK")
            log(f"Hottest topic (Trends): {selected}", "OK")
            return selected, growth_scores

    except Exception as e:
        log(f"Google Trends failed ({e}), falling back to frequency.", "WARN")

    # Fallback: top frequency keyword
    selected = trend_df.iloc[0]["keyword"]
    log(f"Hottest topic (fallback): {selected}", "OK")
    return selected, {}


# =========================================================
# STEP 5 — FIND RELATED ARTICLE LINKS
# =========================================================

def find_related_links(df, topic, cluster_df):
    log(f"Finding articles related to: '{topic}' …", "STEP")

    # Direct title match first
    mask = df["title"].str.contains(topic, case=False, na=False)
    related = df[mask].copy()

    # Supplement with cluster-mates if too few
    if len(related) < 3 and "cluster" in cluster_df.columns:
        # Find the cluster with the most topic matches
        if len(related) > 0:
            dominant_cluster = related.iloc[0]["cluster"]
        else:
            dominant_cluster = cluster_df["cluster"].value_counts().idxmax()
        cluster_members = cluster_df[cluster_df["cluster"] == dominant_cluster]
        related = pd.concat([related, cluster_members]).drop_duplicates("link")

    related = related.head(8)
    log(f"Found {len(related)} related articles.", "OK")
    return related


# =========================================================
# STEP 6 — SCRAPE ARTICLE CONTENT
# =========================================================

def scrape_article(url: str) -> str:
    try:
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(downloaded)
        if text and len(text) > 300:
            return text[:6000]
    except Exception:
        pass

    try:
        from newspaper import Article
        art = Article(url)
        art.download()
        art.parse()
        if len(art.text) > 300:
            return art.text[:6000]
    except Exception:
        pass

    return ""


def scrape_all(related_df, max_articles=5):
    log("Scraping article content …", "STEP")
    texts = []
    links = related_df["link"].tolist()

    for url in links[:max_articles]:
        log(f"  Scraping: {url[:80]} …")
        text = scrape_article(url)
        if text:
            texts.append(text)
            log(f"  ✓ {len(text)} chars", "OK")
        else:
            log(f"  ✗ Could not extract content", "WARN")

    log(f"Scraped {len(texts)} articles.", "OK")
    return texts


# =========================================================
# STEP 7 — SUMMARIZE ARTICLES (BART)
# =========================================================

def summarize_articles(texts):
    log("Summarizing articles with BART …", "STEP")
    summaries = []

    for i, text in enumerate(texts):
        try:
            result = summarizer(
                text,
                max_length=200,
                min_length=60,
                do_sample=False
            )
            s = result[0]["summary_text"]
            summaries.append(s)
            log(f"  Summary {i+1}: {s[:80]} …", "OK")
        except Exception as e:
            log(f"  Summary {i+1} failed: {e}", "WARN")

    log(f"Generated {len(summaries)} summaries.", "OK")
    return summaries


# =========================================================
# STEP 8 — GENERATE BLOG (Phi-3)
# =========================================================

def generate_blog(topic: str, summaries: list) -> tuple[str, str]:
    log("Generating blog with Phi-3-mini …", "STEP")

    rag_context = "\n\n".join(summaries) if summaries else \
        f"This article covers the latest developments in {topic}."

    seo_title = (
        f"{topic.title()}: Trends, Applications, Challenges & Future Scope "
        f"[{datetime.now().year}]"
    )

    prompt = f"""<|user|>
You are an expert technology blogger writing for a professional audience.

Write a complete, well-structured, SEO-optimized blog post on the following topic.
Use the provided research summaries as factual grounding.

TOPIC: {topic}

RESEARCH SUMMARIES:
{rag_context}

REQUIREMENTS:
- Professional, engaging, human-like writing
- No hallucination — stay grounded in the summaries
- Use Markdown headings (##)
- Include practical examples
- Avoid repetition
- Minimum 800 words

STRUCTURE:
## Introduction
## Why {topic.title()} Is Trending Right Now
## Real-World Applications
## Key Benefits
## Challenges and Limitations
## Future Scope
## Final Thoughts
<|end|>
<|assistant|>
"""

    try:
        result = generator(
            prompt,
            max_new_tokens=1500,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            do_sample=True
        )
        raw = result[0]["generated_text"]
        # Strip the prompt portion
        blog_body = raw.split("<|assistant|>")[-1].strip()
    except Exception as e:
        log(f"Generation failed: {e}", "ERROR")
        blog_body = f"## Introduction\n\nAn overview of {topic}.\n\n" + rag_context

    log("Blog generated.", "OK")
    return seo_title, blog_body


# =========================================================
# STEP 9 — POST TO WORDPRESS VIA REST API
# =========================================================

def post_to_wordpress(
    wp_url: str,
    username: str,
    password: str,
    title: str,
    content: str,
    status: str = "publish"
) -> dict:
    log(f"Posting to WordPress: {wp_url} …", "STEP")

    # Convert Markdown → plain HTML (basic)
    html_content = markdown_to_html(content)

    endpoint = urljoin(wp_url.rstrip("/") + "/", "wp-json/wp/v2/posts")

    payload = {
        "title":   title,
        "content": html_content,
        "status":  status,
        "format":  "standard",
    }

    try:
        resp = requests.post(
            endpoint,
            json=payload,
            auth=(username, password),
            timeout=30
        )
        resp.raise_for_status()
        data = resp.json()
        post_url = data.get("link", "")
        post_id  = data.get("id", "")
        log(f"✓ Posted! ID={post_id}  URL={post_url}", "OK")
        return {"success": True, "id": post_id, "url": post_url}

    except requests.exceptions.HTTPError as e:
        log(f"HTTP error: {e} — {resp.text[:300]}", "ERROR")
        return {"success": False, "error": str(e)}
    except Exception as e:
        log(f"Post failed: {e}", "ERROR")
        return {"success": False, "error": str(e)}


def markdown_to_html(md: str) -> str:
    """Minimal Markdown → HTML converter (headings, bold, paragraphs)."""
    lines   = md.split("\n")
    html    = []
    in_para = False

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if in_para:
                html.append("</p>")
                in_para = False
            continue

        # Headings
        if stripped.startswith("#### "):
            if in_para: html.append("</p>"); in_para = False
            html.append(f"<h4>{stripped[5:]}</h4>")
        elif stripped.startswith("### "):
            if in_para: html.append("</p>"); in_para = False
            html.append(f"<h3>{stripped[4:]}</h3>")
        elif stripped.startswith("## "):
            if in_para: html.append("</p>"); in_para = False
            html.append(f"<h2>{stripped[3:]}</h2>")
        elif stripped.startswith("# "):
            if in_para: html.append("</p>"); in_para = False
            html.append(f"<h1>{stripped[2:]}</h1>")
        # List items
        elif stripped.startswith("- ") or stripped.startswith("* "):
            if in_para: html.append("</p>"); in_para = False
            html.append(f"<li>{stripped[2:]}</li>")
        # Paragraph text
        else:
            # Bold **text**
            stripped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", stripped)
            # Italic *text*
            stripped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", stripped)
            if not in_para:
                html.append("<p>")
                in_para = True
            html.append(stripped + " ")

    if in_para:
        html.append("</p>")

    return "\n".join(html)


# =========================================================
# STEP 10 — SAVE LOCALLY
# =========================================================

def save_outputs(topic: str, title: str, blog: str, trend_df: pd.DataFrame):
    os.makedirs("output", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    blog_path  = f"output/blog_{ts}.md"
    trend_path = f"output/trends_{ts}.csv"

    with open(blog_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n{blog}")

    trend_df.to_csv(trend_path, index=False)

    log(f"Blog saved  → {blog_path}", "OK")
    log(f"Trends saved → {trend_path}", "OK")


# =========================================================
# FULL PIPELINE (one cycle)
# =========================================================

def run_pipeline(wp_url: str, wp_user: str, wp_pass: str):
    log("=" * 56, "STEP")
    log("Starting new pipeline cycle …", "STEP")
    log("=" * 56, "STEP")

    try:
        # 1. Collect
        df = collect_articles()
        if df.empty:
            log("No articles fetched. Aborting cycle.", "ERROR")
            return

        # 2. Keywords
        trend_df = extract_keywords(df)

        # 3. Cluster
        clustered_df, _ = cluster_articles(df)

        # 4. Google Trends
        topic, growth = validate_with_trends(trend_df)

        # 5. Related links
        related = find_related_links(clustered_df, topic, clustered_df)

        # 6. Scrape
        texts = scrape_all(related, max_articles=5)

        # 7. Summarize
        summaries = summarize_articles(texts)

        # 8. Generate blog
        seo_title, blog_body = generate_blog(topic, summaries)

        # 9. Save locally
        save_outputs(topic, seo_title, blog_body, trend_df)

        # 10. Post to WordPress
        result = post_to_wordpress(
            wp_url, wp_user, wp_pass,
            title=seo_title,
            content=blog_body
        )

        if result["success"]:
            log(f"✅ Cycle complete! Post live at: {result['url']}", "OK")
        else:
            log(f"❌ WordPress post failed: {result.get('error')}", "ERROR")

    except Exception as e:
        log(f"Pipeline error: {e}", "ERROR")
        import traceback; traceback.print_exc()


# =========================================================
# ENTRY POINT
# =========================================================

# ── Pre-configured WordPress URL ────────────────────────────
WP_URL = "http://localhost/autoblog"


def get_credentials() -> dict:
    """
    Ask only for WordPress username, password, and run interval.
    The WordPress URL is fixed to localhost/myblog.
    """
    print(f"""
{C.BOLD}{C.CYAN}╔══════════════════════════════════════════════════════════╗
║           WordPress  →  localhost/myblog                ║
╚══════════════════════════════════════════════════════════╝{C.END}
  Site URL is pre-set to: {C.GREEN}{WP_URL}{C.END}
  Please enter your WordPress credentials below.
""")

    wp_user = input(f"  {C.BOLD}Username :{C.END} ").strip()

    if not wp_user:
        print(f"{C.RED}Username cannot be empty. Exiting.{C.END}")
        sys.exit(1)

    wp_pass = getpass.getpass(f"  {C.BOLD}Password :{C.END} ")

    if not wp_pass:
        print(f"{C.RED}Password cannot be empty. Exiting.{C.END}")
        sys.exit(1)

    print(f"""
{C.BOLD}{C.CYAN}── Schedule ────────────────────────────────────────────────{C.END}
  How often should new blogs be generated and posted?
  Format:  30m  |  1h  |  6h  |  12h  |  24h
""")

    interval_str = input(f"  {C.BOLD}Interval :{C.END} ").strip().lower()

    match = re.match(r"^(\d+)(h|m)$", interval_str)
    if not match:
        print(f"  {C.YELLOW}Could not parse — defaulting to 6 hours.{C.END}")
        interval_minutes = 360
    else:
        val, unit = int(match.group(1)), match.group(2)
        interval_minutes = val * 60 if unit == "h" else val

    print(f"""
{C.GREEN}{C.BOLD}  ✔  URL      : {WP_URL}
  ✔  Username : {wp_user}
  ✔  Password : {'*' * len(wp_pass)}
  ✔  Interval : every {interval_minutes} minute(s){C.END}
""")

    return {
        "wp_url":           WP_URL,
        "wp_user":          wp_user,
        "wp_pass":          wp_pass,
        "interval_minutes": interval_minutes,
    }


def main():
    nltk.download("punkt", quiet=True)
    banner()

    cfg = get_credentials()

    log("Loading AI models (first run may take a few minutes) …", "STEP")
    load_models()

    wp_url  = cfg["wp_url"]
    wp_user = cfg["wp_user"]
    wp_pass = cfg["wp_pass"]
    mins    = cfg["interval_minutes"]

    log(f"Pipeline will run every {mins} minute(s).", "OK")
    log("Running first cycle now …", "STEP")

    # Run once immediately
    run_pipeline(wp_url, wp_user, wp_pass)

    # Schedule repeating cycles
    schedule.every(mins).minutes.do(
        run_pipeline, wp_url, wp_user, wp_pass
    )

    log(
        f"Scheduler active. Next run in {mins} minute(s). "
        f"Press {C.BOLD}Ctrl+C{C.END} to stop.",
        "OK"
    )

    try:
        while True:
            schedule.run_pending()
            time.sleep(30)
    except KeyboardInterrupt:
        print()
        log("Stopped by user. Goodbye.", "WARN")
        sys.exit(0)


if __name__ == "__main__":
    main()
