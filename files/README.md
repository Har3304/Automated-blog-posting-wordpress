# WP Auto Blog — Setup & Usage Guide

## Overview

This tool automatically:
1. Fetches trending articles from multiple RSS feeds
2. Extracts trending keywords and clusters articles by topic
3. Validates hotness via Google Trends
4. Scrapes full article content from the top trending links
5. Summarizes content using BART (`facebook/bart-large-cnn`)
6. Generates a full SEO blog using Phi-3-mini
7. Posts the blog to your WordPress site via REST API
8. Repeats on a schedule you define

---

## Requirements

- Python 3.10+
- ~8 GB RAM (for Phi-3-mini)
- GPU optional but recommended
- A WordPress site with REST API enabled (default on all WP installs)

---

## Installation

```bash
# 1. Clone or copy this folder, then:
pip install -r requirements.txt

# 2. Run
python main.py
```

---

## WordPress Setup (IMPORTANT)

The script uses the **WordPress Application Password** system, NOT your wp-admin login password.

### How to create an Application Password:

1. Log in to your WordPress dashboard
2. Go to **Users → Profile** (or **Users → All Users → Edit your user**)
3. Scroll down to **"Application Passwords"** section
4. Enter a name (e.g. `AutoBlog`) and click **"Add New Application Password"**
5. Copy the generated password (shown once) — use this as your password when prompted

> ⚠️ Application Passwords look like: `AbCd EfGh IjKl MnOp QrSt UvWx`  
> Remove the spaces when entering it, or keep them — both work.

### Enable REST API (if blocked):

Some security plugins (Wordfence, iThemes) may block the REST API.  
Make sure `wp-json/wp/v2/posts` is accessible.

To test manually:
```
curl https://yourblog.com/wp-json/wp/v2/posts
```

---

## Running the Script

```bash
python main.py
```

You will be prompted for:
```
WordPress site URL  → https://yourblog.com
WordPress username  → admin
WordPress password  → (your Application Password, input hidden)
Interval            → 6h  (or 30m, 12h, 24h, etc.)
```

---

## Schedule Format

| Input | Meaning         |
|-------|-----------------|
| `30m` | Every 30 minutes|
| `1h`  | Every 1 hour    |
| `6h`  | Every 6 hours   |
| `12h` | Every 12 hours  |
| `24h` | Once per day    |

---

## Output Files

All outputs are saved in the `output/` folder:

```
output/
  blog_20240521_143022.md      ← Generated blog in Markdown
  trends_20240521_143022.csv   ← Trending keyword scores
```

---

## Customising RSS Feeds

Edit the `FEEDS` dictionary in `main.py`:

```python
FEEDS = {
    "my_custom_feed": "https://example.com/rss",
    ...
}
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `401 Unauthorized` from WordPress | Use Application Password, not login password |
| `403 Forbidden` | Check REST API is not blocked by security plugin |
| Phi-3 very slow | Run on a machine with a GPU, or reduce `max_new_tokens` |
| Google Trends fails | It falls back to frequency-based topic selection |
| No articles scraped | Some sites block scrapers; the pipeline still works with fewer articles |
| `torch` not found | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |

---

## Architecture

```
RSS Feeds (8 sources)
    │
    ▼
Article Collection (feedparser)
    │
    ▼
Keyword Extraction (CountVectorizer, n-grams)
    │
    ▼
Semantic Clustering (SentenceTransformer + KMeans)
    │
    ▼
Google Trends Validation (pytrends)
    │
    ▼
Hottest Topic Selected
    │
    ▼
Related Article Links Retrieved
    │
    ▼
Content Scraping (trafilatura + newspaper3k)
    │
    ▼
BART Summarization (facebook/bart-large-cnn)
    │
    ▼
RAG Context Built
    │
    ▼
Phi-3-mini Blog Generation
    │
    ▼
WordPress REST API Post
    │
    ▼
Schedule Next Cycle
```
