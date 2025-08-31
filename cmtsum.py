import os
import re
import asyncio
import json
import time
import hashlib
import urllib.parse
from typing import List, Dict, Set, Any
from dotenv import load_dotenv
from playwright.async_api import async_playwright, Page, Browser
import google.generativeai as genai

# ----------------------
# Environment / Config
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "YOUR_GEMINI_API_KEY"
VIDEO_URL = os.getenv("VIDEO_URL") or "https://www.youtube.com/watch?v=uLFMTJgMdNo"

# Run headless by default; set HEADLESS=false to watch the browser
HEADLESS = os.getenv("HEADLESS", "true").lower() == "true"
MAX_SCROLL_ATTEMPTS = int(os.getenv("MAX_SCROLL_ATTEMPTS", "800"))
# Reduce idle threshold to 5 as requested
IDLE_LIMIT = int(os.getenv("IDLE_LIMIT", "5"))
SCROLL_WAIT = float(os.getenv("SCROLL_WAIT", "1.0"))
BATCH_SIZE_FOR_LLM = int(os.getenv("BATCH_SIZE_FOR_LLM", "200"))

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
LLM_MODEL = os.getenv("LLM_MODEL") or "gemini-2.0-flash"

# ----------------------
# YouTube ID → per-video paths
def extract_youtube_id(url: str) -> str:
    """
    Extract stable YouTube video ID from common URL formats:
    - https://www.youtube.com/watch?v=VIDEOID
    - https://youtu.be/VIDEOID
    - https://www.youtube.com/shorts/VIDEOID
    - https://www.youtube.com/embed/VIDEOID
    - https://www.youtube.com/live/VIDEOID
    """
    try:
        u = urllib.parse.urlparse(url)
        host = (u.netloc or "").lower()
        path = u.path or ""
        qs = urllib.parse.parse_qs(u.query or "")

        if "youtube.com" in host:
            if path == "/watch" and "v" in qs and qs["v"]:
                vid = qs["v"].split("&").strip()
                return vid
            for prefix in ("/shorts/", "/embed/", "/live/"):
                if path.startswith(prefix):
                    return path[len(prefix):].split("/")
        if "youtu.be" in host:
            seg = path.strip("/").split("/")
            if seg and seg:
                return seg
    except Exception:
        pass
    return ""

def sanitize_id(vid: str) -> str:
    # YouTube IDs allow A-Z, a-z, 0-9, -, _
    return "".join(ch for ch in vid if ch.isalnum() or ch in "-_")

VIDEO_ID = sanitize_id(extract_youtube_id(VIDEO_URL)) or "unknown"
BASE_DIR = os.getenv("BASE_DIR") or os.path.join("videos", VIDEO_ID)
os.makedirs(BASE_DIR, exist_ok=True)

DEFAULT_COMMENTS_FILE = os.path.join(BASE_DIR, f"comments_{VIDEO_ID}.jsonl")
DEFAULT_FINAL_JSON = os.path.join(BASE_DIR, f"final_result_{VIDEO_ID}.json")
DEFAULT_FINAL_TXT = os.path.join(BASE_DIR, f"final_paragraph_{VIDEO_ID}.txt")

OUTFILE = os.getenv("OUTFILE") or DEFAULT_COMMENTS_FILE
FINAL_JSON = os.getenv("FINAL_JSON") or DEFAULT_FINAL_JSON
FINAL_TXT = os.getenv("FINAL_TXT") or DEFAULT_FINAL_TXT

# ----------------------
# Helpers
def comment_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

def append_jsonl(path: str, obj: Dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def load_existing_ids(path: str) -> Set[str]:
    ids: Set[str] = set()
    if not os.path.exists(path):
        return ids
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                cid = obj.get("id")
                if cid:
                    ids.add(cid)
            except Exception:
                continue
    return ids

def clean_json_response(text: str) -> str:
    """
    Strip Markdown-style code fences (``` or ```json) from an LLM JSON response.
    """
    if not text:
        return ""
    t = text.strip()
    # If it starts with a fence, drop it
    if t.startswith("```"):
        # Remove opening fence (``` or ```json)
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        # Remove closing fence (```)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()

def safe_parse_llm_response(resp_text: str) -> Dict[str, Any]:
    try:
        cleaned = clean_json_response(resp_text)
        return json.loads(cleaned)
    except Exception:
        return {"raw": resp_text}

# ----------------------
# Core scraping routine
async def accept_youtube_consent(page: Page) -> None:
    # Best-effort consent; ignore failures
    try:
        await page.goto("https://consent.youtube.com/", timeout=60000)
        await page.wait_for_timeout(1500)
        await page.evaluate("""
            (() => {
              const labels = ['I agree', 'Accept all', 'Accept', 'Agree', 'OK', 'Got it'];
              const buttons = Array.from(document.querySelectorAll('button, [role="button"]'));
              for (const b of buttons) {
                const t = (b.innerText || '').trim().toLowerCase();
                if (labels.some(l => t.includes(l.toLowerCase()))) {
                  try { b.click(); } catch(e) {}
                }
              }
            })();
        """)
        await page.wait_for_timeout(1000)
    except Exception:
        pass

async def bring_comments_sentinel_into_view(page: Page) -> None:
    # Ensure ytd-comments and the #continuations sentinel are attached and in view
    await page.wait_for_selector("ytd-comments#comments", state="attached", timeout=120000)
    await page.evaluate("""
        (() => {
          const comments = document.querySelector('ytd-comments#comments');
          if (comments) comments.scrollIntoView({behavior:'instant', block:'center'});
        })();
    """)
    await page.wait_for_selector("ytd-comments#comments #continuations", state="attached", timeout=120000)
    await page.evaluate("""
        (() => {
          const cont = document.querySelector('ytd-comments#comments #continuations');
          if (cont) cont.scrollIntoView({behavior:'instant', block:'center'});
          window.dispatchEvent(new Event('scroll'));
        })();
    """)

async def collect_all_comments(video_url: str,
                               out_file: str = OUTFILE,
                               headless: bool = HEADLESS,
                               max_attempts: int = MAX_SCROLL_ATTEMPTS,
                               idle_limit: int = IDLE_LIMIT,
                               scroll_wait: float = SCROLL_WAIT) -> List[str]:
    seen_ids = load_existing_ids(out_file)
    print(f"[agent] existing saved comments: {len(seen_ids)}")

    async with async_playwright() as p:
        browser: Browser = await p.chromium.launch(headless=headless, args=["--disable-blink-features=AutomationControlled"])
        context = await browser.new_context(locale="en-US")
        page: Page = await context.new_page()

        # Consent first, then navigate to video
        await accept_youtube_consent(page)
        await page.goto(video_url, timeout=120000, wait_until="domcontentloaded")

        # Ensure comments shell + sentinel visible to trigger hydration
        await bring_comments_sentinel_into_view(page)
        await page.wait_for_timeout(3000)

        # Stage waits to avoid early visibility timeouts
        await page.wait_for_selector("ytd-comment-thread-renderer #content-text", state="attached", timeout=120000)
        await page.wait_for_selector("ytd-comment-thread-renderer #content-text", state="visible", timeout=120000)
        print("[agent] first comment loaded ✅")

        last_count = len(seen_ids)
        idle = 0
        attempts = 0

        while attempts < max_attempts:
            attempts += 1

            # Scroll container and sentinel each iteration to keep lazy-load firing
            await page.evaluate("""
                (() => {
                  const container = document.querySelector('ytd-comments #contents');
                  if (container) container.scrollBy(0, 5000);
                  const cont = document.querySelector('ytd-comments#comments #continuations');
                  if (cont) cont.scrollIntoView({behavior:'instant', block:'end'});
                  window.dispatchEvent(new Event('scroll'));
                })();
            """)

            # Expand "read more" and replies
            await page.evaluate("""
                (() => {
                  Array.from(document.querySelectorAll('ytd-comment-thread-renderer ytd-expander #more')).forEach(b => { try { b.click(); } catch(e){} });
                  Array.from(document.querySelectorAll('ytd-comment-replies-renderer tp-yt-paper-button, ytd-comment-replies-renderer #more-replies, ytd-comment-replies-renderer tp-yt-paper-button#more-replies')).forEach(b => { try { b.click(); } catch(e){} });
                  Array.from(document.querySelectorAll('ytd-comment-replies-renderer a, ytd-comment-replies-renderer yt-formatted-string')).forEach(a => {
                    try {
                      const t = (a.innerText || '').trim();
                      if (t && /view replies|show more replies|more replies|show more/i.test(t)) a.click();
                    } catch(e){}
                  });
                })();
            """)

            await page.wait_for_timeout(int(scroll_wait * 1000))

            # Collect currently loaded threads
            threads = await page.query_selector_all("ytd-comment-thread-renderer")
            collected: List[Dict[str, Any]] = []

            for t in threads:
                # Top-level
                top_text = await t.evaluate("""
                    node => {
                      try {
                        const c = node.querySelector('ytd-comment-renderer #content-text, yt-attributed-string#content-text, #content-text');
                        const authorEl = node.querySelector('ytd-comment-renderer #author-text, #author-text');
                        const timeEl = node.querySelector('ytd-comment-renderer #published-time-text, #published-time-text a, #published-time-text');
                        return {
                          text: c ? c.textContent.trim() : '',
                          author: authorEl ? authorEl.textContent.trim() : '',
                          time: timeEl ? timeEl.textContent.trim() : ''
                        };
                      } catch(e){ return {text:'', author:'', time:''};}
                    }
                """)
                txt = top_text.get("text") if isinstance(top_text, dict) else (top_text or "")
                author = top_text.get("author", "") if isinstance(top_text, dict) else ""
                time_published = top_text.get("time", "") if isinstance(top_text, dict) else ""
                if txt:
                    cid = comment_id(txt + author + time_published + "False")
                    collected.append({"id": cid, "text": txt, "author": author, "time": time_published, "is_reply": False})

                # Replies
                replies = await t.query_selector_all("ytd-comment-replies-renderer ytd-comment-renderer")
                for r in replies:
                    r_info = await r.evaluate("""
                        node => {
                          try {
                            const c = node.querySelector('#content-text, yt-attributed-string#content-text');
                            const authorEl = node.querySelector('#author-text');
                            const timeEl = node.querySelector('#published-time-text, #published-time-text a, #published-time-text');
                            return {
                              text: c ? c.textContent.trim() : '',
                              author: authorEl ? authorEl.textContent.trim() : '',
                              time: timeEl ? timeEl.textContent.trim() : ''
                            };
                          } catch(e){ return {text:'', author:'', time:''};}
                        }
                    """)
                    rtext = r_info.get("text") if isinstance(r_info, dict) else (r_info or "")
                    rauthor = r_info.get("author", "") if isinstance(r_info, dict) else ""
                    rtime = r_info.get("time", "") if isinstance(r_info, dict) else ""
                    if rtext:
                        rcid = comment_id(rtext + rauthor + rtime + "True")
                        collected.append({"id": rcid, "text": rtext, "author": rauthor, "time": rtime, "is_reply": True})

            # Deduplicate and append incrementally
            new_unique = []
            for c in collected:
                if c["id"] not in seen_ids:
                    new_unique.append(c)
                    seen_ids.add(c["id"])

            if new_unique:
                print(f"[agent] iteration {attempts}: discovered {len(new_unique)} NEW comments → saving...")
                for obj in new_unique:
                    append_jsonl(out_file, obj)
            else:
                print(f"[agent] iteration {attempts}: no newly discovered comments (total saved: {len(seen_ids)})")

            total_now = len(seen_ids)
            if total_now == last_count:
                idle += 1
                if idle >= idle_limit:
                    print("[agent] idle limit reached — assuming end of comments")
                    break
            else:
                idle = 0
            last_count = total_now

        # Final expand pass
        await page.evaluate("""
            Array.from(document.querySelectorAll('ytd-comment-thread-renderer ytd-expander #more')).forEach(b=>{ try { b.click(); } catch(e){} });
            Array.from(document.querySelectorAll('ytd-comment-replies-renderer tp-yt-paper-button')).forEach(b=>{ try { b.click(); } catch(e){} });
            window.dispatchEvent(new Event('scroll'));
        """)
        await page.wait_for_timeout(1500)

        await context.close()
        await browser.close()

    print(f"[agent] scraping finished. total unique comments saved: {len(seen_ids)}")
    return list(seen_ids)

# ----------------------
# Gemini LLM analysis (batch + final merge)
def llm_analyze_from_jsonl(jsonl_path: str, batch_size: int = BATCH_SIZE_FOR_LLM):
    comments: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if "text" in obj and obj["text"]:
                    comments.append(obj["text"])
            except Exception:
                continue

    if not comments:
        return {"final_paragraph": "No comments to analyze."}

    model = genai.GenerativeModel(LLM_MODEL)
    batch_summaries: List[str] = []
    print(f"[agent] feeding {len(comments)} comments to LLM in {((len(comments)-1)//batch_size)+1} batches...")

    i = 0
    while i < len(comments):
        chunk = comments[i:i+batch_size]
        # basic guard against extremely long batches
        approx_tokens = sum(len(c.split()) for c in chunk)
        if approx_tokens > 7000 and len(chunk) > 1:
            chunk = chunk[:len(chunk)//2]

        prompt = f"""
You are an expert analyst condensing YouTube comments into a single, highly readable paragraph.
Comments may be multilingual and include emojis. Compress repetitive greetings (e.g., “Hi”, “Hello”)
into a brief mention while preserving the main ideas, notable entities (people/places/things),
recurring phrases, and specific viewer requests or reactions.

For THIS BATCH:
- Write ONE cohesive paragraph in clear English (no bullet points, no lists, no tables).
- Keep it compact but information-rich, 6–9 sentences.
- Weave in the strongest repeated short phrases with rough counts in parentheses only when helpful
  (e.g., “Happy Vinayagar Chaturthi (≈27)”); avoid exhaustive enumerations.
- Provide a qualitative sentiment read (e.g., “largely positive with a few critiques”) without numbers.
- If multiple languages appear, acknowledge them succinctly (e.g., “mix of Tamil and English”).
- Return ONLY a JSON object: {{"batch_paragraph": string}}.

COMMENTS:
{chr(10).join(chunk)}
""".strip()

        # Retry loop
        success = False
        for attempt in range(3):
            try:
                resp = model.generate_content(prompt)
                text = (resp.text or "").strip()
                parsed = safe_parse_llm_response(text)

                paragraph = None
                if isinstance(parsed, dict) and isinstance(parsed.get("batch_paragraph"), str):
                    paragraph = parsed["batch_paragraph"]
                else:
                    if isinstance(parsed, dict):
                        for k in ("final_paragraph", "final_summary", "summary", "raw"):
                            v = parsed.get(k)
                            if isinstance(v, str) and v.strip():
                                paragraph = v
                                break
                    if not paragraph:
                        paragraph = text

                batch_summaries.append(paragraph)
                success = True
                break
            except Exception as e:
                print(f"[agent] LLM batch error (attempt {attempt+1}): {e}")
                time.sleep(2.0)

        if not success:
            batch_summaries.append("(unparsed after retries)")

        time.sleep(1.0)
        i += len(chunk)

    final_prompt = f"""
You are given {len(batch_summaries)} batch-level paragraphs summarizing YouTube comments.
Synthesize them into ONE single, cohesive paragraph in clear English, 7–10 sentences,
that remains easy to understand while retaining core information.

Requirements:
- Do NOT use bullet points, lists, tables, or headings.
- Merge overlapping themes and remove redundancy (e.g., compress repeated greetings).
- Mention the strongest recurring phrases with rough counts only when meaningful in context
  (e.g., “price tag (≈11)”), and integrate notable locations/entities naturally.
- Provide a qualitative sentiment read (e.g., “overwhelmingly positive with occasional neutral chatter”).
- Briefly note multilingual mix if present (e.g., “mix of Tamil and English”).
- Output ONLY a JSON object: {{"final_paragraph": string}}.

Batch paragraphs:
{json.dumps(batch_summaries, ensure_ascii=False, indent=2)}
""".strip()

    for attempt in range(3):
        try:
            final_resp = model.generate_content(final_prompt)
            final_text = (final_resp.text or "").strip()
            final_parsed = safe_parse_llm_response(final_text)

            if isinstance(final_parsed, dict):
                if isinstance(final_parsed.get("final_paragraph"), str):
                    return final_parsed
                for k in ("final_summary", "summary", "raw"):
                    v = final_parsed.get(k)
                    if isinstance(v, str) and v.strip():
                        return {"final_paragraph": v}

            return {"final_paragraph": final_text}
        except Exception as e:
            print(f"[agent] LLM final merge error (attempt {attempt+1}): {e}")
            time.sleep(2.0)

    return {"final_paragraph": "(unparsed after retries)"}

# ----------------------
# Main agent entry
if __name__ == "__main__":
    start = time.time()
    print("[agent] STARTING: scraping + LLM analysis")

    try:
        asyncio.run(collect_all_comments(VIDEO_URL, out_file=OUTFILE, headless=HEADLESS))
    except Exception as e:
        print(f"[agent] scraping error: {e}")

    print("[agent] running LLM analysis (this may take a little while)...")
    try:
        result = llm_analyze_from_jsonl(OUTFILE, batch_size=BATCH_SIZE_FOR_LLM)
        # Save final results to per-video paths
        with open(FINAL_JSON, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        try:
            with open(FINAL_TXT, "w", encoding="utf-8") as f:
                f.write(result.get("final_paragraph", ""))
        except Exception:
            pass

        print("\n=== LLM RESULT ===")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"[agent] LLM analysis error: {e}")

    print(f"\nDone in {time.time() - start:.1f}s.")
