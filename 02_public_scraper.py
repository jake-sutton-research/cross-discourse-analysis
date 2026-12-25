
import os
import re
import time
import logging
from datetime import datetime, timezone

from playwright.sync_api import sync_playwright


# ============================================================
# 1. SETTINGS
# ============================================================

TEST_MODE = False

TEST_POST_LIMIT = 2
FULL_POST_LIMIT = 3

SUBREDDITS = [
    #"artificial",
    #"ArtificialInteligence",
    #"singularity",
    #"ChatGPT",
    "OpenAI",
    "ClaudeAI",
    "GeminiAI",
    "DeepSeek",
    "AIethics",
    "AIAlignment",
    "aisafety",
    "ControlProblem",
    "CharacterAI",
    "replika",
    "SillyTavernAI",
    "KindroidAI",
    "MachineLearning",
    "LocalLLaMA",
    "LocalLLM",
    "LLMDevs",
    "AI_Agents",
    "StableDiffusion",
    "Midjourney",
    "aiArt",
    "WritingWithAI",
]

OUTPUT_FOLDER = "public_data"

BROWSER_PROFILE = "browser_profile"

HEADLESS = False

PAGE_TIMEOUT = 30000
ELEMENT_TIMEOUT = 10000

INITIAL_WAIT = 1
SCROLL_WAIT = 0.5
BUTTON_WAIT = 0.15
POST_WAIT = 0.5

MAX_POST_SCROLLS = 5
MAX_COMMENT_EXPANSIONS = 5
STABLE_ROUNDS = 3

MIN_WORDS = 35
MAX_WORDS = 225


# ============================================================
# 2. FOLDERS AND LOGGING
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(OUTPUT_FOLDER, "collection.log"),
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def clean_filename(text, max_length=100):

    text = re.sub(r'[\\/*?:"<>|]', "", str(text))
    text = re.sub(r"\s+", "_", text)

    return text[:max_length].strip("_")


def normalise_url(url):

    if not url:
        return ""

    if url.startswith("/"):
        return "https://www.reddit.com" + url

    return url


def count_words(text):

    return len(text.split())


def get_subreddit_folder(subreddit):

    folder = os.path.join(
        OUTPUT_FOLDER,
        clean_filename(subreddit)
    )

    os.makedirs(folder, exist_ok=True)

    return folder


# ============================================================
# 4. SAVE COMMENT
# ============================================================

def save_comment(subreddit, comment):

    subreddit_folder = get_subreddit_folder(subreddit)

    comment_id = comment.get("id", "unknown")

    filename = (
        "comment_"
        + clean_filename(comment_id)
        + ".txt"
    )

    filepath = os.path.join(
        subreddit_folder,
        filename
    )

    if os.path.exists(filepath):
        return False

    text = comment.get("text", "").strip()

    if not text:
        return False

    word_count = count_words(text)

    collected_at = datetime.now(
        timezone.utc
    ).isoformat()

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"DOCUMENT_ID: {comment_id}\n")
        file.write("SOURCE_TYPE: public\n")
        file.write("PLATFORM: Reddit\n")
        file.write(f"SUBREDDIT: {subreddit}\n")
        file.write(f"AUTHOR: {comment.get('author', 'Unknown')}\n")
        file.write(f"DATE: {comment.get('date', 'Unknown')}\n")
        file.write(f"COLLECTED_AT: {collected_at}\n")
        file.write(
            f"URL: {normalise_url(comment.get('permalink', ''))}\n"
        )
        file.write(f"WORD_COUNT: {word_count}\n")

        file.write("\n----- COMMENT TEXT -----\n\n")
        file.write(text)

    return True


# ============================================================
# 5. GET POSTS FROM SUBREDDIT
# ============================================================

def get_top_posts(page, subreddit, limit):

    # Top posts from the past year
    url = f"https://www.reddit.com/r/{subreddit}/top/?t=year"

    print(f"\nOpening subreddit: r/{subreddit}")
    print("Sorting: Top posts of the year")

    page.goto(
        url,
        wait_until="domcontentloaded",
        timeout=PAGE_TIMEOUT
    )

    page.wait_for_timeout(INITIAL_WAIT * 1000)

    posts = []

    seen_ids = set()

    for scroll_number in range(MAX_POST_SCROLLS):

        elements = page.locator("shreddit-post")

        post_count = elements.count()

        for index in range(post_count):

            try:

                post = elements.nth(index)

                post_id = (
                    post.get_attribute("id")
                    or post.get_attribute("thingid")
                )

                if not post_id:
                    continue

                if post_id in seen_ids:
                    continue

                seen_ids.add(post_id)

                title = post.get_attribute("post-title") or ""

                permalink = post.get_attribute("permalink") or ""

                if not permalink:

                    link = post.locator(
                        'a[href*="/comments/"]'
                    ).first

                    if link.count() > 0:
                        permalink = link.get_attribute("href") or ""

                permalink = normalise_url(permalink)

                if not permalink:
                    continue

                post_type = (
                    post.get_attribute("post-type")
                    or post.get_attribute("type")
                    or ""
                )

                if not post_type:

                    if post.locator("video").count() > 0:
                        post_type = "video"

                    elif post.locator("img").count() > 0:
                        post_type = "image_or_link"

                    elif post.locator(
                        'a[href^="http"]'
                    ).count() > 0:
                        post_type = "link"

                    else:
                        post_type = "text_or_unknown"

                posts.append({
                    "id": post_id,
                    "title": title,
                    "url": permalink,
                    "post_type": post_type,
                })

                if len(posts) >= limit:
                    break

            except Exception as error:

                logging.warning(
                    f"Post extraction error in r/{subreddit}: {error}"
                )

                continue

        print(
            f"Scroll {scroll_number + 1}: "
            f"{len(posts)} posts found"
        )

        if len(posts) >= limit:
            break

        page.evaluate(
            "window.scrollTo(0, document.body.scrollHeight)"
        )

        page.wait_for_timeout(SCROLL_WAIT * 1000)

    print(f"Selected {len(posts)} posts from r/{subreddit}")

    return posts[:limit]


# ============================================================
# 6. EXPAND COMMENTS
# ============================================================

def expand_all_comments(page):

    print("\nExpanding comments...")

    stable_rounds = 0
    previous_count = 0

    for expansion in range(MAX_COMMENT_EXPANSIONS):

        try:

            page.evaluate(
                "window.scrollTo(0, document.body.scrollHeight)"
            )

            page.wait_for_timeout(SCROLL_WAIT * 1000)

            buttons = page.get_by_role(
                "button",
                name=re.compile(
                    r"more replies|view more comments|"
                    r"load more comments|continue this thread",
                    re.IGNORECASE
                )
            )

            button_count = buttons.count()

            for index in range(button_count):

                try:

                    button = buttons.nth(index)

                    if button.is_visible():

                        button.click(
                            timeout=3000,
                            force=True
                        )

                        page.wait_for_timeout(
                            int(BUTTON_WAIT * 1000)
                        )

                except Exception:
                    continue

            current_count = page.locator(
                "shreddit-comment"
            ).count()

            print(
                f"Expansion {expansion + 1}: "
                f"{current_count} comments loaded"
            )

            if current_count <= previous_count:
                stable_rounds += 1
            else:
                stable_rounds = 0

            previous_count = current_count

            if stable_rounds >= STABLE_ROUNDS:

                print(
                    "No further comments detected for this post."
                )

                break

        except Exception as error:

            logging.warning(
                f"Comment expansion error: {error}"
            )

            break

    final_count = page.locator(
        "shreddit-comment"
    ).count()

    print(
        f"Finished loading comments: "
        f"{final_count} comments detected."
    )


# ============================================================
# 7. EXTRACT COMMENTS
# ============================================================

def extract_comments(page):

    print("\nExtracting comments...")

    try:

        comments = page.locator(
            "shreddit-comment"
        ).evaluate_all("""
            elements => elements.map(comment => {

                const id =
                    comment.getAttribute("thingid") ||
                    comment.getAttribute("id");

                const body = comment.querySelector(
                    "[slot='comment']"
                );

                const text = body
                    ? body.innerText.trim()
                    : "";

                const author =
                    comment.getAttribute("author") ||
                    "Unknown";

                const date =
                    comment.getAttribute("created-timestamp") ||
                    "Unknown";

                const permalink =
                    comment.getAttribute("permalink") ||
                    "";

                return {
                    id,
                    text,
                    author,
                    date,
                    permalink
                };
            })
        """)

        print(f"Extracted {len(comments)} comment elements.")

        filtered_comments = []

        seen_ids = set()

        for comment in comments:

            comment_id = comment.get("id")

            text = comment.get("text", "").strip()

            if not comment_id or not text:
                continue

            if comment_id in seen_ids:
                continue

            seen_ids.add(comment_id)

            word_count = count_words(text)

            if word_count < MIN_WORDS:
                continue

            if word_count > MAX_WORDS:
                continue

            filtered_comments.append(comment)

        print(
            f"{len(filtered_comments)} comments passed "
            f"the word-count filters."
        )

        return filtered_comments

    except Exception as error:

        print(f"Comment extraction error: {error}")

        logging.warning(
            f"Comment extraction error: {error}"
        )

        return []


# ============================================================
# 8. PROCESS INDIVIDUAL POST
# ============================================================

def process_post(page, subreddit, post):

    print("\n" + "=" * 60)

    print(f"Subreddit: r/{subreddit}")
    print(f"Post: {post['title']}")
    print(f"Post type: {post['post_type']}")
    print(f"URL: {post['url']}")

    print("=" * 60)

    try:

        page.goto(
            post["url"],
            wait_until="domcontentloaded",
            timeout=PAGE_TIMEOUT
        )

        page.wait_for_timeout(POST_WAIT * 1000)

        expand_all_comments(page)

        comments = extract_comments(page)

        saved_count = 0

        for comment in comments:

            if save_comment(subreddit, comment):
                saved_count += 1

        print(
            f"\nSaved {saved_count} new comments "
            f"from this post."
        )

        return saved_count

    except Exception as error:

        print(f"Error processing post: {error}")

        logging.warning(
            f"Failed post {post['url']}: {error}"
        )

        return 0


# ============================================================
# 9. PROCESS SUBREDDIT
# ============================================================

def collect_subreddit(page, subreddit, post_limit):

    print("\n" + "#" * 60)

    print(f"COLLECTING r/{subreddit}")

    print("#" * 60)

    posts = get_top_posts(
        page,
        subreddit,
        post_limit
    )

    total_saved = 0

    for index, post in enumerate(posts, start=1):

        print(
            f"\nProcessing post {index}/{len(posts)}"
        )

        saved = process_post(
            page,
            subreddit,
            post
        )

        total_saved += saved

    print(
        f"\nFinished r/{subreddit}. "
        f"New comments saved: {total_saved}"
    )

    return total_saved


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)

    print("PUBLIC AI DISCOURSE COLLECTOR")

    print("=" * 60)

    if TEST_MODE:

        print("\nTEST MODE ENABLED")

        selected_subreddits = SUBREDDITS[:2]

        post_limit = TEST_POST_LIMIT

    else:

        print("\nFULL COLLECTION MODE ENABLED")

        selected_subreddits = SUBREDDITS

        post_limit = FULL_POST_LIMIT

    print(
        f"\nSubreddits selected: {len(selected_subreddits)}"
    )

    print(
        f"Maximum posts per subreddit: {post_limit}"
    )

    print("Post sorting: Top posts of the year")

    print(
        f"Output folder: {OUTPUT_FOLDER}"
    )

    total_saved = 0

    with sync_playwright() as playwright:

        context = playwright.chromium.launch_persistent_context(
            user_data_dir=BROWSER_PROFILE,
            headless=HEADLESS,
            viewport={
                "width": 1400,
                "height": 1000
            }
        )

        # REUSE THE EXISTING BROWSER TAB
        # Avoid creating a second tab unnecessarily.

        pages = context.pages

        if pages:
            page = pages[0]
        else:
            page = context.new_page()

        page.set_default_timeout(
            ELEMENT_TIMEOUT
        )

        print("\nReddit browser opened.")

        print(
            "If necessary, log into Reddit manually "
            "in the browser window."
        )

        input(
            "\nPress Enter in the terminal once ready..."
        )

        for subreddit in selected_subreddits:

            try:

                saved = collect_subreddit(
                    page,
                    subreddit,
                    post_limit
                )

                total_saved += saved

            except Exception as error:

                print(
                    f"Error collecting r/{subreddit}: {error}"
                )

                logging.warning(
                    f"Subreddit error {subreddit}: {error}"
                )

                continue

        context.close()

    print("\n" + "=" * 60)

    print("COLLECTION COMPLETE")

    print("=" * 60)

    print(
        f"Total new comments saved: {total_saved}"
    )

    print(
        f"Output folder: {OUTPUT_FOLDER}"
    )

    logging.info(
        f"Collection finished. "
        f"Total new comments saved: {total_saved}"
    )


# ============================================================
# 11. RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()
