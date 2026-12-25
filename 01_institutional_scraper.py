
import os
import re
import json
import time
import hashlib
import logging
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse, urldefrag

import requests
import trafilatura
import fitz  # PyMuPDF

from bs4 import BeautifulSoup
from ddgs import DDGS


# ============================================================
# 1. SETTINGS
# ============================================================

TEST_MODE = False

TEST_RESULTS_PER_SEARCH = 3
FULL_RESULTS_PER_SEARCH = 15

# In test mode, only the first two source groups are searched.
# In full mode, all source groups are searched.

OUTPUT_FOLDER = "institutional_data"

REQUEST_TIMEOUT = 30
DELAY_BETWEEN_REQUESTS = 1.5

MIN_WORDS = 100
MAX_WORDS = 30000

# Only collect documents published within the last 365 days.
DAYS_BACK = 365


# ============================================================
# 2. INSTITUTIONAL SOURCES
# ============================================================

SOURCE_GROUPS = [
    {
        "category": "government",
        "organisation": "UK Government",
        "domains": [
            "gov.uk",
        ],
    },
    {
        "category": "government",
        "organisation": "US Government",
        "domains": [
            "nist.gov",
            "whitehouse.gov",
        ],
    },
    {
        "category": "european_institutions",
        "organisation": "European Commission",
        "domains": [
            "commission.europa.eu",
            "digital-strategy.ec.europa.eu",
        ],
    },
    {
        "category": "european_institutions",
        "organisation": "European Union",
        "domains": [
            "eur-lex.europa.eu",
            "europarl.europa.eu",
        ],
    },
    {
        "category": "international_organisations",
        "organisation": "OECD",
        "domains": [
            "oecd.org",
        ],
    },
    {
        "category": "international_organisations",
        "organisation": "UNESCO",
        "domains": [
            "unesco.org",
        ],
    },
    {
        "category": "international_organisations",
        "organisation": "United Nations",
        "domains": [
            "un.org",
        ],
    },
    {
        "category": "ai_companies",
        "organisation": "OpenAI",
        "domains": [
            "openai.com",
        ],
    },
    {
        "category": "ai_companies",
        "organisation": "Google DeepMind",
        "domains": [
            "deepmind.google",
        ],
    },
    {
        "category": "ai_companies",
        "organisation": "Anthropic",
        "domains": [
            "anthropic.com",
        ],
    },
    {
        "category": "ai_companies",
        "organisation": "Microsoft AI",
        "domains": [
            "microsoft.com",
        ],
    },
    {
        "category": "ai_companies",
        "organisation": "Meta AI",
        "domains": [
            "ai.meta.com",
            "about.fb.com",
        ],
    },
]


# ============================================================
# 3. SEARCH TOPICS
# ============================================================

SEARCH_TOPICS = [
    'artificial intelligence agency autonomy responsibility',
    'artificial intelligence human oversight accountability',
    'artificial intelligence anthropomorphism personhood',
    'generative AI governance regulation policy',
    'AI systems risks safety transparency accountability',
    'large language models social impact responsibility',
    'AI agents autonomy decision making',
    'artificial intelligence trust human interaction'
]


# ============================================================
# 4. INITIALISE FOLDERS, DATE CUTOFF AND LOGGING
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CUTOFF_DATE = (
    datetime.now(timezone.utc).date()
    - timedelta(days=DAYS_BACK)
)

print(f"Publication date cutoff: {CUTOFF_DATE}")

logging.basicConfig(
    filename=os.path.join(OUTPUT_FOLDER, "collection.log"),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

session = requests.Session()

session.headers.update({
    "User-Agent": (
        "InstitutionalResearchCollector/1.0 "
        "(academic research; public documents)"
    )
})


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def clean_filename(text, max_length=100):

    text = re.sub(r'[\\/*?:"<>|]', "", str(text))
    text = re.sub(r"\s+", "_", text)

    return text[:max_length].strip("_")


def normalise_url(url):

    if not url:
        return ""

    url = urldefrag(url.strip())[0]

    return url.rstrip("/")


def make_document_id(url):

    return hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:16]


def count_words(text):

    return len(text.split())


def is_allowed_domain(url, allowed_domains):

    hostname = urlparse(url).hostname

    if not hostname:
        return False

    hostname = hostname.lower()

    return any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in allowed_domains
    )


def create_source_folder(category):

    folder = os.path.join(OUTPUT_FOLDER, category)

    os.makedirs(folder, exist_ok=True)

    return folder


def parse_publication_date(date_string):

    """
    Convert a publication date into a date object.

    Returns None if the date cannot be reliably interpreted.
    """

    if not date_string:
        return None

    date_string = str(date_string).strip()

    if not date_string:
        return None

    # Try ISO format first, including timestamps and timezone data.
    try:
        parsed = datetime.fromisoformat(
            date_string.replace("Z", "+00:00")
        )

        return parsed.date()

    except ValueError:
        pass

    # Try common publication-date formats.
    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
    ]

    for date_format in formats:

        try:
            return datetime.strptime(
                date_string,
                date_format
            ).date()

        except ValueError:
            continue

    # Try extracting an ISO-style date from a longer string.
    match = re.search(
        r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b",
        date_string
    )

    if match:

        try:
            return datetime(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3))
            ).date()

        except ValueError:
            pass

    return None


def is_within_date_range(date_string):

    parsed_date = parse_publication_date(date_string)

    if parsed_date is None:
        return False

    today = datetime.now(timezone.utc).date()

    return CUTOFF_DATE <= parsed_date <= today


# ============================================================
# 6. SEARCH FOR DOCUMENTS
# ============================================================

def search_source(source_group, search_topic, max_results):

    organisation = source_group["organisation"]
    domains = source_group["domains"]

    results = []

    for domain in domains:

        # Search engine date restriction: last 365 days.
        query = (
            f"site:{domain} {search_topic} "
            f"after:{CUTOFF_DATE.isoformat()}"
        )

        print(f"  Searching {organisation}: {domain}")
        print(f"  Query: {search_topic}")
        print(f"  Date restriction: after {CUTOFF_DATE}")

        try:

            with DDGS() as ddgs:

                search_results = ddgs.text(
                    query,
                    max_results=max_results
                )

                for result in search_results:

                    url = result.get("href", "")

                    if not url:
                        continue

                    url = normalise_url(url)

                    if not is_allowed_domain(url, [domain]):
                        continue

                    # Search engines may expose a publication date.
                    search_date = (
                        result.get("date")
                        or result.get("published")
                        or result.get("published_date")
                        or ""
                    )

                    # If a search-result date is available and is
                    # outside the period, skip it immediately.
                    if search_date:

                        parsed_search_date = parse_publication_date(
                            search_date
                        )

                        if parsed_search_date is not None:

                            if not (
                                CUTOFF_DATE
                                <= parsed_search_date
                                <= datetime.now(timezone.utc).date()
                            ):
                                print(
                                    "  Skipping search result outside "
                                    "the one-year date range."
                                )
                                continue

                    results.append({
                        "url": url,
                        "search_title": result.get("title", ""),
                        "search_snippet": result.get("body", ""),
                        "search_published_date": search_date,
                        "organisation": organisation,
                        "category": source_group["category"],
                        "domain": domain,
                    })

        except Exception as error:

            print(f"  Search error: {error}")

            logging.warning(
                f"Search failed for {domain}: {error}"
            )

        time.sleep(DELAY_BETWEEN_REQUESTS)

    return results


# ============================================================
# 7. EXTRACT HTML TEXT
# ============================================================

def extract_html_text(html):

    downloaded = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_precision=True,
    )

    if downloaded and count_words(downloaded) >= MIN_WORDS:
        return downloaded

    # Fallback extraction using BeautifulSoup.

    soup = BeautifulSoup(html, "html.parser")

    for element in soup([
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "form",
    ]):
        element.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    return main.get_text(
        separator="\n",
        strip=True
    )


# ============================================================
# 8. EXTRACT PDF TEXT
# ============================================================

def extract_pdf_text(content):

    text_parts = []

    try:

        document = fitz.open(
            stream=content,
            filetype="pdf"
        )

        for page in document:

            page_text = page.get_text("text")

            if page_text:
                text_parts.append(page_text)

        document.close()

    except Exception as error:

        logging.warning(f"PDF extraction error: {error}")

        return ""

    return "\n\n".join(text_parts)


# ============================================================
# 9. EXTRACT METADATA
# ============================================================

def extract_metadata(html, search_result):

    metadata = {
        "title": search_result.get("search_title", ""),
        "author": "",
        "published_date": "",
    }

    try:

        extracted = trafilatura.metadata.extract_metadata(html)

        if extracted:

            metadata["title"] = (
                extracted.title or metadata["title"]
            )

            metadata["author"] = (
                extracted.author or ""
            )

            metadata["published_date"] = (
                extracted.date or ""
            )

    except Exception:
        pass

    # Fallback metadata from HTML tags.

    soup = BeautifulSoup(html, "html.parser")

    if not metadata["title"]:

        if soup.title:
            metadata["title"] = soup.title.get_text(
                strip=True
            )

    if not metadata["published_date"]:

        date_meta_tags = [
            {"property": "article:published_time"},
            {"property": "og:published_time"},
            {"name": "date"},
            {"name": "publish-date"},
            {"name": "publication_date"},
            {"name": "pubdate"},
            {"name": "datePublished"},
            {"itemprop": "datePublished"},
        ]

        for attributes in date_meta_tags:

            tag = soup.find("meta", attrs=attributes)

            if tag and tag.get("content"):

                metadata["published_date"] = tag["content"]

                break

    # Use the search result date only if the page itself
    # does not provide a publication date.

    if not metadata["published_date"]:

        metadata["published_date"] = (
            search_result.get("search_published_date", "")
        )

    return metadata


# ============================================================
# 10. DOWNLOAD AND EXTRACT A DOCUMENT
# ============================================================

def download_document(search_result):

    url = search_result["url"]

    try:

        response = session.get(
            url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        final_url = normalise_url(response.url)

        # Do not silently follow a redirect outside the
        # selected source domain.

        if not is_allowed_domain(
            final_url,
            [search_result["domain"]]
        ):
            print("  Skipping redirect outside source domain.")
            return None

        is_pdf = (
            "application/pdf" in content_type
            or final_url.lower().endswith(".pdf")
        )

        if is_pdf:

            text = extract_pdf_text(response.content)

            metadata = {
                "title": search_result["search_title"],
                "author": "",
                "published_date": (
                    search_result.get("search_published_date", "")
                ),
            }

            document_type = "pdf"

        else:

            if "html" not in content_type:
                print("  Skipping non-HTML/non-PDF content.")
                return None

            html = response.text

            text = extract_html_text(html)

            metadata = extract_metadata(
                html,
                search_result
            )

            document_type = "html"

        # Publication date is required.
        # Unknown dates are not treated as recent.

        published_date = metadata["published_date"]

        parsed_date = parse_publication_date(published_date)

        if parsed_date is None:

            print(
                "  Skipping: publication date could not "
                "be identified."
            )

            logging.info(
                f"Skipped unknown publication date: {final_url}"
            )

            return None

        today = datetime.now(timezone.utc).date()

        if parsed_date < CUTOFF_DATE or parsed_date > today:

            print(
                f"  Skipping: published {parsed_date}, "
                f"outside the last {DAYS_BACK} days."
            )

            return None

        # Store publication dates in a consistent format.

        published_date = parsed_date.isoformat()

        text = text.strip()

        words = count_words(text)

        if words < MIN_WORDS:

            print(f"  Skipping: only {words} words.")

            return None

        if words > MAX_WORDS:

            print(f"  Skipping: exceeds {MAX_WORDS} words.")

            return None

        return {
            "url": final_url,
            "title": metadata["title"],
            "author": metadata["author"],
            "published_date": published_date,
            "text": text,
            "document_type": document_type,
            "word_count": words,
        }

    except Exception as error:

        print(f"  Download/extraction error: {error}")

        logging.warning(
            f"Could not download {url}: {error}"
        )

        return None


# ============================================================
# 11. SAVE DOCUMENT AS TEXT FILE
# ============================================================

def save_document(document, search_result):

    category = search_result["category"]
    organisation = search_result["organisation"]

    folder = create_source_folder(category)

    document_id = make_document_id(document["url"])

    filename = (
        clean_filename(organisation)
        + "_"
        + document_id
        + ".txt"
    )

    filepath = os.path.join(folder, filename)

    if os.path.exists(filepath):

        print("  Duplicate: already collected.")

        return False

    collected_at = datetime.now(
        timezone.utc
    ).isoformat()

    # Shared metadata structure for combining with Reddit data.
    # Unknown fields are left blank rather than guessed.

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"DOCUMENT_ID: {document_id}\n")
        file.write("SOURCE_TYPE: institutional\n")
        file.write("PLATFORM: web\n")
        file.write(f"ORGANISATION: {organisation}\n")
        file.write(f"SOURCE_CATEGORY: {category}\n")
        file.write(f"DOCUMENT_TYPE: {document['document_type']}\n")
        file.write(f"TITLE: {document['title']}\n")
        file.write(f"AUTHOR: {document['author']}\n")
        file.write(
            f"PUBLISHED_DATE: {document['published_date']}\n"
        )
        file.write(f"COLLECTED_AT: {collected_at}\n")
        file.write(f"URL: {document['url']}\n")
        file.write(f"WORD_COUNT: {document['word_count']}\n")
        file.write("\n")
        file.write("----- DOCUMENT TEXT -----\n\n")
        file.write(document["text"])

    # Also save structured metadata to a JSONL manifest.

    manifest_path = os.path.join(
        OUTPUT_FOLDER,
        "institutional_manifest.jsonl"
    )

    manifest_record = {
        "document_id": document_id,
        "source_type": "institutional",
        "platform": "web",
        "organisation": organisation,
        "source_category": category,
        "document_type": document["document_type"],
        "title": document["title"],
        "author": document["author"],
        "published_date": document["published_date"],
        "collected_at": collected_at,
        "url": document["url"],
        "word_count": document["word_count"],
        "filepath": filepath,
    }

    with open(
        manifest_path,
        "a",
        encoding="utf-8"
    ) as manifest:

        manifest.write(
            json.dumps(manifest_record, ensure_ascii=False)
            + "\n"
        )

    print(f"  Saved: {filename}")
    print(f"  Published: {document['published_date']}")
    print(f"  Words: {document['word_count']}")

    return True


# ============================================================
# 12. MAIN COLLECTION PROCESS
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("INSTITUTIONAL AI DISCOURSE COLLECTOR")
    print("=" * 60)

    print(
        f"\nPublication date range: "
        f"{CUTOFF_DATE} to {datetime.now(timezone.utc).date()}"
    )

    if TEST_MODE:

        print("\nTEST MODE ENABLED")

        print("Only first two source groups will be searched.")

        print(
            f"Maximum search results per query: "
            f"{TEST_RESULTS_PER_SEARCH}"
        )

        source_groups = SOURCE_GROUPS[:2]

        max_results = TEST_RESULTS_PER_SEARCH

        search_topics = SEARCH_TOPICS[:2]

    else:

        print("\nFULL COLLECTION MODE ENABLED")

        source_groups = SOURCE_GROUPS

        max_results = FULL_RESULTS_PER_SEARCH

        search_topics = SEARCH_TOPICS

    collected_urls = set()

    total_saved = 0
    total_skipped = 0
    total_found = 0

    for source_group in source_groups:

        organisation = source_group["organisation"]

        print("\n" + "=" * 60)
        print(f"SOURCE: {organisation}")
        print("=" * 60)

        for topic in search_topics:

            search_results = search_source(
                source_group,
                topic,
                max_results
            )

            print(
                f"\nFound {len(search_results)} search results."
            )

            for result in search_results:

                url = result["url"]

                if url in collected_urls:
                    continue

                collected_urls.add(url)

                total_found += 1

                print("\n----------------------------------------")
                print(f"Document: {result['search_title']}")
                print(f"URL: {url}")

                document = download_document(result)

                if document is None:

                    total_skipped += 1

                    continue

                saved = save_document(
                    document,
                    result
                )

                if saved:
                    total_saved += 1

                else:
                    total_skipped += 1

                time.sleep(DELAY_BETWEEN_REQUESTS)

    print("\n" + "=" * 60)
    print("COLLECTION COMPLETE")
    print("=" * 60)

    print(f"Search results processed: {total_found}")
    print(f"Documents saved: {total_saved}")
    print(f"Documents skipped: {total_skipped}")

    print(f"\nOutput folder: {OUTPUT_FOLDER}")

    logging.info(
        f"Finished. Found={total_found}, "
        f"Saved={total_saved}, Skipped={total_skipped}"
    )


# ============================================================
# 13. RUN
# ============================================================

if __name__ == "__main__":
    main()
