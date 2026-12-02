"""
News Gatherer - Collects news articles from RSS feeds and linked articles.

Combines RSS collection with smart link following from social media posts.
"""

import asyncio
import logging
import os
import time
from datetime import datetime
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import feedparser
import requests
from dateutil import parser as date_parser

from ..base import BaseGatherer, CollectedItem, deduplicate_items, step_label_for_url
from ..llm_client import AnthropicClient
from .arxiv_oai import ArxivOAIHarvester
from .link_follower import LinkFollower

logger = logging.getLogger(__name__)

NEWS_USER_AGENT = os.getenv(
    "NEWS_USER_AGENT",
    os.getenv("REDDIT_USER_AGENT", "AI-News-Aggregator/1.0")
)
PIPELINE_PROXY_URL = (
    os.getenv("PIPELINE_PROXY_URL")
    or os.getenv("ALL_PROXY")
    or os.getenv("HTTPS_PROXY")
    or os.getenv("HTTP_PROXY")
)


class NewsGatherer(BaseGatherer):
    """
    Gathers news articles from RSS feeds and linked articles from social posts.

    This gatherer:
    1. Collects articles from configured RSS feeds
    2. Uses LinkFollower to extract articles linked in social media posts
    3. Deduplicates across both sources
    """

    def __init__(
        self,
        config_dir: str = './config',
        data_dir: str = './data',
        lookback_hours: int = 24,
        target_date: Optional[str] = None,
        llm_client: Optional[AnthropicClient] = None,
        max_workers: int = 10,
        prompt_accessor=None
    ):
        super().__init__(config_dir, data_dir, lookback_hours, target_date)

        self.llm_client = llm_client
        self.max_workers = max_workers
        self.link_follower = LinkFollower(llm_client=llm_client, prompt_accessor=prompt_accessor)
        _feed_headers = {
            "User-Agent": NEWS_USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        }
        # Proxied session (default route). Used unless a feed is tagged proxy=off.
        self.feed_session = requests.Session()
        self.feed_session.headers.update(_feed_headers)
        # Direct session: never carries the proxy, and ignores ambient *_PROXY env
        # (trust_env=False) so a feed tagged proxy=off truly bypasses Mullvad.
        self.direct_session = requests.Session()
        self.direct_session.headers.update(_feed_headers)
        self.direct_session.trust_env = False
        if PIPELINE_PROXY_URL:
            self.feed_session.proxies.update({
                "http": PIPELINE_PROXY_URL,
                "https": PIPELINE_PROXY_URL,
            })
            logger.info("News gatherer using configured pipeline proxy for RSS")

        # Load RSS feeds (with optional per-feed routing directives)
        self.feed_specs = self.load_config_feeds('rss_feeds.txt')
        self.feeds = [spec.url for spec in self.feed_specs]
        if not self.feeds:
            logger.warning("No RSS feeds configured")

    @property
    def category(self) -> str:
        return 'news'

    async def gather(self, social_posts: Optional[List[CollectedItem]] = None) -> List[CollectedItem]:
        """
        Gather news articles from RSS and linked articles.

        Args:
            social_posts: Optional list of social posts to extract links from.

        Returns:
            List of collected news articles.
        """
        all_articles = []

        # Phase 1: Collect from RSS feeds
        # Timed as just the RSS stage: the replay row is labelled "RSS feeds", and the
        # link-following below is a different kind of work on a different input.
        logger.info(f"Collecting from {len(self.feeds)} RSS feeds")
        with self.time_source('news'):
            rss_articles = await self._collect_rss()
        all_articles.extend(rss_articles)
        logger.info(f"Collected {len(rss_articles)} articles from RSS")

        # arXiv API-query lines in rss_feeds.txt are 403-blocked at arXiv's edge
        # (since ~Nov 2026; verified from multiple egresses). When RSS produced no
        # arXiv-hosted items, run the OAI-PMH date-scoped fallback so targeted
        # arXiv coverage does not silently vanish for the day.
        arxiv_rss_count = sum(
            1 for a in rss_articles
            if 'arxiv' in (a.metadata.get('feed_url', '') + ' ' + (a.url or '')).lower()
        )
        if arxiv_rss_count == 0:
            logger.info("RSS yielded no arXiv items; trying OAI-PMH fallback for %s", self.coverage_date)
            loop = asyncio.get_event_loop()
            with self.time_step('news', 'arXiv OAI fallback') as step:
                oai_items = await loop.run_in_executor(None, self._collect_arxiv_oai)
                step.items = len(oai_items)
            if oai_items:
                all_articles.extend(oai_items)
                logger.info(f"arXiv OAI fallback added {len(oai_items)} items")
        else:
            logger.info(f"RSS carried {arxiv_rss_count} arXiv items; skipping OAI fallback")

        # Phase 2: Extract linked articles from social posts
        if social_posts:
            logger.info(f"Processing {len(social_posts)} social posts for linked articles")
            linked_articles = await self.link_follower.process_social_posts(
                social_posts,
                self.start_time,
                self.end_time
            )
            all_articles.extend(linked_articles)
            logger.info(f"Extracted {len(linked_articles)} linked articles")

        # Deduplicate by URL
        unique_articles = deduplicate_items(all_articles)
        logger.info(f"Total unique news articles: {len(unique_articles)}")

        # Save to file
        self.save_to_file(unique_articles, f'news_{self.target_date}.json')

        return unique_articles

    async def _collect_rss(self) -> List[CollectedItem]:
        """Collect articles from RSS feeds.

        Non-Reddit feeds fetch in parallel (fast). Reddit feeds fetch
        strictly serially with an inter-request delay: Reddit rate-limits
        burst requests (HTTP 429), and firing its ~8 feeds through parallel
        workers means they all hit reddit.com at once and get throttled.
        A naive `time.sleep` inside each worker doesn't stagger anything
        (they all sleep concurrently), so we process Reddit one-by-one.
        """
        loop = asyncio.get_event_loop()

        reddit_specs = []
        other_specs = []
        for spec in self.feed_specs:
            url = getattr(spec, 'url', spec)
            host = (urlparse(url).hostname or '').lower()
            if host == 'reddit.com' or host.endswith('.reddit.com'):
                reddit_specs.append(spec)
            else:
                other_specs.append(spec)

        articles = []

        # Non-Reddit feeds: fetch in parallel, each timed as its own replay step.
        def fetch_timed(spec):
            url = getattr(spec, 'url', spec)
            with self.time_step('news', step_label_for_url(url)) as step:
                items = self._fetch_feed(spec)
                step.items = len(items)
                return items

        if other_specs:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                tasks = [
                    loop.run_in_executor(executor, fetch_timed, spec)
                    for spec in other_specs
                ]
                results = await asyncio.gather(*tasks)
                for result in results:
                    articles.extend(result)

        # Reddit feeds: fetch strictly serially, spaced to avoid 429.
        # 1.6s between requests keeps us under Reddit's burst limit while
        # adding negligible wall-clock time for ~8 feeds.
        for spec in reddit_specs:
            url = getattr(spec, 'url', spec)
            with self.time_step('news', step_label_for_url(url)) as step:
                items = await loop.run_in_executor(None, self._fetch_feed, spec)
                step.items = len(items)
                articles.extend(items)
            await asyncio.sleep(1.6)

        return articles

    # arXiv targeted-search fallback via OAI-PMH (2026-12-02).
    #
    # export.arxiv.org/api/query is 403-blocked at arXiv's edge (verified from
    # multiple egresses and UAs; arXiv tightened bot detection since early 2026),
    # so the targeted API query lines in rss_feeds.txt return nothing. The OAI-PMH
    # endpoint (oaipmh.arxiv.org/oai) still works and supports date-based queries.
    # rss.arxiv.org category feeds also work but only carry the CURRENT day's
    # items, while news filters to the coverage date (yesterday) - so they cannot
    # replace the dated targeted queries.
    ARXIV_OAI_CATEGORIES = ("cs.AI", "cs.LG", "cs.SE", "cs.CL")
    # Keep only papers whose title/abstract carry Hermes-ecosystem intent, mirroring
    # the keyword pre-filter the analyzer applies. This is deliberately broad: the
    # LLM relevance gate rejects false positives.
    ARXIV_OAI_KEYWORDS = (
        "hermes", "nous research", "nousresearch", "agent", "self-improving",
        "local-first", "local first", "mcp", "model context protocol",
        "tool use", "tool-use", "desktop", "gui", "orchestration", "memory",
    )
    ARXIV_OAI_MAX_ITEMS = 15

    def _collect_arxiv_oai(self) -> List[CollectedItem]:
        """Fallback arXiv collection: OAI-PMH harvest scoped to the report date,
        filtered by Hermes-relevant keywords.

        Only invoked when the RSS path yielded zero arXiv-hosted items (the API
        query lines are blocked). Safe to run every day: one date-scoped harvest,
        keyword-filtered, capped.

        Date semantics (verified 2026-12-02): arXiv announces ~8PM ET (01:00 UTC
        next day), so a paper SUBMITTED on coverage date D carries OAI datestamp
        D+1. The research gatherer therefore queries OAI with `report_date`, and
        the item's true publication date is the v1 version date (the submission
        date), which falls inside the coverage window.
        """
        try:
            harvester = ArxivOAIHarvester(list(self.ARXIV_OAI_CATEGORIES))
            papers = harvester.harvest_date(self.report_date, self.report_date)
            if not papers:
                logger.info("arXiv OAI fallback: no papers for %s", self.report_date)
                return []
            if not harvester.last_harvest_complete:
                logger.warning(
                    "arXiv OAI fallback INCOMPLETE for %s (%s); returning a floor",
                    self.report_date, ", ".join(harvester.incomplete_archives),
                )
        except Exception as e:
            logger.error(f"arXiv OAI fallback failed: {e}")
            return []

        items = []
        for paper in papers:
            haystack = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
            if not any(kw in haystack for kw in self.ARXIV_OAI_KEYWORDS):
                continue
            arxiv_id = paper.get("arxiv_id", "")
            title = (paper.get("title") or "No Title").replace("\n", " ").strip()
            abstract = (paper.get("abstract") or "").replace("\n", " ").strip()
            # v1 version date = submission date = the day's real publication date.
            versions = paper.get("versions") or []
            submitted_str = versions[0].get("date", "") if versions else ""
            try:
                pub_dt = date_parser.parse(submitted_str)
            except (TypeError, ValueError):
                try:
                    pub_dt = datetime.strptime(paper.get("datestamp", ""), "%Y-%m-%d")
                except (TypeError, ValueError):
                    pub_dt = datetime.now()
            # arXiv version dates carry a GMT tz; start_time/end_time are naive,
            # so strip tzinfo to make the comparison valid.
            if getattr(pub_dt, "tzinfo", None) is not None:
                pub_dt = pub_dt.replace(tzinfo=None)
            if not self.is_in_date_range(pub_dt):
                continue
            items.append(CollectedItem(
                id=self.generate_id(arxiv_id),
                title=title,
                content=abstract,
                url=f"https://arxiv.org/abs/{arxiv_id}",
                author=paper.get("authors", ""),
                published=pub_dt.isoformat(),
                source="arXiv (OAI fallback)",
                source_type="arxiv",
                tags=[paper.get("categories", "cs.AI").split()[0]],
                metadata={
                    "feed_url": "oaipmh.arxiv.org/oai",
                    "arxiv_id": arxiv_id,
                    "category": paper.get("categories", ""),
                },
                keywords=self.extract_keywords(f"{title} {abstract}"),
            ))
            if len(items) >= self.ARXIV_OAI_MAX_ITEMS:
                break

        logger.info(f"arXiv OAI fallback: kept {len(items)}/{len(papers)} Hermes-relevant papers")
        return items

    def _is_reddit_empty_throttle(self, feed_url: str, status_code, parsed) -> bool:
        """Reddit's anonymous throttle can serve HTTP 200 with an EMPTY feed body
        (0 entries, bozo False) instead of 429. The retry loop only checks HTTP
        status, so such a response used to be treated as success and silently
        dropped Reddit for the day. The combined multi-sub feed always has
        content, so a 0-entry parse from a reddit.com host is a throttle signal,
        not a quiet feed.

        Only an HTTP 200 qualifies as the empty-throttle signal. Reddit retired
        public RSS for non-moderators (Nov 2026), so a reddit host answering
        4xx/5xx with an empty body is a TERMINAL failure (feed dead/blocked), not
        a transient quota cooldown — retrying it 5x for 90s only burns wall-clock
        time on a feed that will never return items.
        """
        host = (urlparse(feed_url).hostname or '').lower()
        if host != 'reddit.com' and not host.endswith('.reddit.com'):
            return False
        if status_code != 200:
            return False
        return len(getattr(parsed, 'entries', None) or []) == 0

    def _fetch_feed(self, feed) -> List[CollectedItem]:
        """Fetch and parse a single RSS feed.

        Accepts a FeedSpec (preferred) or a bare URL string. When a proxy is
        configured, feeds tagged proxy=off are fetched via the direct session.
        """
        articles = []

        # Accept either a FeedSpec or a plain URL for backward compatibility.
        feed_url = getattr(feed, 'url', feed)
        use_proxy = getattr(feed, 'use_proxy', None)
        # Default: proxied session (which only carries a proxy if one is set).
        # proxy=off -> direct session that bypasses the proxy entirely.
        session = self.direct_session if use_proxy is False else self.feed_session

        try:
            logger.debug(f"Fetching feed: {feed_url} (proxy={'direct' if use_proxy is False else 'default'})")
            # Reddit throttles anonymous RSS intermittently (HTTP 429 on the
            # shared/nat egress IP), and 5xx can be transient too. A single
            # failed request previously dropped the feed for the whole day, so
            # retry retryable statuses with exponential backoff + jitter. Reddit
            # can ALSO answer an in-cooldown request with HTTP 200 and an empty
            # body (see _is_reddit_empty_throttle) — that is retried the same way.
            max_attempts = 5
            base_wait = 2.0
            response = None
            resp = None
            feed_parsed = None
            for attempt in range(1, max_attempts + 1):
                resp = session.get(feed_url, timeout=30)
                if resp.status_code not in (408, 429,) and resp.status_code < 500:
                    feed_parsed = feedparser.parse(
                        resp.content,
                        response_headers={
                            "content-type": resp.headers.get("content-type", "")
                        }
                    )
                    if not self._is_reddit_empty_throttle(feed_url, resp.status_code, feed_parsed):
                        response = resp
                        break
                    # Reddit throttle answered 200 with an empty body: wait a
                    # full cooldown and retry rather than accepting 0 items.
                    wait = 90.0
                    logger.warning(
                        f"Feed {feed_url} HTTP 200 with 0 entries (Reddit anonymous "
                        f"throttle, attempt {attempt}/{max_attempts}); retrying in {wait:.2f}s"
                    )
                    time.sleep(wait)
                    continue
                # Reddit's anonymous RSS quota has a ~60-100s cooldown; the old
                # exponential backoff (max 30s, ~61s total) never cleared it, so the
                # single combined Reddit feed 429'd to 0 items almost every day.
                # For a 429 honor Retry-After, else wait a full cooldown.
                if resp.status_code == 429:
                    ra = resp.headers.get('Retry-After')
                    wait = min(int(ra), 120) if (ra and ra.isdigit()) else 90.0
                else:
                    wait = min(base_wait * (2 ** (attempt - 1)), 30) + 0.25
                logger.warning(
                    f"Feed {feed_url} retryable HTTP {resp.status_code} "
                    f"(attempt {attempt}/{max_attempts}); retrying in {wait:.2f}s"
                )
                time.sleep(wait)
            if response is None:
                raise requests.HTTPError(
                    f"feed {feed_url} still failing after {max_attempts} attempts "
                    f"(last status {resp.status_code if resp else 'unknown'})"
                )
            response.raise_for_status()
            if feed_parsed is None:  # pragma: no cover - joint invariant with response
                raise requests.HTTPError(f"feed {feed_url} returned no parseable body")
            feed = feed_parsed

            if feed.bozo:
                # CharacterEncodingOverride is benign - feedparser handles it correctly
                exc = feed.bozo_exception
                if exc and 'CharacterEncodingOverride' in type(exc).__name__:
                    logger.debug(f"Feed encoding override for {feed_url}: {exc}")
                else:
                    logger.warning(f"Feed warning for {feed_url}: {exc}")

            feed_title = feed.feed.get('title', 'Unknown Source')

            for entry in feed.entries:
                try:
                    # Parse publication date
                    pub_date = self._parse_date(
                        entry.get('published_parsed') or entry.get('updated_parsed')
                    )

                    # Skip if outside date range
                    if not self.is_in_date_range(pub_date):
                        continue

                    # Extract content
                    content = ''
                    if hasattr(entry, 'content'):
                        content = entry.content[0].value
                    elif hasattr(entry, 'summary'):
                        content = entry.summary
                    elif hasattr(entry, 'description'):
                        content = entry.description

                    # Strip HTML tags from content
                    import re
                    content_text = re.sub(r'<[^>]+>', '', content)

                    title = entry.get('title', 'No Title')
                    url = entry.get('link', '')

                    article = CollectedItem(
                        id=self.generate_id(url, title),
                        title=title,
                        content=content_text,
                        url=url,
                        author=entry.get('author', 'Unknown'),
                        published=pub_date.isoformat(),
                        source=feed_title,
                        source_type='rss',
                        tags=[tag.term for tag in entry.get('tags', [])],
                        metadata={
                            'feed_url': feed_url,
                            'raw_summary': entry.get('summary', '')[:500]
                        },
                        keywords=self.extract_keywords(f"{title} {content_text}")
                    )

                    articles.append(article)

                except Exception as e:
                    logger.error(f"Error processing entry from {feed_url}: {e}")

            logger.debug(f"Collected {len(articles)} articles from {feed_url}")

        except Exception as e:
            logger.error(f"Error fetching feed {feed_url}: {e}")

        return articles

    def _parse_date(self, date_struct) -> datetime:
        """Parse date from feedparser date structure."""
        if not date_struct:
            return datetime.now()

        try:
            # feedparser returns time.struct_time
            if hasattr(date_struct, 'tm_year'):
                return datetime(*date_struct[:6])

            # Try parsing string
            if isinstance(date_struct, str):
                return date_parser.parse(date_struct)

        except Exception as e:
            logger.warning(f"Failed to parse date: {e}")

        return datetime.now()

    def add_linked_article_urls(self, seen_urls: set):
        """
        Register URLs already collected from RSS to avoid duplicates.

        Args:
            seen_urls: Set of normalized URLs already collected.
        """
        self.link_follower.seen_urls.update(seen_urls)
