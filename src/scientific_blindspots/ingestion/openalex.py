"""Download a bounded OpenAlex journal panel with a resumable page cache."""

import gzip
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

API = "https://api.openalex.org/works"
SELECT = (
    "id,title,publication_year,publication_date,type,primary_location,"
    "topics,abstract_inverted_index,referenced_works"
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def short_id(value):
    return str(value).rstrip("/").rsplit("/", 1)[-1]


class OpenAlex:
    def __init__(self, cache, pause, request_limit):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pause = pause
        self.request_limit = request_limit
        self.requests = 0
        self.remaining = None
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Scientific-Blindspots/0.1 (academic metadata benchmark)"
        key = os.environ.get("OPENALEX_API_KEY")
        if key:
            self.session.headers["Authorization"] = f"Bearer {key}"

    def get(self, params, offline=False):
        cache_key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{cache_key}.json.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as cached:
                return json.load(cached)
        if offline:
            raise FileNotFoundError(f"Missing cached OpenAlex page {cache_key}")
        for attempt in range(5):
            if self.requests >= self.request_limit or self.remaining == 0:
                raise RuntimeError("OpenAlex request budget exhausted. Resume with the existing page cache.")
            if self.requests:
                time.sleep(self.pause)
            self.requests += 1
            try:
                response = self.session.get(API, params=params, timeout=(10, 45), allow_redirects=False)
            except (requests.Timeout, requests.ConnectionError):
                delay = 2**attempt
            else:
                remaining = response.headers.get("X-RateLimit-Remaining")
                self.remaining = int(remaining) if remaining and remaining.isdigit() else None
                if response.status_code == 200:
                    payload = response.json()
                    if not isinstance(payload.get("results"), list) or not isinstance(payload.get("meta"), dict):
                        raise RuntimeError("OpenAlex returned an unexpected response schema.")
                    entry = {
                        "fetched_at_utc": datetime.now(UTC).isoformat(),
                        "query": params,
                        "payload": payload,
                        "body_sha256": hashlib.sha256(response.content).hexdigest(),
                    }
                    with NamedTemporaryFile(dir=self.cache, delete=False) as temp:
                        temp.write(gzip.compress(json.dumps(entry, ensure_ascii=False).encode(), mtime=0))
                    Path(temp.name).replace(path)
                    return entry
                if response.status_code not in {429, 500, 502, 503, 504}:
                    raise RuntimeError(f"OpenAlex returned HTTP {response.status_code} for {params}")
                retry = response.headers.get("Retry-After")
                delay = 2**attempt
                if retry:
                    try:
                        delay = max(delay, float(retry))
                    except ValueError:
                        delay = max(delay, (parsedate_to_datetime(retry) - datetime.now(UTC)).total_seconds())
                if response.status_code == 429 and (self.remaining == 0 or delay > 60):
                    raise RuntimeError("OpenAlex throttled extraction. Resume with the existing page cache after reset.")
            if attempt < 4:
                time.sleep(delay)
        raise RuntimeError(f"OpenAlex page failed after five attempts: {params}")


def extract(config, cache, offline=False):
    client = OpenAlex(cache, config["pause_seconds"], config["max_requests"])
    sources = "|".join(source["id"] for source in config["sources"])
    work_type = config["work_type"]
    records, pages, strata = [], [], []
    all_ids = set()
    for year in range(config["start_year"], config["end_year"] + 1):
        count = None
        year_ids = set()
        page = 1
        while count is None or len(year_ids) < count:
            params = {
                "filter": f"primary_location.source.id:{sources},publication_year:{year},type:{work_type}",
                "select": SELECT,
                "sort": "openalex:asc",
                "per_page": config["page_size"],
                "page": page,
            }
            entry = client.get(params, offline)
            payload = entry["payload"]
            if count is None:
                count = payload["meta"]["count"]
                if count > 10_000:
                    raise ValueError(f"Year {year} exceeds basic paging. Shard by source or use cursor paging.")
            if count != payload["meta"]["count"]:
                raise RuntimeError(f"OpenAlex result count drifted during extraction for {year}; refresh that year.")
            actual = payload["results"]
            expected_page_size = min(config["page_size"], count - len(year_ids))
            if len(actual) != expected_page_size:
                raise RuntimeError(f"Unexpected page length for {year}, page {page}.")
            for work in actual:
                work_id = short_id(work.get("id"))
                if work_id in all_ids or work.get("publication_year") != year:
                    raise RuntimeError(f"Duplicate or out-of-stratum work {work_id}; refresh that year.")
                location = work.get("primary_location") or {}
                source_id = short_id((location.get("source") or {}).get("id"))
                if source_id not in sources.split("|") or work.get("type") != work_type:
                    raise RuntimeError(f"Work {work_id} violates the panel filter.")
                all_ids.add(work_id)
                year_ids.add(work_id)
                records.append(work)
            pages.append({key: entry[key] for key in ("query", "body_sha256", "fetched_at_utc")})
            page += 1
        strata.append({"year": year, "works": count, "pages": page - 1})
        print(f"OpenAlex {year}: {count:,} works", flush=True)
    manifest = {
        "source": API,
        "license": "CC0",
        "benchmark": "retrospective_publication_date",
        "selection": "Complete returned article set for fixed primary-source panel, by publication year",
        "panel": config["sources"],
        "strata": strata,
        "works": len(records),
        "pages": pages,
    }
    return records, manifest
