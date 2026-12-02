"""Normalize raw OpenAlex works while retaining missingness and topic scores."""

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd

from scientific_blindspots.ingestion.openalex import short_id, write_json


def abstract_text(inverted):
    if not inverted:
        return ""
    return " ".join(token for _, token in sorted(
        (position, token) for token, positions in inverted.items() for position in positions
    ))


def normalize(records):
    works, assignments = [], []
    for record in records:
        work_id = short_id(record["id"])
        source = record["primary_location"]["source"]
        year = int(record["publication_year"])
        published = date.fromisoformat(record["publication_date"])
        if published.year != year:
            raise ValueError(f"Publication year and date disagree for {work_id}")
        works.append({
            "work_id": work_id,
            "year": year,
            "date": published.isoformat(),
            "source_id": short_id(source["id"]),
            "title": record.get("title") or "",
            "abstract": abstract_text(record.get("abstract_inverted_index")),
            "reference_count_recorded": len(record.get("referenced_works") or []),
        })
        seen = set()
        for topic in record.get("topics") or []:
            topic_id = short_id(topic["id"])
            if topic_id in seen:
                raise ValueError(f"Duplicate topic {topic_id} for {work_id}")
            seen.add(topic_id)
            score = float(topic["score"])
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid topic confidence for {work_id}")
            assignments.append({
                "work_id": work_id,
                "topic_id": topic_id,
                "topic": topic["display_name"],
                "field_id": short_id(topic["field"]["id"]),
                "field": topic["field"]["display_name"],
                "subfield_id": short_id(topic["subfield"]["id"]),
                "subfield": topic["subfield"]["display_name"],
                "score": score,
            })
    works_table = pd.DataFrame(works).sort_values(["year", "work_id"], ignore_index=True)
    assignments_table = pd.DataFrame(assignments).sort_values(["work_id", "topic_id"], ignore_index=True)
    return works_table, assignments_table


def save_corpus(records, provenance, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    works, topics = normalize(records)
    provenance["files"] = {}
    for name, frame in (("works.parquet", works), ("assignments.parquet", topics)):
        temporary = out / f"{name}.tmp"
        frame.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(out / name)
        with (out / name).open("rb") as stream:
            provenance["files"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(out / "provenance.json", provenance)
