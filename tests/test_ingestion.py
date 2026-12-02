import json

import pytest

from scientific_blindspots.ingestion.openalex import OpenAlex
from scientific_blindspots.preprocessing.corpus import abstract_text, normalize


class Response:
    status_code = 200
    headers = {"X-RateLimit-Remaining": "10"}
    content = b'{"results": [], "meta": {}}'

    @staticmethod
    def json():
        return json.loads(Response.content)


def test_cache_is_reusable_and_does_not_persist_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "example-secret")
    client = OpenAlex(tmp_path, 0, 2)
    monkeypatch.setattr(client.session, "get", lambda *a, **kw: Response())
    params = {"filter": "publication_year:2020"}
    entry = client.get(params)
    assert "example-secret" not in json.dumps(entry)
    assert entry == client.get(params, offline=True)
    assert client.requests == 1
    with pytest.raises(FileNotFoundError):
        client.get({"filter": "publication_year:2021"}, offline=True)


def test_inverted_abstract_reconstructs_positions():
    assert abstract_text({"hi": [0, 2], "bye": [1]}) == "hi bye hi"
    assert abstract_text(None) == ""


def test_publication_date_and_year_must_match():
    with pytest.raises(ValueError, match="year and date disagree"):
        normalize([{"id": "W1", "primary_location": {"source": {}},
                    "publication_year": 2022, "publication_date": "2023-01-01"}])
