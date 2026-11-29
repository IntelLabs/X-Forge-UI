"""Search Hugging Face's public model index for the model picker.

Only the text typed in the search box is sent. No credential is attached, so gated models are
listed but marked, and fetching one still needs a token in the job's environment.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from .config import Settings

_TIMEOUT_S = 15


class SearchError(RuntimeError):
    pass


def search(query: str, settings: Settings, pipeline_tag: str | None = None) -> list[dict]:
    """``pipeline_tag``: None for the Settings filter, "" for every kind of model."""
    hf = settings.huggingface
    tag = hf.pipeline_tag if pipeline_tag is None else pipeline_tag
    params = {
        "search": query,
        "limit": hf.search_limit,
        "sort": "downloads",
        "direction": -1,
        "full": "true",
    }
    if tag:
        params["pipeline_tag"] = tag
    url = f"{hf.endpoint.rstrip('/')}/api/models?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "xe-forge-ui",
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as res:  # noqa: S310
            rows = json.load(res)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SearchError(f"Hugging Face search failed: {e}") from e
    return [
        {
            "id": r.get("id") or r.get("modelId"),
            "downloads": r.get("downloads"),
            "likes": r.get("likes"),
            "pipeline_tag": r.get("pipeline_tag"),
            "gated": bool(r.get("gated")),
            "last_modified": r.get("lastModified"),
        }
        for r in rows
        if isinstance(r, dict) and (r.get("id") or r.get("modelId"))
    ]
