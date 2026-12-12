"""Fetch a decision corpus from GitHub (GeltraxGT repos only).

Stdlib only (urllib). All network access goes through ``_get_json`` so
tests can monkeypatch it; nothing else in this module touches the network.

Corpus document shape (binding contract):
    {"id", "repo", "type": pr|issue|comment|review|commit|readme,
     "title", "body", "url", "date", "author"}
"""

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request

ALLOWED_OWNER = "GeltraxGT"
API_BASE = "https://api.github.com"


def _get_json(url, token=None):
    """GET ``url`` from the GitHub API and return parsed JSON.

    Raises urllib.error.HTTPError / URLError on failure. The token is
    only ever placed in the Authorization header, never logged.
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "decision-memory",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def _url(path, params=None):
    url = API_BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    return url


def _paginate(path, token, limit, params=None):
    """Fetch list pages until ``limit`` items or a short/empty page."""
    if limit <= 0:
        return []
    per_page = min(100, limit)
    items = []
    page = 1
    while len(items) < limit:
        query = dict(params or {})
        query.update({"per_page": per_page, "page": page})
        batch = _get_json(_url(path, query), token)
        if not isinstance(batch, list) or not batch:
            break
        items.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
    return items[:limit]


def _author(item):
    user = item.get("user") or {}
    return user.get("login") or ""


def _doc(doc_id, repo, doc_type, title, body, url, date, author):
    return {
        "id": doc_id,
        "repo": repo,
        "type": doc_type,
        "title": title or "",
        "body": body or "",
        "url": url or "",
        "date": date or "",
        "author": author or "",
    }


def _issue_number_from_url(url):
    tail = (url or "").rstrip("/").rsplit("/", 1)[-1]
    return tail if tail.isdigit() else ""


def _fetch_issues_and_prs(base, token, max_per_type):
    """Issues endpoint returns both; PRs carry a ``pull_request`` key.

    Each type is capped at ``max_per_type``; scanning stops once both caps
    are hit, a short page arrives, or twice the cap has been scanned (so a
    repo with many PRs and few issues cannot page forever).
    """
    issues, prs = [], []
    if max_per_type <= 0:
        return issues, prs
    per_page = min(100, max_per_type)
    page = 1
    scanned = 0
    while len(issues) < max_per_type or len(prs) < max_per_type:
        if scanned >= 2 * max_per_type:
            break
        batch = _get_json(
            _url(
                base + "/issues",
                {"state": "all", "per_page": per_page, "page": page},
            ),
            token,
        )
        if not isinstance(batch, list) or not batch:
            break
        scanned += len(batch)
        for item in batch:
            if "pull_request" in item:
                if len(prs) < max_per_type:
                    prs.append(item)
            elif len(issues) < max_per_type:
                issues.append(item)
        if len(batch) < per_page:
            break
        page += 1
    return issues, prs


def _fetch_repo(owner, repo, token, max_per_type):
    docs = []
    base = "/repos/%s/%s" % (owner, urllib.parse.quote(repo, safe=""))

    issues, prs = _fetch_issues_and_prs(base, token, max_per_type)
    for item in issues:
        docs.append(_doc(
            "%s:issue:%s" % (repo, item.get("number")),
            repo, "issue", item.get("title"), item.get("body"),
            item.get("html_url"), item.get("created_at"), _author(item),
        ))
    for item in prs:
        docs.append(_doc(
            "%s:pr:%s" % (repo, item.get("number")),
            repo, "pr", item.get("title"), item.get("body"),
            item.get("html_url"), item.get("created_at"), _author(item),
        ))

    for item in _paginate(base + "/issues/comments", token, max_per_type):
        if not (item.get("body") or "").strip():
            continue
        number = _issue_number_from_url(item.get("issue_url"))
        docs.append(_doc(
            "%s:comment:%s" % (repo, item.get("id")),
            repo, "comment",
            "Comment on #%s" % number if number else "Comment",
            item.get("body"), item.get("html_url"),
            item.get("created_at"), _author(item),
        ))

    # PR review comments (inline) and PR reviews both map to type "review".
    for item in _paginate(base + "/pulls/comments", token, max_per_type):
        if not (item.get("body") or "").strip():
            continue
        docs.append(_doc(
            "%s:review-comment:%s" % (repo, item.get("id")),
            repo, "review",
            "Review comment on %s" % item.get("path")
            if item.get("path") else "Review comment",
            item.get("body"), item.get("html_url"),
            item.get("created_at"), _author(item),
        ))

    reviews = []
    for pr in prs:
        if len(reviews) >= max_per_type:
            break
        remaining = max_per_type - len(reviews)
        batch = _paginate(
            "%s/pulls/%s/reviews" % (base, pr.get("number")),
            token, remaining,
        )
        for item in batch:
            if (item.get("body") or "").strip():
                reviews.append((pr.get("number"), item))
    for number, item in reviews[:max_per_type]:
        docs.append(_doc(
            "%s:review:%s" % (repo, item.get("id")),
            repo, "review", "Review on PR #%s" % number,
            item.get("body"), item.get("html_url"),
            item.get("submitted_at"), _author(item),
        ))

    for item in _paginate(base + "/commits", token, max_per_type):
        commit = item.get("commit") or {}
        message = commit.get("message") or ""
        commit_author = commit.get("author") or {}
        sha = item.get("sha") or ""
        docs.append(_doc(
            "%s:commit:%s" % (repo, sha[:12]),
            repo, "commit", message.splitlines()[0] if message else "",
            message, item.get("html_url"), commit_author.get("date"),
            _author(item) or commit_author.get("name") or "",
        ))

    try:
        readme = _get_json(_url(base + "/readme"), token)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        readme = None
    if isinstance(readme, dict) and readme.get("content"):
        try:
            body = base64.b64decode(readme["content"]).decode(
                "utf-8", errors="replace"
            )
        except (ValueError, TypeError):
            body = ""
        if body.strip():
            docs.append(_doc(
                "%s:readme" % repo, repo, "readme",
                readme.get("name") or "README", body,
                readme.get("html_url"), "", owner,
            ))

    return docs


def fetch_corpus(owner, repos, token=None, max_per_type=100):
    """Fetch corpus documents for ``repos`` owned by GeltraxGT.

    Refuses any other owner with ValueError (contract rule). ``token``
    defaults to the GITHUB_TOKEN environment variable when not given.
    ``max_per_type`` caps documents of each type per repo.
    """
    if owner != ALLOWED_OWNER:
        raise ValueError(
            "Decision Memory only ingests %s repos; refusing owner %r"
            % (ALLOWED_OWNER, owner)
        )
    if token is None:
        token = os.environ.get("GITHUB_TOKEN") or None
    docs = []
    for repo in repos:
        docs.extend(_fetch_repo(owner, str(repo), token, max_per_type))
    return docs


def save_corpus(docs, path):
    """Write corpus documents to ``path`` as JSON, creating parent dirs."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(docs, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_corpus(path):
    """Load corpus documents previously written by save_corpus."""
    with open(path, "r", encoding="utf-8") as handle:
        docs = json.load(handle)
    if not isinstance(docs, list):
        raise ValueError("corpus file must contain a JSON list: %s" % path)
    return docs
