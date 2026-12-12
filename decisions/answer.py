"""Extractive, cited answers and the decision timeline.

No LLM is involved: an answer is the top retrieved decisions above a
relevance floor, each shown with its evidence quotes and source links.
Below the floor (or with no query-term overlap at all) the answer is an
honest "no record" that names the closest topics actually in the index,
rather than dressing up a weak match as an answer.
"""

from collections import Counter

from .retrieval import Retriever

__all__ = [
    "RELEVANCE_FLOOR",
    "answer_question",
    "format_answer",
    "format_timeline",
    "index_decisions",
]

# Hybrid scores live in [0, 1] (see retrieval.Retriever). A decision whose
# title/decision matches the question's key terms scores well above this;
# a single incidental mention in a long rationale, against a multi-term
# question, scores below it.
RELEVANCE_FLOOR = 0.12

_DECISION_FIELDS = (
    "id",
    "repo",
    "date",
    "title",
    "decision",
    "alternatives",
    "rationale",
    "evidence",
    "source_url",
    "tags",
)


def index_decisions(index):
    """Extract the decision list from an index dict (or a bare list)."""
    if isinstance(index, dict):
        decisions = index.get("decisions") or []
    elif isinstance(index, list):
        decisions = index
    else:
        decisions = []
    return [d for d in decisions if isinstance(d, dict)]


def _closest_topics(decisions, limit=5):
    """Most common tags and repos, ties broken alphabetically."""
    tag_counts = Counter()
    repo_counts = Counter()
    for decision in decisions:
        repo = decision.get("repo")
        if isinstance(repo, str) and repo:
            repo_counts[repo] += 1
        tags = decision.get("tags") or []
        if isinstance(tags, str):
            tags = [tags]
        for tag in tags:
            if isinstance(tag, str) and tag:
                tag_counts[tag] += 1

    def top(counter):
        return [
            name
            for name, _ in sorted(
                counter.items(), key=lambda item: (-item[1], item[0])
            )[:limit]
        ]

    return top(tag_counts), top(repo_counts)


def _no_record_message(question, decisions, retriever):
    if not decisions:
        return (
            "No record found for %r. The decision index is empty, so there "
            "is nothing to answer from yet. Run ingest and build first, "
            "then ask again." % question
        )
    tags, repos = _closest_topics(decisions)
    closest = []
    if tags:
        closest.append("topics: " + ", ".join(tags))
    if repos:
        closest.append("repos: " + ", ".join(repos))
    closest_text = (
        " Closest topics in the index — " + "; ".join(closest) + "."
        if closest
        else ""
    )
    if not retriever.has_overlap(question):
        reason = "no recorded decision mentions those terms"
    else:
        reason = "no recorded decision matches closely enough"
    return (
        "No record found for %r: %s, so there is no honest extractive "
        "answer to give.%s Try asking about one of those, or rephrase "
        "with the project or technology name." % (question, reason, closest_text)
    )


def answer_question(index, question, top=5):
    """Answer a question from the index.

    Returns {"question", "found", "results", "message"} where each result
    carries the decision fields plus "score" and its "evidence" list.
    ``found`` is False (with an honest no-record message naming the
    closest topics) when nothing clears the relevance floor.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if top is None or top < 1:
        raise ValueError("top must be at least 1")
    question = question.strip()
    decisions = index_decisions(index)
    retriever = Retriever(decisions)
    # Fetch a few extra candidates so filtering by the floor cannot hide
    # a result that should have made the cut within `top`.
    candidates = retriever.search(question, top=max(top, top * 2))
    results = []
    for decision, score in candidates:
        if score < RELEVANCE_FLOOR:
            continue
        result = {field: decision.get(field) for field in _DECISION_FIELDS}
        result["alternatives"] = result["alternatives"] or []
        result["evidence"] = result["evidence"] or []
        result["tags"] = result["tags"] or []
        result["score"] = round(score, 4)
        results.append(result)
        if len(results) >= top:
            break
    if not results:
        return {
            "question": question,
            "found": False,
            "results": [],
            "message": _no_record_message(question, decisions, retriever),
        }
    noun = "decision" if len(results) == 1 else "decisions"
    return {
        "question": question,
        "found": True,
        "results": results,
        "message": (
            "Found %d recorded %s relevant to %r (extractive answer, "
            "cited below; no LLM involved)."
            % (len(results), noun, question)
        ),
    }


def _evidence_lines(evidence):
    lines = []
    if isinstance(evidence, dict):
        evidence = [evidence]
    for item in evidence or []:
        if isinstance(item, dict):
            quote = item.get("quote")
            url = item.get("url")
            kind = item.get("type")
        elif isinstance(item, str):
            quote, url, kind = item, None, None
        else:
            continue
        if quote:
            lines.append('  > "%s"' % quote)
        citation = "  — "
        if kind:
            citation += "%s: " % kind
        if url:
            citation += url
        if url or kind:
            lines.append(citation.rstrip())
    return lines


def format_answer(result):
    """Render an answer_question() result as human-readable text."""
    lines = []
    question = result.get("question")
    if question:
        lines.append("Q: %s" % question)
        lines.append("")
    lines.append(result.get("message") or "")
    if not result.get("found"):
        return "\n".join(lines).rstrip() + "\n"
    for position, item in enumerate(result.get("results") or [], start=1):
        lines.append("")
        heading = "%d. %s" % (position, item.get("title") or "(untitled)")
        meta = []
        if item.get("repo"):
            meta.append(str(item["repo"]))
        if item.get("date"):
            meta.append(str(item["date"]))
        if item.get("id"):
            meta.append(str(item["id"]))
        if meta:
            heading += "  [%s]" % " · ".join(meta)
        if item.get("score") is not None:
            heading += "  (score %.3f)" % item["score"]
        lines.append(heading)
        if item.get("decision"):
            lines.append("   Decision: %s" % item["decision"])
        if item.get("rationale"):
            lines.append("   Rationale: %s" % item["rationale"])
        alternatives = item.get("alternatives") or []
        if isinstance(alternatives, str):
            alternatives = [alternatives]
        if alternatives:
            lines.append("   Alternatives considered:")
            for alternative in alternatives:
                lines.append("     - %s" % alternative)
        evidence_lines = _evidence_lines(item.get("evidence"))
        if evidence_lines:
            lines.append("   Evidence:")
            lines.extend("   " + line if not line.startswith("   ") else line
                         for line in evidence_lines)
        if item.get("source_url"):
            lines.append("   Source: %s" % item["source_url"])
        tags = item.get("tags") or []
        if tags:
            lines.append("   Tags: %s" % ", ".join(str(tag) for tag in tags))
    return "\n".join(lines).rstrip() + "\n"


def _month_key(decision):
    date = str(decision.get("date") or "")
    if len(date) >= 7 and date[4] == "-" and date[:4].isdigit():
        return date[:7]
    return None


def format_timeline(index, repo=None):
    """Chronological decision timeline, grouped by month.

    Optionally filtered to one repo. Unknown dates group last under
    "Unknown date" instead of silently disappearing.
    """
    decisions = index_decisions(index)
    all_repos = sorted(
        {d["repo"] for d in decisions if isinstance(d.get("repo"), str)}
    )
    if repo:
        decisions = [d for d in decisions if d.get("repo") == repo]
    decisions = sorted(
        decisions,
        key=lambda d: (
            _month_key(d) is None,
            str(d.get("date") or ""),
            str(d.get("id") or ""),
        ),
    )
    title = "Decision timeline"
    if repo:
        title += " — %s" % repo
    lines = [title, "=" * len(title)]
    if not decisions:
        if repo:
            lines.append("No decisions recorded for repo %r." % repo)
            if all_repos:
                lines.append(
                    "Repos in the index: %s." % ", ".join(all_repos)
                )
        else:
            lines.append(
                "No decisions recorded yet. Run ingest and build first."
            )
        return "\n".join(lines) + "\n"
    noun = "decision" if len(decisions) == 1 else "decisions"
    lines.append("%d %s, oldest first." % (len(decisions), noun))
    current_month = None
    for decision in decisions:
        month = _month_key(decision) or "Unknown date"
        if month != current_month:
            current_month = month
            lines.append("")
            lines.append(month)
            lines.append("-" * len(month))
        date = str(decision.get("date") or "unknown date")
        entry = "- %s" % date
        if decision.get("repo"):
            entry += " [%s]" % decision["repo"]
        entry += " %s" % (decision.get("title") or "(untitled)")
        if decision.get("id"):
            entry += " (%s)" % decision["id"]
        lines.append(entry)
        if decision.get("source_url"):
            lines.append("  %s" % decision["source_url"])
    return "\n".join(lines) + "\n"
