"""Extractive decision extraction from corpus documents.

Heuristic and honest: every decision sentence and evidence quote is an
exact substring of its source document body. No LLM, no paraphrase.
Documents that fail the secret scan are skipped entirely (never indexed)
and counted for build_index stats.
"""

import datetime
import re

from . import secrets

ALLOWED_OWNER = "GeltraxGT"
MAX_PER_DOCUMENT = 3
_MIN_SCORE = 3
_MIN_LEN = 25
_MAX_QUOTE = 500

# (tag, weight, cue regex). Weights: 3 = strong decision cue,
# 2 = medium, 1 = weak (only counts in combination).
_CUES = [
    ("decision", 3, r"\b(?:decided|decide|decides|decision|chose|chosen|choose|choosing|"
                    r"settled on|went with|picked|selected)\b"),
    ("alternative", 3, r"\b(?:instead of|rather than)\b"),
    ("rejection", 3, r"\b(?:rejected|rejects|rejecting|ruled out|refused|refuses|refusing|declined|declines)\b"),
    ("deferral", 3, r"\b(?:parked|parking|deferred|deferring|postponed|put off)\b"),
    ("change", 3, r"\b(?:switched|switching|migrated|migrating|removed|removing|"
                  r"dropped|dropping|replaced|replacing)\b"),
    ("default", 3, r"\boff by default\b|\bon by default\b"),
    ("adoption", 2, r"\b(?:will use|we use|using|adopted|adopting|"
                    r"introduced)\b"),
    ("retention", 2, r"\b(?:kept|keep|keeps|stays|stay|remains|remain|"
                     r"retained|unchanged)\b"),
    ("rule", 2, r"\b(?:must|never|rule|rules|limit|limits|required|"
                r"not allowed|forbidden)\b"),
    ("honesty", 2, r"\b(?:honest|honestly|labelled|labeled|unverified|"
                   r"no record)\b"),
    ("rule", 1, r"(?<!-)\bonly\b|\balways\b"),
    ("deferral", 1, r"\b(?:for now|later|eventually)\b"),
]
_CUES = [(tag, weight, re.compile(pattern, re.IGNORECASE))
         for tag, weight, pattern in _CUES]

_RATIONALE_CUE = re.compile(
    r"\b(?:because|since|so that|to avoid|in order to|otherwise|"
    r"the reason)\b",
    re.IGNORECASE,
)
_BECAUSE_CLAUSE = re.compile(r"\bbecause\s+(.+?)\.?$", re.IGNORECASE)
_ALTERNATIVE = re.compile(
    r"\b(?:instead of|rather than)\s+([^.;,\n]+?)"
    r"(?=\s+(?:because|since|so that|to avoid)\b|[.;]|$)",
    re.IGNORECASE,
)
_OVER_ALTERNATIVE = re.compile(
    r"\b(?:chose|chosen|choose|preferred|picked|selected)\b[^.;]*?"
    r"\bover\s+([^.;,\n]+?)(?=\s+(?:because|since)\b|[.;]|$)",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]+|[^.!?\n]+$")
_STOPWORDS = frozenset(
    "a an the and or of to in for on with is are was were be been it its "
    "this that we i you they he she as at by from will would can could "
    "should do does did not no yes if then than so such into over under"
    .split()
)


def _sentences(body):
    """Split body into sentence strings, each an exact substring of body.

    Markdown line prefixes (headings, bullets, quotes) are stripped by
    slicing, which keeps the remainder a contiguous substring. Fenced
    code blocks are skipped.
    """
    sentences = []
    in_fence = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue
        # Strip leading markdown markers by slicing the stripped line;
        # the result is still a contiguous substring of the body.
        text = re.sub(r"^(?:#{1,6}\s+|[-*+]\s+|>\s+|\d+[.)]\s+)", "",
                      stripped)
        for match in _SENTENCE.finditer(text):
            sentence = match.group(0).strip()
            if len(sentence) >= _MIN_LEN:
                sentences.append(sentence)
    return sentences


def _score(sentence):
    score = 0
    tags = []
    for tag, weight, pattern in _CUES:
        if pattern.search(sentence):
            score += weight
            if tag not in tags:
                tags.append(tag)
    if score >= 2 and _RATIONALE_CUE.search(sentence):
        score += 1
    return score, tags


def _alternatives(sentence):
    found = []
    for pattern in (_ALTERNATIVE, _OVER_ALTERNATIVE):
        for match in pattern.finditer(sentence):
            alt = match.group(1).strip(" \t\"'`")
            alt = re.sub(r"^(?:the|a|an)\s+", "", alt, flags=re.IGNORECASE)
            alt = re.sub(r"\s+(?:for now|approach|option)$", "", alt,
                         flags=re.IGNORECASE)
            if alt and len(alt) <= 80 and alt.lower() not in (
                    a.lower() for a in found):
                found.append(alt)
    return found[:3]


def _rationale(sentence, following):
    if following and _RATIONALE_CUE.search(following):
        return following
    match = _BECAUSE_CLAUSE.search(sentence)
    if match:
        clause = match.group(1).strip()
        if clause:
            return clause[0].upper() + clause[1:]
    return ""


def _title_from_sentence(sentence):
    title = re.sub(
        r"^(?:we|i|the team)\s+(?:have\s+|has\s+)?"
        r"(?:decided|chose|chosen|picked|selected|settled on|went with)"
        r"\s+(?:to\s+)?",
        "", sentence, flags=re.IGNORECASE,
    ).strip()
    title = title.rstrip(".")
    if title:
        title = title[0].upper() + title[1:]
    if len(title) > 90:
        title = title[:87].rsplit(" ", 1)[0] + "..."
    return title or "Decision"


def _trim_quote(sentence):
    if len(sentence) <= _MAX_QUOTE:
        return sentence
    return sentence[:_MAX_QUOTE].rsplit(" ", 1)[0]


def _tokens(text):
    return {
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOPWORDS and len(token) > 2
    }


def _similar(left, right):
    if not left or not right:
        return False
    return len(left & right) / len(left | right) >= 0.85


def _extract(documents):
    """Return (decision records without ids, skipped_secret_count)."""
    records = []
    skipped = 0
    # Earliest first so dedupe keeps the earliest statement of a decision.
    ordered = sorted(
        documents,
        key=lambda d: (d.get("date") or "9999", d.get("repo") or "",
                       d.get("id") or ""),
    )
    for doc in ordered:
        body = doc.get("body") or ""
        title = doc.get("title") or ""
        if not secrets.is_clean(body) or not secrets.is_clean(title):
            skipped += 1
            continue
        sentences = _sentences(body)
        scored = []
        seen = set()
        for index, sentence in enumerate(sentences):
            normalised = " ".join(sentence.lower().split())
            if normalised in seen:
                continue
            seen.add(normalised)
            score, tags = _score(sentence)
            if score >= _MIN_SCORE:
                scored.append((score, index, sentence, tags))
        # A following sentence with a rationale cue and no strong cue of
        # its own is that decision's rationale, not a separate decision.
        by_index = {item[1]: item for item in scored}
        consumed = set()
        for _s, index, _sentence, _t in scored:
            following = by_index.get(index + 1)
            if following and _RATIONALE_CUE.search(following[2]) and not any(
                    weight == 3 and pattern.search(following[2])
                    for _tag, weight, pattern in _CUES):
                consumed.add(index + 1)
        scored = [item for item in scored if item[1] not in consumed]
        # Top cue sentences first; skip near-duplicates within the doc.
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = []
        for item in scored:
            if len(chosen) >= MAX_PER_DOCUMENT:
                break
            tokens = _tokens(item[2])
            if any(_similar(tokens, _tokens(other[2])) for other in chosen):
                continue
            # A sentence serving as the rationale of an already-chosen
            # decision is not a separate decision (unless strongly cued).
            if item[0] < 5 and _RATIONALE_CUE.search(item[2]) and any(
                    other[1] + 1 == item[1] for other in chosen):
                continue
            chosen.append(item)
        for rank, (_score_value, index, sentence, tags) in enumerate(chosen):
            following = (sentences[index + 1]
                         if index + 1 < len(sentences) else "")
            if rank == 0 and doc.get("type") in ("pr", "issue") \
                    and title.strip():
                headline = title.strip()
                if len(headline) > 90:
                    headline = headline[:87].rsplit(" ", 1)[0] + "..."
            else:
                headline = _title_from_sentence(sentence)
            date = doc.get("date") or ""
            records.append({
                "repo": doc.get("repo") or "",
                "date": date[:10] if re.match(r"\d{4}-\d{2}-\d{2}", date)
                        else "",
                "title": headline,
                "decision": sentence,
                "alternatives": _alternatives(sentence),
                "rationale": _rationale(sentence, following),
                "evidence": [{
                    "quote": _trim_quote(sentence),
                    "url": doc.get("url") or "",
                    "type": doc.get("type") or "",
                }],
                "source_url": doc.get("url") or "",
                "tags": tags,
                "_tokens": _tokens(sentence),
            })

    # Global dedupe: near-identical decisions keep the earliest record and
    # absorb the later record's evidence (capped at 3 quotes).
    deduped = []
    for record in records:
        twin = None
        for kept in deduped:
            if _similar(record["_tokens"], kept["_tokens"]):
                twin = kept
                break
        if twin is None:
            deduped.append(record)
        else:
            known = {(e["quote"], e["url"]) for e in twin["evidence"]}
            for evidence in record["evidence"]:
                if (evidence["quote"], evidence["url"]) not in known \
                        and len(twin["evidence"]) < 3:
                    twin["evidence"].append(evidence)
            for alt in record["alternatives"]:
                if alt not in twin["alternatives"]:
                    twin["alternatives"].append(alt)
            if not twin["rationale"] and record["rationale"]:
                twin["rationale"] = record["rationale"]

    deduped.sort(key=lambda r: (r["date"] or "9999-99-99", r["repo"],
                                r["title"]))
    for number, record in enumerate(deduped, start=1):
        record.pop("_tokens", None)
        # Contract field order: id first.
        ordered_record = {"id": "d%04d" % number}
        ordered_record.update(record)
        deduped[number - 1] = ordered_record
    return deduped, skipped


def extract_decisions(documents):
    """Extract decision records (contract shape) from corpus documents."""
    records, _skipped = _extract(documents)
    return records


def build_index(documents, owner, repos):
    """Build the data/index.json dict from corpus documents.

    Refuses owners other than GeltraxGT. ``stats.by_repo`` and
    ``stats.by_type`` count corpus documents; ``skipped_secret_documents``
    counts documents dropped by the secret scan before extraction.
    """
    if owner != ALLOWED_OWNER:
        raise ValueError(
            "Decision Memory only indexes %s repos; refusing owner %r"
            % (ALLOWED_OWNER, owner)
        )
    decisions, skipped = _extract(documents)
    by_repo = {}
    by_type = {}
    for doc in documents:
        repo = doc.get("repo") or ""
        doc_type = doc.get("type") or ""
        by_repo[repo] = by_repo.get(repo, 0) + 1
        by_type[doc_type] = by_type.get(doc_type, 0) + 1
    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc)
                        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "owner": owner,
        "repos": list(repos),
        "stats": {
            "documents": len(documents),
            "decisions": len(decisions),
            "by_repo": dict(sorted(by_repo.items())),
            "by_type": dict(sorted(by_type.items())),
            "skipped_secret_documents": skipped,
        },
        "decisions": decisions,
    }
