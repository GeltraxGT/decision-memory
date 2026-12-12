"""Credential-looking content detection and redaction.

Stdlib only. Findings report the *kind* of credential only -- never the
matched value -- so scan results are safe to log or store.
"""

import re

# Values that look like placeholders / references rather than real secrets.
_PLACEHOLDER = (
    r"(?:None|null|true|false|undefined|os\.environ|process\.env|"
    r"\$\{|<[^>]*>|x{3,}|\*{3,}|example|placeholder|your[_-]|"
    r"changeme|redacted|\[REDACTED\])"
)

# Each entry: (kind, compiled pattern). Patterns may define a named group
# ``prefix`` that redact() keeps (e.g. ``password=`` or ``Bearer ``) while
# replacing the remainder of the match with ``[REDACTED]``.
_PATTERNS = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
            r".*?(?:-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
    ),
    (
        "github_token",
        re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"
            r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
        ),
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "jwt",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
    ),
    (
        "database_uri",
        re.compile(
            r"\b(?:mongodb(?:\+srv)?|postgres(?:ql)?|mysql)://"
            r"[^\s/@:]+:[^\s/@]+@[^\s\"']+"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"(?P<prefix>\bBearer\s+)[A-Za-z0-9._\-]{16,}"),
    ),
    # Long hex / base64 value assigned to a credential-ish name. Checked
    # before the generic assignment pattern so it gets its own kind.
    (
        "long_secret_assignment",
        re.compile(
            r"(?P<prefix>(?i:\b\w*(?:key|secret|token|credential)\w*"
            r"\s*[:=]\s*['\"]))"
            r"(?:[A-Fa-f0-9]{32,}|[A-Za-z0-9+/]{40,}={0,2})"
            r"(?=['\"])"
        ),
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?P<prefix>(?i:\b(?:password|passwd|pwd|api[_-]?key|secret|"
            r"access[_-]?token|auth[_-]?token|client[_-]?secret|token)"
            r"\s*[:=]\s*))"
            r"(?!(?:['\"])?" + _PLACEHOLDER + r")"
            # Quoted literal, or unquoted value containing a digit (so a
            # plain variable reference like ``token = access_token`` or a
            # call like ``token = get_token()`` is not flagged).
            r"(?:['\"][^'\"\s]{4,}['\"]"
            r"|(?=[A-Za-z0-9_\-./+]*\d)[A-Za-z0-9_\-./+]{8,}(?![\w(]))"
        ),
    ),
]


def scan_text(text):
    """Return findings for credential-looking spans in ``text``.

    Each finding is ``{"kind": <str>}`` -- kind only, never the value.
    One finding is returned per match, in pattern order.
    """
    if not text:
        return []
    findings = []
    for kind, pattern in _PATTERNS:
        for _match in pattern.finditer(text):
            findings.append({"kind": kind})
    return findings


def redact(text):
    """Return ``text`` with credential-looking spans replaced by [REDACTED].

    A short non-secret prefix (assignment name, ``Bearer``) is preserved
    where the pattern defines one, so redacted text stays readable.
    """
    if not text:
        return text

    def _replace(match):
        prefix = match.groupdict().get("prefix") or ""
        return prefix + "[REDACTED]"

    result = text
    for _kind, pattern in _PATTERNS:
        result = pattern.sub(_replace, result)
    return result


def is_clean(text):
    """True when no credential-looking content is found in ``text``."""
    return not scan_text(text)
