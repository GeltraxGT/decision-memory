import unittest

from decisions import secrets

# Fake credential-shaped strings, assembled so this file itself does not
# contain literal credential patterns for repo secret scanners to flag.
FAKE_GITHUB = "ghp_" + "A" * 36
FAKE_PAT = "github_pat_" + "B" * 30
FAKE_AWS = "AKIA" + "1" * 16
FAKE_JWT = "eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12
FAKE_BEARER = "Bearer " + "a1" * 12
FAKE_DB_URI = "postgres" + "://user:fake-password@db.example.com/app"
FAKE_MONGO_URI = "mongodb+srv" + "://user:fake-password@cluster.example.net/db"
FAKE_PRIVATE_KEY = (
    "-----BEGIN " + "PRIVATE KEY-----\n"
    + "ZmFrZWtleW1hdGVyaWFs\n"
    + "-----END " + "PRIVATE KEY-----"
)
FAKE_PASSWORD_ASSIGN = "pass" + 'word = "hunter2secret"'
FAKE_API_KEY_ASSIGN = "api_" + "key: 'sk-fake1234567890'"
FAKE_LONG_HEX_ASSIGN = "signing_" + 'secret = "' + "ab12" * 16 + '"'


class ScanTest(unittest.TestCase):
    def kinds(self, text):
        return [finding["kind"] for finding in secrets.scan_text(text)]

    def test_github_tokens(self):
        self.assertIn("github_token", self.kinds("token: " + FAKE_GITHUB))
        self.assertIn("github_token", self.kinds(FAKE_PAT))

    def test_aws_key(self):
        self.assertIn("aws_access_key", self.kinds("key " + FAKE_AWS))

    def test_jwt(self):
        self.assertIn("jwt", self.kinds("auth " + FAKE_JWT))

    def test_private_key_block(self):
        self.assertIn("private_key", self.kinds(FAKE_PRIVATE_KEY))

    def test_database_uris(self):
        self.assertIn("database_uri", self.kinds(FAKE_DB_URI))
        self.assertIn("database_uri", self.kinds(FAKE_MONGO_URI))

    def test_bearer_token(self):
        self.assertIn("bearer_token", self.kinds(FAKE_BEARER))

    def test_credential_assignments(self):
        self.assertIn("credential_assignment",
                      self.kinds(FAKE_PASSWORD_ASSIGN))
        self.assertIn("credential_assignment",
                      self.kinds(FAKE_API_KEY_ASSIGN))

    def test_long_secret_assignment(self):
        self.assertIn("long_secret_assignment",
                      self.kinds(FAKE_LONG_HEX_ASSIGN))

    def test_findings_never_contain_values(self):
        text = " ".join([FAKE_GITHUB, FAKE_AWS, FAKE_JWT, FAKE_DB_URI])
        findings = secrets.scan_text(text)
        self.assertTrue(findings)
        for value in (FAKE_GITHUB, FAKE_AWS, FAKE_JWT, "fake-password"):
            self.assertNotIn(value, repr(findings))

    def test_empty_text_is_clean(self):
        self.assertEqual(secrets.scan_text(""), [])
        self.assertTrue(secrets.is_clean(""))
        self.assertTrue(secrets.is_clean(None))


class RedactTest(unittest.TestCase):
    def test_redact_removes_values(self):
        text = "use %s and %s here" % (FAKE_GITHUB, FAKE_DB_URI)
        redacted = secrets.redact(text)
        self.assertNotIn(FAKE_GITHUB, redacted)
        self.assertNotIn("fake-password", redacted)
        self.assertIn("[REDACTED]", redacted)
        self.assertTrue(secrets.is_clean(redacted))

    def test_redact_keeps_assignment_name(self):
        redacted = secrets.redact(FAKE_PASSWORD_ASSIGN)
        self.assertTrue(redacted.startswith("password = "))
        self.assertIn("[REDACTED]", redacted)
        self.assertNotIn("hunter2secret", redacted)

    def test_redact_private_key_block(self):
        redacted = secrets.redact("before\n" + FAKE_PRIVATE_KEY + "\nafter")
        self.assertNotIn("ZmFrZWtleW1hdGVyaWFs", redacted)
        self.assertIn("before", redacted)
        self.assertIn("after", redacted)

    def test_redact_clean_text_unchanged(self):
        text = "We decided to keep the design simple and honest."
        self.assertEqual(secrets.redact(text), text)


class FalsePositiveTest(unittest.TestCase):
    def test_ordinary_prose_is_clean(self):
        prose = (
            "The secret to a good design is restraint. We must never "
            "expose a password in logs, and the token budget stays small. "
            "Password hashing uses a slow KDF with a per-user salt."
        )
        self.assertTrue(secrets.is_clean(prose), secrets.scan_text(prose))

    def test_code_references_are_clean(self):
        code = "\n".join([
            "token = access_token",
            "api_key = get_api_key()",
            "secret = os.environ['APP_SECRET']",
            "password = None",
            "token: str = field(default='')",
        ])
        self.assertTrue(secrets.is_clean(code), secrets.scan_text(code))

    def test_placeholders_are_clean(self):
        text = "Set api_key = 'your-api-key-here' in the example config."
        self.assertTrue(secrets.is_clean(text), secrets.scan_text(text))

    def test_git_sha_is_clean(self):
        text = "Fixed in commit " + "a1b2c3d4" * 5 + " on main."
        self.assertTrue(secrets.is_clean(text), secrets.scan_text(text))


if __name__ == "__main__":
    unittest.main()
