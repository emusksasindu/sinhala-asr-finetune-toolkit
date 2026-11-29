from __future__ import annotations

import random
import re

from .config import SENTENCE_MAX_WORDS, SENTENCE_MIN_WORDS
from .generation_settings import GenerationSettings

ACTIONS = [
    ("fix", "fix"),
    ("debug", "debug"),
    ("refactor", "refactor"),
    ("update", "update"),
    ("optimize", "optimize"),
    ("test", "test"),
    ("deploy", "deploy"),
    ("review", "review"),
    ("merge", "merge"),
    ("restart", "restart"),
    ("validate", "validate"),
    ("document", "document"),
]

TARGETS = [
    ("function", "function"),
    ("API endpoint", "API endpoint"),
    ("unit test", "unit test"),
    ("integration test", "integration test"),
    ("Docker container", "Docker container"),
    ("Git branch", "Git branch"),
    ("database query", "database query"),
    ("React component", "React component"),
    ("middleware", "middleware"),
    ("config file", "config file"),
    ("deployment script", "deployment script"),
    ("error handler", "error handler"),
    ("cache layer", "cache layer"),
    ("background job", "background job"),
    ("SQL migration", "SQL migration"),
    ("webpack config", "webpack config"),
    ("CI pipeline", "CI pipeline"),
    ("request payload", "request payload"),
    ("log parser", "log parser"),
    ("auth module", "auth module"),
]

ISSUES = [
    ("bug", "bug"),
    ("500 error", "500 error"),
    ("memory leak", "memory leak"),
    ("type error", "type error"),
    ("null pointer issue", "null pointer issue"),
    ("CORS error", "CORS error"),
    ("timeout issue", "timeout issue"),
    ("race condition", "race condition"),
    ("dependency conflict", "dependency conflict"),
    ("lint error", "lint error"),
]

DETAILS = [
    ("error handling", "error handling"),
    ("retry logic", "retry logic"),
    ("bundle size", "bundle size"),
    ("response time", "response time"),
    ("test coverage", "test coverage"),
    ("naming convention", "naming convention"),
    ("import path", "import path"),
    ("port number", "port number"),
    ("API key", "API key"),
    ("rollback plan", "rollback plan"),
]

TEMPLATES: list[tuple[str, str]] = [
    ("{target} එක {action} කරන්න", "{action_en} the {target_en}"),
    ("{target} එකේ {issue} එක {action} කරන්න", "{action_en} the {issue_en} in the {target_en}"),
    (
        "{target} එක {action} කරලා {detail} එක improve කරන්න",
        "{action_en} the {target_en} and improve the {detail_en}",
    ),
    (
        "{target} එක update කරලා {detail} එක verify කරන්න",
        "Update the {target_en} and verify the {detail_en}",
    ),
    (
        "{issue} එක නිසා {target} එක fail වෙනවා, {action} කරන්න",
        "The {target_en} fails because of the {issue_en}, please {action_en} it",
    ),
    (
        "මේ {target} එකට {detail} add කරන්න",
        "Add {detail_en} to this {target_en}",
    ),
    (
        "local environment එකේ {target} එක run කරලා {issue} check කරන්න",
        "Run the {target_en} in the local environment and check the {issue_en}",
    ),
    (
        "staging server එකට {target} deploy කරන්න කලින් {detail} test කරන්න",
        "Test the {detail_en} before deploying the {target_en} to the staging server",
    ),
    (
        "pull request එකේ {target} review කරලා {detail} fix කරන්න",
        "Review the {target_en} in the pull request and fix the {detail_en}",
    ),
    (
        "staging server එකට deploy කරන්න කලින් integration test suite එක run කරලා regression issue එක check කරන්න",
        "Run the integration test suite and check for regression issues before deploying to the staging server",
    ),
    (
        "error log stream එක tail කරලා root cause එක identify කරන්න production incident එක resolve කරන්න",
        "Tail the error log stream, identify the root cause, and resolve the production incident",
    ),
    (
        "database migration script එක review කරලා rollback plan එක document කරන්න deploy කරන්න කලින්",
        "Review the database migration script and document the rollback plan before deploying",
    ),
    (
        "rows සියල්ල memory එකට load කරන නිසා production database එකේ timeouts වෙනවා, මේ query එක paginate කරමු",
        "Timeouts are happening on the production database because all rows are loaded into memory, so let's paginate this query",
    ),
    (
        "login flow එකේ regression එකක් ආවා නම් last commit එක revert කරන්න",
        "If there is a regression in the login flow, revert the last commit",
    ),
    (
        "coding assistant එකට කියන්න මේ bug එක step by step explain කරන්න",
        "Tell the coding assistant to explain this bug step by step",
    ),
    (
        "maintain කරන්න අමාරු නිසා new features add කරන්න කලින් මේ function එක refactor කරමු",
        "Because this function is hard to maintain, let's refactor it before adding new features",
    ),
    (
        "authentication module එකෙන් පටන් ගෙන මේ monolith එක smaller services වලට split කරමු කියලා හිතනවා",
        "I'm thinking we should start with the authentication module and split this monolith into smaller services",
    ),
    (
        "secret එක rotate වුණා config update කරන්නෙ නැති නිසා webhook signature verification fail වෙනවා",
        "Webhook signature verification is failing because the secret was rotated without updating the config",
    ),
    (
        "API rate limit එක handle කරන retry logic එක ලියන්න",
        "Write retry logic that handles the API rate limit",
    ),
    (
        "HTTP header එක missing නිසා CORS error එක එනවා",
        "A CORS error appears because an HTTP header is missing",
    ),
    (
        "utility function එක split කරලා smaller functions කිහිපයක් බවට refactor කරන්න",
        "Split the utility function and refactor it into several smaller functions",
    ),
    (
        "deployment window එක වහන්න කලින් මේ hotfix එක release branch එකට merge කරන්න ඕන",
        "We need to merge this hotfix into the release branch before the deployment window closes",
    ),
]


def _fill(template_si: str, template_en: str, rng: random.Random) -> tuple[str, str]:
    action, action_en = rng.choice(ACTIONS)
    target, target_en = rng.choice(TARGETS)
    issue, issue_en = rng.choice(ISSUES)
    detail, detail_en = rng.choice(DETAILS)

    mapping = {
        "action": action,
        "action_en": action_en,
        "target": target,
        "target_en": target_en,
        "issue": issue,
        "issue_en": issue_en,
        "detail": detail,
        "detail_en": detail_en,
    }

    sinhala = template_si.format(**mapping)
    english = template_en.format(**mapping)
    return sinhala, english


def generate_local_batch(
    used_hashes: set[str],
    count: int,
    seed: int | None = None,
    settings: GenerationSettings | None = None,
) -> list[tuple[str, str, str]]:
    from .hashing import sentence_hash

    active = settings or GenerationSettings()

    rng = random.Random(seed)
    results: list[tuple[str, str, str]] = []
    attempts = 0
    max_attempts = count * 200

    while len(results) < count and attempts < max_attempts:
        attempts += 1
        template_si, template_en = rng.choice(TEMPLATES)
        sinhala, english = _fill(template_si, template_en, rng)
        sinhala = re.sub(r"\s+", " ", sinhala).strip()
        english = re.sub(r"\s+", " ", english).strip()
        word_count = len(sinhala.split())
        if word_count < active.min_words or word_count > active.max_words:
            continue
        digest = sentence_hash(sinhala)
        if digest in used_hashes:
            continue
        used_hashes.add(digest)
        results.append((sinhala, english, digest))

    return results
