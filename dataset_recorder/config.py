from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000
CHANNELS = 1
MIN_DURATION_SEC = 0.5
TARGET_HOURS_DEFAULT = 3.0
META_VERSION = 2
AGENT_MAX_RETRIES = 3
AGENT_TIMEOUT_SEC = 120
AGENT_REQUEST_SIZE = 12
AGENT_MAX_REQUEST_SIZE = 12
AGENT_MAX_BATCH_ROUNDS = 4
SENTENCE_BATCH_SIZE = 8
SENTENCE_QUEUE_REFILL_AT = 3
# Target spoken length for newly generated prompts.
SENTENCE_MIN_WORDS = 12
SENTENCE_MAX_WORDS = 24
SENTENCE_TARGET_SPOKEN_SEC = "8-15"
# Language mix: simple spoken Sinhala glue + English technical terms.
SENTENCE_MIN_SINHALA_WORDS = 8
SENTENCE_MAX_ENGLISH_WORDS = 14
SENTENCE_MIN_SINHALA_RATIO = 0.35
# Balance: friendly casual Sinhala-only sentences (no English, no tech) in each agent batch.
CASUAL_SINHALA_BATCH_RATIO = 0.30
CASUAL_SINHALA_MIN_SINHALA_WORDS = 10
# Spoken colloquial Sinhala (day-to-day talk), not formal written/literary style.
SPOKEN_SINHALA_STYLE_HINT = (
    "friendly day-to-day spoken Sinhala — mix casual Sinhala-only small talk with "
    "English technical terms + simple Sinhala glue, like a Sri Lankan dev actually talks"
)
FRIENDLY_CASUAL_SINHALA_HINT = (
    "friendly everyday spoken Sinhala only — greetings, lunch/tea break chat, traffic, "
    "weather, weekend, family, feeling tired, light jokes with a teammate. "
    "NO English words. NO technical terms."
)
FRIENDLY_CASUAL_SINHALA_TOPICS = (
    "morning greeting and how you slept / how you are",
    "tea or coffee break — hungry, order lunch, bring food",
    "traffic and commute — late, bus crowded, road blocked",
    "weekend and rest — go home, visit parents, sleep in",
    "weather — rain, very hot, need umbrella",
    "light encouragement — almost done, let's finish and go home",
    "feeling tired or unwell spoken kindly — headache, need a short break",
    "family errands — mother called, go to market, pick someone up",
    "office small talk — meeting finished, wait five minutes, come sit",
)
# Formal/uncommon Sinhala — reject; use English tech words or simple spoken Sinhala instead.
UNCOMMON_SINHALA_WORDS = (
    "විශේෂාංග",
    "ප්‍රතිචාර",
    "ප්රතිචාර",
    "විසඳ",
    "නඩත්තු",
    "ක්‍රියාදාමය",
    "ක්රියාදාමය",
    "ව්‍යුහනය",
    "ව්යුහනය",
    "දත්ත සංචිත",
    "සංචිතය",
    "විමසුම",
    "පුරණය",
    "ඉකුත්",
    "සහායක",
    "දෝෂය",
    "පියවර",
    "ගැටලුව",
    "විස්තර",
    "පරීක්ෂා",
    "සකස් කර",
    "එකතු කර",
    "ව්‍යුහන",
    "ප්‍රතිඵල",
    "සංකලන",
    "අනුමත",
    "සංවර්ධන",
    "ක්ෂේත්‍ර",
    "සංයුක්ත",
    "ප්‍රකාශ",
    "සංක්‍රමණ",
    "අනුවාද",
    # Literary / formal words that break ASR — use English or simple spoken glue instead.
    "අනුක්ල",
    "අනුකූල",
    "සංචාර",
    "ගනුදෙනු",
    "සන්ක්‍රාන්ති",
    "යාවත්කාලීන",
    "නිවැරදන",
    "පිහිටුම",
    "පරිසරය",
    "සැකසුම්",
    "විමසන",
    "ගබඩාව",
    "දර්ශක",
    "කාර්ය සාධන",
    "අසමත්",
    "සක්‍රිය",
    "සක්‍රීය",
    "අනාථ",
    "සමුදාය",
    "සම්මත",
    "පරිශීලක",
    "ධාවනය",
    "අවස්ථාව",
    "විශ්ලේෂ",
    "සංයුක්ත",
    "ප්‍රමාණය",
    "ඉල්ලීම",
    "අවහිර",
    "සටහන්",
    "මන්දගාමී",
    "වගුරු",
    "පිටු ප්‍රමාණ",
    "ආපසු",
    "අවදානම",
)
# Bias CT2 live transcribe toward the spoken English-tech + Sinhala-glue style we train on.
CT2_INITIAL_PROMPT = (
    "උදේට හොඳින්ද බඩගිනි ද හරි නේ රස්තියා නිසා පරක්කු වුණා "
    "database එක bug එක deploy කරන්න commit එක test කරලා බලන්න "
    "API එක timeout වෙන නිසා query එක optimize කරමු"
)
# Simple spoken Sinhala the agent SHOULD use (glue words only).
SIMPLE_SINHALA_WORDS_HINT = (
    "එක, මේ, ඒ, නිසා, කරන්න, කරලා, දාන්න, බලන්න, හදන්න, ගන්න, වෙනවා, එනවා, "
    "ඕන, නේ, ටිකක්, කලින්, නම්, එහෙනම්, කියන්න, කරමු, අඩු, වැඩි, හරි, තමයි, එහෙම, "
    "ආවා, තියෙනවා, තියෙන්නේ, කියලා, බලමු, දෙන්න, යන්න, එක්ක"
)
DATASET_DOMAIN = "software_engineering"
AGENT_WORKSPACE_NAME = ".agent_workspace"
# Temp WAV chunks for Transcribe tab (live/record); deleted after each chunk is transcribed.
TRANSCRIBE_TEMP_DIR_NAME = ".transcribe_temp"

SWE_TOPIC_BUCKETS = [
    "debugging and fixing bugs in code",
    "writing and refactoring functions or classes",
    "API endpoints, HTTP requests, and backend logic",
    "database queries, migrations, and data models",
    "unit tests, integration tests, and test failures",
    "Git workflow: commit, branch, merge, pull request",
    "frontend UI components, React, CSS, and layout fixes",
    "DevOps: Docker, CI/CD, deployment, and environment variables",
    "reading logs, stack traces, and error messages aloud",
    "asking an AI coding assistant for help with a task",
    "code review comments and explaining implementation choices",
    "performance optimization and memory or CPU issues",
]

# Areas where the fine-tuned ASR model still fails — bias generation toward these.
WEAK_AREA_PRIORITY_RATIO = 0.75
SWE_WEAK_AREA_BUCKETS = [
    (
        "long Sinhala causal explanations with නිසා / වුණා / වෙනවා and a follow-up action "
        "(e.g. memory load නිසා database timeout, dependency conflict නිසා build broken)"
    ),
    (
        "conditional bug scenarios with නම් / කලින් "
        "(e.g. login flow regression ආවා නම් last commit revert කරන්න)"
    ),
    (
        "questions or commands to a coding assistant — step by step explain, debug, refactor help"
    ),
    (
        "architecture and refactoring narratives — monolith split, utility function split, "
        "single responsibility principle, maintain කරන්න අමාරු නිසා refactor"
    ),
    (
        "English tech terms spelled correctly (Redis, GraphQL, webhook, database, deploy) "
        "with simple spoken Sinhala glue — no formal Sinhala translations"
    ),
    (
        "API/network failure explanations — secret rotate without config update, "
        "orphan records cleanup, pagination for large query results"
    ),
    (
        "deployment and incident follow-up — hotfix merge before deployment window, "
        "action items assign, incident follow-up ticket close"
    ),
    (
        "casual day-to-day spoken Sinhala ONLY — how you actually talk at work, not book/news "
        "Sinhala. Short glue: කරලා, බලන්න, නිසා, ඕන, නේ, එහෙනම්, ටිකක්, හරි, ආවා, තියෙනවා"
    ),
    (
        "friendly non-technical Sinhala small talk — greetings, lunch, traffic, weather, "
        "weekend, family, feeling tired. ZERO English words, ZERO tech terms"
    ),
]


@dataclass(frozen=True)
class DatasetPaths:
    root: Path

    @property
    def clips(self) -> Path:
        return self.root / "clips"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"

    @property
    def dataset(self) -> Path:
        return self.root / "dataset.json"

    @property
    def seed_sentences(self) -> Path:
        return self.root / "seed_sentences.json"

    @property
    def current_sentence(self) -> Path:
        return self.root / "current_sentence.txt"

    @property
    def agent_workspace(self) -> Path:
        return self.root / AGENT_WORKSPACE_NAME

    @property
    def transcribe_temp(self) -> Path:
        return self.root / TRANSCRIBE_TEMP_DIR_NAME


def default_dataset_dir() -> Path:
    return Path("data")
