from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    AGENT_MAX_BATCH_ROUNDS,
    AGENT_MAX_REQUEST_SIZE,
    AGENT_MAX_RETRIES,
    AGENT_REQUEST_SIZE,
    AGENT_TIMEOUT_SEC,
    CASUAL_SINHALA_BATCH_RATIO,
    CASUAL_SINHALA_MIN_SINHALA_WORDS,
    FRIENDLY_CASUAL_SINHALA_HINT,
    FRIENDLY_CASUAL_SINHALA_TOPICS,
    SENTENCE_BATCH_SIZE,
    SENTENCE_MAX_WORDS,
    SENTENCE_MIN_WORDS,
    SENTENCE_MAX_ENGLISH_WORDS,
    SENTENCE_MIN_SINHALA_RATIO,
    SENTENCE_MIN_SINHALA_WORDS,
    SENTENCE_QUEUE_REFILL_AT,
    SENTENCE_TARGET_SPOKEN_SEC,
    SIMPLE_SINHALA_WORDS_HINT,
    SPOKEN_SINHALA_STYLE_HINT,
    SWE_TOPIC_BUCKETS,
    SWE_WEAK_AREA_BUCKETS,
    UNCOMMON_SINHALA_WORDS,
    WEAK_AREA_PRIORITY_RATIO,
    DatasetPaths,
)
from .generation_settings import GenerationSettings
from .hashing import sentence_hash
from .local_generator import generate_local_batch

if TYPE_CHECKING:
    from .state import DatasetState

_SINHALA_CHAR_RE = re.compile(r"[\u0D80-\u0DFF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def ensure_agent_workspace(paths: DatasetPaths) -> Path:
    workspace = paths.agent_workspace
    workspace.mkdir(parents=True, exist_ok=True)
    readme = workspace / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Sentence generation sandbox\n\n"
            "This folder is only a minimal workspace for Cursor agent text generation.\n"
            "There is no project code here to inspect.\n",
            encoding="utf-8",
        )
    return workspace


def _topic_hint(recorded_count: int) -> str:
    return SWE_TOPIC_BUCKETS[recorded_count % len(SWE_TOPIC_BUCKETS)]


def _weak_area_hint(recorded_count: int) -> str:
    return SWE_WEAK_AREA_BUCKETS[recorded_count % len(SWE_WEAK_AREA_BUCKETS)]


def _generation_focus(recorded_count: int) -> tuple[str, str]:
    """Return (focus_label, focus_detail) for the agent prompt."""
    use_weak_area = (recorded_count % 4) != 3  # ~75% weak-area focus
    if use_weak_area:
        return "weak_area", _weak_area_hint(recorded_count)
    return "general_topic", _topic_hint(recorded_count)


def _sentence_word_count(text: str) -> int:
    return len(text.split())


def _language_word_counts(text: str) -> tuple[int, int]:
    sinhala_words = 0
    english_words = 0
    for token in text.split():
        if _SINHALA_CHAR_RE.search(token):
            sinhala_words += 1
        elif re.search(r"[A-Za-z]", token):
            english_words += 1
    return sinhala_words, english_words


def _has_uncommon_sinhala(text: str) -> bool:
    return any(word in text for word in UNCOMMON_SINHALA_WORDS)


def _has_latin_letters(text: str) -> bool:
    return bool(_LATIN_LETTER_RE.search(text))


def _casual_sinhala_balance_ok(sinhala: str) -> bool:
    if _has_uncommon_sinhala(sinhala):
        return False
    if _has_latin_letters(sinhala):
        return False
    sinhala_words, english_words = _language_word_counts(sinhala)
    if english_words > 0:
        return False
    return sinhala_words >= CASUAL_SINHALA_MIN_SINHALA_WORDS


def _sinhala_balance_ok(sinhala: str) -> bool:
    if _has_uncommon_sinhala(sinhala):
        return False
    sinhala_words, english_words = _language_word_counts(sinhala)
    content_words = sinhala_words + english_words
    if content_words == 0:
        return False
    if sinhala_words < SENTENCE_MIN_SINHALA_WORDS:
        return False
    if english_words > SENTENCE_MAX_ENGLISH_WORDS:
        return False
    return (sinhala_words / content_words) >= SENTENCE_MIN_SINHALA_RATIO


def _sentence_style_ok(sinhala: str) -> bool:
    return _sinhala_balance_ok(sinhala) or _casual_sinhala_balance_ok(sinhala)


def _is_acceptable_sentence(sinhala: str, settings: GenerationSettings) -> bool:
    count = _sentence_word_count(sinhala)
    if not settings.min_words <= count <= settings.max_words:
        return False
    return _sentence_style_ok(sinhala)


def _casual_count_for_batch(batch_size: int) -> int:
    return max(1, round(batch_size * CASUAL_SINHALA_BATCH_RATIO))


def _friendly_topics_hint() -> str:
    return "; ".join(FRIENDLY_CASUAL_SINHALA_TOPICS[:6])


def _build_fast_agent_prompt(
    batch_size: int,
    focus_label: str,
    focus_detail: str,
    settings: GenerationSettings,
    *,
    balance_retry: bool = False,
) -> str:
    casual_count = _casual_count_for_batch(batch_size)
    swe_count = max(1, batch_size - casual_count)
    balance_block = f"""
LANGUAGE BALANCE (required — every batch):
- Exactly {casual_count} sentences: FRIENDLY CASUAL SINHALA ONLY — {FRIENDLY_CASUAL_SINHALA_HINT}
  Topics: {_friendly_topics_hint()}
  Use simple spoken words only: {SIMPLE_SINHALA_WORDS_HINT}
  NO English letters at all. NO tech words (no API, bug, code, server, deploy, database, etc.).
  GOOD: "උදේට රස්තියා නිසා ටිකක් පරක්කු වුණා, හරි නේ එහෙම වෙනවා නේ"
  GOOD: "බඩගිනි ද? එහෙනම් කෑම ටිකක් ගෙන එමු, මමත් එනවා"
  GOOD: "වැස්ස නිසා එළියට යන්න අමාරු, ටිකක් ඉඳලා බලමු"
  BAD: "database එකේ bug එක fix කරන්න" (this is SWE style, not casual)
  BAD: "පරිශීලක ප්‍රතිචාර කාලය අඩු කරන්න" (formal book Sinhala)
- Exactly {swe_count} sentences: SWE style — English tech terms + simple spoken Sinhala glue.
"""
    weak_area_block = ""
    if focus_label == "weak_area":
        weak_area_block = f"""
PRIORITY — model weak spots (at least {int(WEAK_AREA_PRIORITY_RATIO * 100)}% of this batch):
Generate sentences that train these failing patterns from our ASR validation:
1. Long Sinhala causal chains in spoken style: "... නිසා ... වෙනවා නේ, මේ ... කරමු"
2. Conditionals spoken casually: "... ආවා නම් ... revert කරලා බලන්න"
3. Coding-assistant requests the way you'd actually ask: "assistant එකට කියන්න මේ bug එක step by step explain කරන්න"
4. Refactor talk aloud: "maintain කරන්න අමාරු නිසා ... refactor කරමු"
5. Use English for tech terms (Redis, webhook, deploy); simple Sinhala only for glue words
6. Incident/deployment follow-ups: hotfix merge, action items, deployment window — in English + spoken Sinhala

Primary weak-area focus for this batch: {focus_detail}
"""
    else:
        weak_area_block = f"""
Include 2-3 sentences from the weak areas above even though general topic is: {focus_detail}
"""

    balance_retry_block = ""
    if balance_retry:
        balance_retry_block = f"""
URGENT — previous batch was REJECTED.
- Include {casual_count} friendly casual Sinhala-only sentences (zero English, zero tech).
- Include {swe_count} SWE sentences: English for tech + simple spoken Sinhala glue.
- Use SIMPLE spoken Sinhala ONLY for glue: {SIMPLE_SINHALA_WORDS_HINT}
- Do NOT use formal/uncommon Sinhala: විශේෂාංග, දත්ත සංචිතය, ක්‍රියාදාමය, දෝෂය, පරීක්ෂා, ගැටලුව, විස්තර, නඩත්තු.
- BAD casual: "traffic jam නිසා late" (has English)
- GOOD casual: "රස්තියා නිසා ටිකක් පරක්කු වුණා, හරි නේ"
- BAD SWE: "දත්ත සංචිතයේ විමසුම ප්‍රතිචාර කාලය අඩු කරන්න"
- GOOD SWE: "database එකේ query එක optimize කරලා response time එක ටිකක් අඩු කරන්න"
"""

    return f"""Generate exactly {batch_size} sentence pairs for a Sinhala software-engineering voice dataset.

CRITICAL RULES:
- Do NOT use tools, files, shell, or web search.
- Do NOT browse the workspace or read project files.
- Do NOT write files.
- Do NOT use markdown, tables, bullet lists, code fences, or explanations.
- Reply with ONLY a raw JSON array. Your first character must be [ and your last character must be ].
- Generate at most {batch_size} items — keep the response compact.
{balance_block}
{balance_retry_block}
Each pair is a developer speaking aloud — {SPOKEN_SINHALA_STYLE_HINT}.

HOW TO MIX LANGUAGES (for the {swe_count} SWE sentences only):
1. TECHNICAL WORDS → ENGLISH (required): API, bug, database, server, deploy, commit, branch, test, error, config, function, class, Docker, Redis, merge, pull request, build, release, query, cache, timeout, log, endpoint, middleware, pipeline, webhook, feature flag, hotfix, rollback, staging, production, memory, rows, login, regression, refactor, optimize, paginate, etc.
2. EVERYDAY GLUE → SIMPLE SPOKEN SINHALA only: {SIMPLE_SINHALA_WORDS_HINT}
3. Pattern: [English tech term] + එක + [simple Sinhala] + [English tech] + එක + [simple Sinhala verb]
   Example: "database එකේ query එක optimize කරලා response time එක අඩු කරන්න"
4. NEVER translate tech concepts into formal/uncommon Sinhala.

FORBIDDEN — do NOT use these formal/uncommon Sinhala words:
විශේෂාංග, දත්ත, සංචිතය, දත්ත සංචිතය, විමසුම, ප්‍රතිචාර, දෝෂය, ගැටලුව, ක්‍රියාදාමය, ව්‍යුහනය, නඩත්තු, පරීක්ෂා, විස්තර, පියවර, සහායක, පුරණය, ඉකුත්, විසඳමු
Instead use English: feature, database, query, response, bug/error, issue, function, refactor, maintain, check/test, explain, step, assistant, load, timeout, fix

SPOKEN TONE (critical — formal Sinhala fails our ASR model):
- Talk like a teammate at standup, NOT like a news article or official document.
- OK: "...නේ", "...කියලා", "...එහෙනම්", "ටිකක්", "හරි", "කරලා", "බලන්න", "දාන්න"
- Use "එක" after English nouns: "bug එක", "API එක", "commit එක"
- NEVER use literary Sinhala for tech ideas — say "database", "deploy", "test", "error" in English.
- BAD formal style (do NOT generate): "පැරණි API අනුවාදය භාවිතා කරන ගනුදෙනුකරුවන්ට අනුකූලතා දෝෂ"
- GOOD casual style: "old API version use කරන customers ටිකට compatibility issue එකක් තියෙනවා, versioning එක add කරලා migration window එක දාන්න"

BAD vs GOOD:
- BAD: "නව විශේෂාංග එකතු කිරීමට පෙර ක්‍රියාදාමය නැවත ව්‍යුහනය කරමු"
- GOOD: "new features දාන්න කලින් මේ function එක refactor කරමු"
- BAD: "දත්ත සංචිතයේ කාලය ඉකුත් වීම් නිසා විමසුම පිටු වෙන් කරමු"
- GOOD: "database එක timeout වෙන නිසා මේ query එක paginate කරලා බලමු"
- BAD: "කේත සහායකයාට දෝෂය පියවරෙන් විස්තර කරන්න"
- GOOD: "coding assistant එකට කියන්න මේ bug එක step by step explain කරන්න කියලා"

Length: {settings.target_spoken_sec} seconds when spoken ({settings.min_words}-{settings.max_words} words).
Use compound sentences with TWO actions joined by "කරලා" where natural.
{weak_area_block}
Example output (mixed batch — casual Sinhala + SWE):
[
  {{"sinhala":"උදේට රස්තියා නිසා ටිකක් පරක්කු වුණා, හරි නේ එහෙම වෙනවා නේ","english":"I was a bit late this morning because of traffic, yeah it happens"}},
  {{"sinhala":"බඩගිනි ද? එහෙනම් කෑම ටිකක් ගෙන එමු, මමත් එනවා","english":"Are you hungry? Then let's bring some food, I'm coming too"}},
  {{"sinhala":"වැස්ස නිසා එළියට යන්න අමාරු, ටිකක් ඉඳලා බලමු හරි","english":"Hard to go outside because of rain, let's wait a bit and see"}},
  {{"sinhala":"production database එකට rows සියල්ල load වෙන නිසා timeout එක එනවා, මේ query එක paginate කරලා බලමු","english":"All rows load into the production database so we get timeouts; let's paginate this query and check"}},
  {{"sinhala":"login flow එකේ regression එකක් ආවා නම් last commit එක revert කරලා බලන්න","english":"If there's a regression in the login flow, revert the last commit and check"}},
  {{"sinhala":"coding assistant එකට කියන්න මේ bug එක step by step explain කරන්න කියලා","english":"Tell the coding assistant to explain this bug step by step"}}
]

Generate {batch_size} new varied sentences now. JSON array only:"""


def _parse_agent_envelope(raw: str) -> str:
    """Extract assistant text from Cursor agent --output-format json output."""
    raw = raw.strip()
    if not raw:
        raise RuntimeError("Cursor agent returned empty output.")

    try:
        envelope = json.loads(raw)
    except json.JSONDecodeError:
        # Backward compatibility if an older/plain-text response is returned.
        return raw

    if not isinstance(envelope, dict):
        return raw

    if envelope.get("is_error"):
        message = envelope.get("result") or envelope.get("message") or "unknown error"
        raise RuntimeError(f"Cursor agent error: {message}")

    result = envelope.get("result")
    if result is None:
        raise RuntimeError(
            "Cursor agent JSON response did not include a result field. "
            f"Preview: {raw[:300]}"
        )

    if isinstance(result, str):
        return result.strip()
    if isinstance(result, (list, dict)):
        return json.dumps(result, ensure_ascii=False)

    return str(result).strip()


def _sinhala_char_count(text: str) -> int:
    return len(_SINHALA_CHAR_RE.findall(text))


def _normalize_sentence_pair(first: str, second: str) -> tuple[str, str]:
    """Ensure Sinhala transcript is first and English translation is second."""
    first = first.strip()
    second = second.strip()
    if not first or not second:
        return first, second

    first_sinhala = _sinhala_char_count(first)
    second_sinhala = _sinhala_char_count(second)

    if first_sinhala > 0 and second_sinhala == 0:
        return first, second
    if second_sinhala > 0 and first_sinhala == 0:
        return second, first
    if first_sinhala > 0 and second_sinhala > 0:
        if first_sinhala >= second_sinhala:
            return first, second
        return second, first
    return first, second


def _parse_markdown_table(text: str) -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []
    sinhala_col: int | None = None
    english_col: int | None = None

    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|") or line.count("|") < 2:
            continue
        if re.fullmatch(r"\|[\s\-:|]+\|?", line):
            continue

        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) < 2:
            continue

        lowered = [part.lower() for part in parts]
        if any("sinhala" in part for part in lowered) or any("english" in part for part in lowered):
            sinhala_col = next(
                (index for index, part in enumerate(lowered) if "sinhala" in part),
                None,
            )
            english_col = next(
                (index for index, part in enumerate(lowered) if "english" in part),
                None,
            )
            continue

        if parts[0].lower() in {"#", "sinhala"}:
            continue

        if (
            sinhala_col is not None
            and english_col is not None
            and len(parts) > max(sinhala_col, english_col)
        ):
            sinhala, english = _normalize_sentence_pair(
                parts[sinhala_col],
                parts[english_col],
            )
        elif len(parts) >= 3 and parts[0].isdigit():
            sinhala, english = _normalize_sentence_pair(parts[1], parts[2])
        elif len(parts) >= 2:
            sinhala, english = _normalize_sentence_pair(parts[0], parts[1])
        else:
            continue

        if sinhala.lower() in {"sinhala", "#"} or english.lower() == "english":
            continue
        if sinhala and english:
            results.append((sinhala, english))
    return results


def _detect_response_format(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("[") or stripped.startswith("{"):
        return "json"
    if "|" in stripped and any(
        marker in stripped.lower() for marker in ("| sinhala", "| #", "|---")
    ):
        return "markdown_table"
    if _looks_like_non_json_response(stripped):
        return "conversational"
    return "unknown"


def _repair_json_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r",\s*]", "]", text)
    text = re.sub(r",\s*}", "}", text)
    return text


def _looks_like_non_json_response(text: str) -> bool:
    stripped = text.strip()
    if "[" in stripped or "{" in stripped:
        return False
    lowered = stripped.lower()
    refusal_phrases = (
        "what would you like",
        "how can i help",
        "share your question",
        "what do you want",
        "i'll answer from general knowledge",
    )
    return any(phrase in lowered for phrase in refusal_phrases)


def _strip_markdown_fences(text: str) -> str:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text


def _extract_balanced_json_array(text: str) -> str | None:
    start = text.find("[")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False

    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    return None


def _preprocess_agent_text(text: str) -> str:
    text = _strip_markdown_fences(text.strip())
    if not text.startswith("[") and not text.startswith("{"):
        array_text = _extract_balanced_json_array(text)
        if array_text:
            return array_text
        bracket = text.find("[")
        if bracket >= 0:
            return text[bracket:]
    return text


def _pairs_from_parsed_list(parsed: list) -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        sinhala, english = _normalize_sentence_pair(
            str(item.get("sinhala", "")).strip(),
            str(item.get("english", "")).strip(),
        )
        if sinhala and english:
            results.append((sinhala, english))
    return results


def _filter_sentence_pairs(
    pairs: list[tuple[str, str]],
    settings: GenerationSettings,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    accepted: list[tuple[str, str]] = []
    stats = {
        "too_short": 0,
        "too_long": 0,
        "balance": 0,
        "formal_sinhala": 0,
        "casual_english": 0,
    }
    for sinhala, english in pairs:
        count = _sentence_word_count(sinhala)
        if count < settings.min_words:
            stats["too_short"] += 1
            continue
        if count > settings.max_words:
            stats["too_long"] += 1
            continue
        if _has_uncommon_sinhala(sinhala):
            stats["formal_sinhala"] += 1
            continue
        if _sentence_style_ok(sinhala):
            accepted.append((sinhala, english))
            continue
        if _has_latin_letters(sinhala):
            stats["casual_english"] += 1
        else:
            stats["balance"] += 1
    return accepted, stats


def _items_from_parsed_list(
    parsed: list,
    settings: GenerationSettings,
) -> list[tuple[str, str]]:
    accepted, _stats = _filter_sentence_pairs(_pairs_from_parsed_list(parsed), settings)
    return accepted


def _extract_json_object(text: str) -> dict[str, str]:
    text = _strip_markdown_fences(text.strip())
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "sinhala" in data and "english" in data:
            return data
    except json.JSONDecodeError:
        pass

    for match in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "sinhala" in data and "english" in data:
            return data

    raise ValueError("Could not parse sentence JSON from agent output.")


def _parse_sentence_batch(
    text: str,
    settings: GenerationSettings,
) -> list[tuple[str, str]]:
    raw_pairs: list[tuple[str, str]] = []

    if _looks_like_non_json_response(text) and "[" not in text and "sinhala" not in text.lower():
        raise ValueError(
            "Agent returned a conversational reply instead of JSON. "
            f"Preview: {text[:200].replace(chr(10), ' ')}"
        )

    text = _preprocess_agent_text(text)

    def _collect_from_parsed(parsed: object) -> None:
        nonlocal raw_pairs
        if isinstance(parsed, list):
            raw_pairs.extend(_pairs_from_parsed_list(parsed))
        elif isinstance(parsed, dict):
            if "sinhala" in parsed and "english" in parsed:
                sinhala, english = _normalize_sentence_pair(
                    str(parsed["sinhala"]).strip(),
                    str(parsed["english"]).strip(),
                )
                if sinhala and english:
                    raw_pairs.append((sinhala, english))
            for key in ("sentences", "items", "data", "result", "content"):
                value = parsed.get(key)
                if isinstance(value, list):
                    raw_pairs.extend(_pairs_from_parsed_list(value))
                elif isinstance(value, str):
                    try:
                        nested = json.loads(value)
                        _collect_from_parsed(nested)
                    except json.JSONDecodeError:
                        pass

    try:
        _collect_from_parsed(json.loads(text))
    except json.JSONDecodeError:
        pass

    if not raw_pairs:
        array_text = _extract_balanced_json_array(text)
        if array_text:
            for candidate in (array_text, _repair_json_text(array_text)):
                try:
                    _collect_from_parsed(json.loads(candidate))
                    if raw_pairs:
                        break
                except json.JSONDecodeError:
                    continue

    if not raw_pairs:
        object_matches = re.findall(
            r'\{[^{}]*"sinhala"\s*:\s*"[^"]*"[^{}]*"english"\s*:\s*"[^"]*"[^{}]*\}',
            text,
            flags=re.DOTALL,
        )
        if object_matches:
            try:
                _collect_from_parsed(json.loads("[" + ",".join(object_matches) + "]"))
            except json.JSONDecodeError:
                pass

    if not raw_pairs:
        markdown_results = _parse_markdown_table(text)
        raw_pairs.extend(markdown_results)

    if not raw_pairs:
        try:
            single = _extract_json_object(text)
            sinhala, english = _normalize_sentence_pair(
                str(single["sinhala"]).strip(),
                str(single["english"]).strip(),
            )
            if sinhala and english:
                raw_pairs.append((sinhala, english))
        except ValueError:
            pass

    if not raw_pairs:
        response_format = _detect_response_format(text)
        preview = text[:500].replace("\n", "\\n")
        raise ValueError(
            "Could not parse sentence batch from agent output. "
            f"Detected format: {response_format}. Preview: {preview}"
        )

    accepted, stats = _filter_sentence_pairs(raw_pairs, settings)
    if not accepted:
        raise ValueError(
            "Parsed "
            f"{len(raw_pairs)} sentences but none passed filters "
            f"(too_short={stats['too_short']}, too_long={stats['too_long']}, "
            f"sinhala_balance={stats['balance']}, formal_sinhala={stats['formal_sinhala']}, "
            f"casual_had_english={stats['casual_english']}). "
            "Mix friendly casual Sinhala-only sentences (no English) with SWE English-tech "
            "+ simple spoken Sinhala glue; avoid formal Sinhala."
        )
    return accepted


def _save_agent_debug(
    workspace: Path,
    raw: str,
    extracted: str,
    error: str = "",
    response_format: str = "",
) -> Path:
    debug_path = workspace / "last_agent_output.txt"
    debug_path.write_text(
        f"ERROR: {error}\n"
        f"DETECTED_FORMAT: {response_format or _detect_response_format(extracted)}\n\n"
        f"--- RAW ENVELOPE ---\n{raw}\n\n"
        f"--- EXTRACTED RESULT ---\n{extracted}\n",
        encoding="utf-8",
    )
    return debug_path


def _run_cursor_agent(prompt: str, workspace: Path) -> tuple[str, str]:
    agent_cmd = shutil.which("agent")
    if not agent_cmd:
        raise RuntimeError(
            "Cursor agent CLI not found. Install Cursor and ensure `agent` is on PATH."
        )

    cmd = [
        agent_cmd,
        "-p",
        "--output-format",
        "json",
        "--mode",
        "ask",
        "--trust",
        "--workspace",
        str(workspace.resolve()),
        prompt,
    ]

    print("Requesting random sentence batch from Cursor agent...", flush=True)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        cwd=str(workspace.resolve()),
        timeout=AGENT_TIMEOUT_SEC,
    )

    output = (result.stdout or "").strip()
    if not output and result.stderr:
        output = result.stderr.strip()

    if output:
        extracted = _parse_agent_envelope(output)
        return output, extracted

    raise RuntimeError(
        f"Cursor agent returned empty output: "
        f"{result.stderr.strip() or f'exit code {result.returncode}'}"
    )


def _dedupe_batch(
    batch: list[tuple[str, str]],
    used_hashes: set[str],
) -> tuple[list[tuple[str, str, str]], int]:
    """Keep unique items only. Returns (kept, duplicate_count)."""
    results: list[tuple[str, str, str]] = []
    seen = set(used_hashes)
    duplicates = 0

    for sinhala, english in batch:
        digest = sentence_hash(sinhala)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        results.append((sinhala, english, digest))

    return results, duplicates


def _generate_with_cursor_agent(
    paths: DatasetPaths,
    used_hashes: set[str],
    batch_size: int,
    recorded_count: int,
    settings: GenerationSettings,
) -> list[tuple[str, str, str]]:
    workspace = ensure_agent_workspace(paths)
    collected: list[tuple[str, str, str]] = []
    seen = set(used_hashes)
    last_error: Exception | None = None
    last_envelope = ""
    last_extracted = ""

    for round_index in range(AGENT_MAX_BATCH_ROUNDS):
        if len(collected) >= batch_size:
            break

        focus_label, focus_detail = _generation_focus(recorded_count + round_index)
        request_size = min(
            max(settings.agent_request_size, batch_size - len(collected) + 4),
            AGENT_MAX_REQUEST_SIZE,
        )
        balance_retry = False

        for attempt in range(AGENT_MAX_RETRIES):
            prompt = _build_fast_agent_prompt(
                request_size,
                focus_label,
                focus_detail,
                settings,
                balance_retry=balance_retry,
            )
            try:
                envelope, extracted = _run_cursor_agent(prompt, workspace)
                last_envelope = envelope
                last_extracted = extracted
                parsed = _parse_sentence_batch(extracted, settings)
                _save_agent_debug(workspace, envelope, extracted)
                kept, dupes = _dedupe_batch(parsed, seen)

                print(
                    f"Agent batch: received {len(parsed)}, "
                    f"removed {dupes} duplicates, kept {len(kept)}.",
                    flush=True,
                )

                if kept:
                    collected.extend(kept)
                    for _, _, digest in kept:
                        seen.add(digest)

                if len(collected) >= batch_size:
                    return collected[:batch_size]

                balance_retry = False
                break
            except Exception as exc:  # noqa: BLE001 - retry parse/call
                last_error = exc
                balance_retry = (
                    "sinhala_balance" in str(exc).lower()
                    or "formal_sinhala" in str(exc).lower()
                    or "none passed filters" in str(exc).lower()
                )
                response_format = _detect_response_format(last_extracted)
                debug_path = _save_agent_debug(
                    workspace,
                    last_envelope,
                    last_extracted,
                    str(exc),
                    response_format,
                )
                print(
                    f"Agent attempt failed: {exc}\n"
                    f"  Detected format: {response_format}\n"
                    f"  Debug log: {debug_path.resolve()}",
                    file=sys.stderr,
                    flush=True,
                )

    if collected:
        return collected[:batch_size]

    if last_error:
        raise RuntimeError(f"Cursor agent failed: {last_error}")
    raise RuntimeError("Cursor agent returned only duplicate sentences.")


def _load_seed_sentences(paths: DatasetPaths) -> list[dict[str, str]]:
    seed_path = Path(__file__).resolve().parent / "seed_sentences.json"
    if seed_path.exists():
        return json.loads(seed_path.read_text(encoding="utf-8"))

    if paths.seed_sentences.exists():
        return json.loads(paths.seed_sentences.read_text(encoding="utf-8"))

    return []


def _pick_seed_sentences(
    seeds: list[dict[str, str]],
    used_hashes: set[str],
    count: int,
    settings: GenerationSettings,
) -> list[tuple[str, str, str]]:
    shuffled = list(seeds)
    random.shuffle(shuffled)
    long_seeds = [
        item
        for item in shuffled
        if _is_acceptable_sentence(item.get("sinhala", ""), settings)
    ]
    pool = long_seeds if len(long_seeds) >= count else shuffled

    picked: list[tuple[str, str, str]] = []
    for item in pool:
        sinhala = item.get("sinhala", "").strip()
        english = item.get("english", "").strip()
        if not sinhala or not english:
            continue
        if pool is long_seeds and not _is_acceptable_sentence(sinhala, settings):
            continue
        digest = sentence_hash(sinhala)
        if digest in used_hashes:
            continue
        picked.append((sinhala, english, digest))
        used_hashes.add(digest)
        if len(picked) >= count:
            break
    return picked


def generate_sentence_batch(
    paths: DatasetPaths,
    existing_sinhala: list[str],
    used_hashes: set[str],
    batch_size: int,
    recorded_count: int,
    settings: GenerationSettings,
    prefer_agent: bool = True,
) -> list[tuple[str, str, str]]:
    hash_set = set(used_hashes)

    # 1) Primary: Cursor agent
    if prefer_agent:
        try:
            agent_results = _generate_with_cursor_agent(
                paths=paths,
                used_hashes=hash_set,
                batch_size=batch_size,
                recorded_count=recorded_count,
                settings=settings,
            )
            if agent_results:
                return agent_results
        except Exception as exc:  # noqa: BLE001 - fall through to seeds
            print(
                f"Warning: Cursor agent failed ({exc}). Falling back to seed sentences.",
                file=sys.stderr,
                flush=True,
            )

    # 2) Fallback: bundled seed sentences
    seeds = _load_seed_sentences(paths)
    picked = _pick_seed_sentences(seeds, set(hash_set), batch_size, settings)
    if picked:
        print(f"Using {len(picked)} seed sentences.", flush=True)
        return picked

    # 3) Rare last resort: local template generator
    generated = generate_local_batch(
        set(hash_set),
        batch_size,
        seed=recorded_count,
        settings=settings,
    )
    if generated:
        print(
            f"Rare fallback: generated {len(generated)} local template sentences.",
            flush=True,
        )
        return generated

    raise RuntimeError("No new sentences available.")


def refill_sentence_queue(
    paths: DatasetPaths,
    state: DatasetState,
    prefer_agent: bool,
    batch_size: int | None = None,
    force: bool = False,
) -> int:
    settings = state.generation_settings
    if batch_size is None:
        batch_size = settings.agent_batch_size

    if not force and len(state.sentence_queue) >= SENTENCE_QUEUE_REFILL_AT:
        return 0

    needed = batch_size
    existing = state.all_known_sinhala_lines()
    used_hashes = set(state.used_sentence_hashes)
    used_hashes.update(item["sentence_hash"] for item in state.sentence_queue)

    source = "Cursor agent" if prefer_agent else "seed/local fallback"
    focus_label, focus_detail = _generation_focus(state.recorded_count)
    focus_note = (
        f"weak-area focus: {focus_detail[:80]}..."
        if focus_label == "weak_area" and len(focus_detail) > 80
        else f"focus: {focus_detail}"
    )
    print(
        f"Generating {needed} sentences ({source}) "
        f"[{focus_note}, ~{int(CASUAL_SINHALA_BATCH_RATIO * 100)}% casual Sinhala-only, "
        f"agent request {settings.agent_request_size}, "
        f"length {settings.min_words}-{settings.max_words} words]...",
        flush=True,
    )

    batch = generate_sentence_batch(
        paths=paths,
        existing_sinhala=existing,
        used_hashes=used_hashes,
        batch_size=needed,
        recorded_count=state.recorded_count,
        settings=settings,
        prefer_agent=prefer_agent,
    )

    added = 0
    for sinhala, english, digest in batch:
        sinhala, english = _normalize_sentence_pair(sinhala, english)
        digest = sentence_hash(sinhala)
        if digest in used_hashes:
            continue
        state.sentence_queue.append(
            {
                "sinhala": sinhala,
                "english": english,
                "sentence_hash": digest,
            }
        )
        used_hashes.add(digest)
        added += 1

    state.save(paths)
    if added:
        print(f"Queued {added} new sentences. Queue size: {len(state.sentence_queue)}.")
    return added


def pop_next_sentence(
    paths: DatasetPaths,
    state: DatasetState,
    prefer_agent: bool,
) -> tuple[str, str, str]:
    refill_sentence_queue(paths, state, prefer_agent)

    if not state.sentence_queue:
        raise RuntimeError("Sentence queue is empty and could not be refilled.")

    item = state.sentence_queue.pop(0)
    sinhala, english = _normalize_sentence_pair(item["sinhala"], item["english"])
    state.save(paths)
    return sinhala, english, item["sentence_hash"]
