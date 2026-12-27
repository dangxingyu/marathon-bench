"""Production Causal Hygiene v3: Deep CSS/Nav/OCR Cleaner, Zlib Entropy, Gopher/FineWeb/C4 Gates & Quality Presets."""

from __future__ import annotations

import html as html_lib
import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .quality_scorer import CausalQualityClassifier, score_educational_quality
from .schema import Document, Domain
from .temporal import year_end_epoch


@dataclass(frozen=True)
class QualityPreset:
    name: str
    min_chars: int
    min_words: int
    min_alpha_ratio: float
    max_dup_line_ratio: float
    max_symbol_ratio: float
    max_dup_5gram_ratio: float
    min_quality_score: float
    min_edu_score: float
    require_english: bool


QUALITY_PRESETS: dict[str, QualityPreset] = {
    "standard": QualityPreset(
        name="standard",
        min_chars=40,
        min_words=8,
        min_alpha_ratio=0.50,
        max_dup_line_ratio=0.55,
        max_symbol_ratio=0.25,
        max_dup_5gram_ratio=0.35,
        min_quality_score=0.0,
        min_edu_score=0.0,
        require_english=False,
    ),
    "high": QualityPreset(
        name="high",
        min_chars=200,
        min_words=35,
        min_alpha_ratio=0.62,
        max_dup_line_ratio=0.35,
        max_symbol_ratio=0.16,
        max_dup_5gram_ratio=0.25,
        min_quality_score=0.58,
        min_edu_score=0.35,
        require_english=True,
    ),
    "strict": QualityPreset(
        name="strict",
        min_chars=400,
        min_words=70,
        min_alpha_ratio=0.70,
        max_dup_line_ratio=0.25,
        max_symbol_ratio=0.12,
        max_dup_5gram_ratio=0.18,
        min_quality_score=0.70,
        min_edu_score=0.50,
        require_english=True,
    ),
}

# Retroactive metadata stamps (copyright ranges like `© 1995-2024`, numeric dates like `Updated 03/15/2024`).
# Genuine historical forecasts ("by 2025 global energy demand...") are intentionally preserved!
_RETROACTIVE_SPAN_RE = re.compile(
    r"(?:©|\(c\)|copyright|updated|last\s+modified|last\s+edited|edited|retrieved|archived|accessed|published\s+online)"
    r"[^\n]{0,42}",
    re.IGNORECASE,
)
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")

# High-precision historical anachronisms (tightened to avoid false positives like pre-2004 college "facebook" directories)
_ANACHRONISM_TERMS: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"\bworld\s+wide\s+web\b", re.IGNORECASE), 1989, "world-wide-web"),
    (re.compile(r"\bnetscape\s+navigator\b", re.IGNORECASE), 1994, "netscape"),
    (re.compile(r"\bgoogle\s+search\b|\bgoogle\.com\b", re.IGNORECASE), 1997, "google"),
    (re.compile(r"\bwikipedia\b", re.IGNORECASE), 2001, "wikipedia"),
    (re.compile(r"\bseptember\s+11\s+attacks\b|\b9/11\s+attacks\b", re.IGNORECASE), 2001, "9/11"),
    (re.compile(r"\bfacebook\.com\b|\bfollow\s+us\s+on\s+facebook\b|\bshare\s+on\s+facebook\b", re.IGNORECASE), 2004, "facebook"),
    (re.compile(r"\byoutube\.com\b|\byoutube\b", re.IGNORECASE), 2005, "youtube"),
    (re.compile(r"\btwitter\.com\b|\btweeted\b|\bretweet\b", re.IGNORECASE), 2006, "twitter"),
    (re.compile(r"\biphone\b", re.IGNORECASE), 2007, "iphone"),
    (re.compile(r"\bgithub\.com\b|\bgithub\b", re.IGNORECASE), 2008, "github"),
    (re.compile(r"\bbitcoin\b|\bsatoshi\s+nakamoto\b", re.IGNORECASE), 2008, "bitcoin"),
    (re.compile(r"\binstagram\b", re.IGNORECASE), 2010, "instagram"),
    (re.compile(r"\bcrispr[\-\s]?cas9\b", re.IGNORECASE), 2012, "crispr-cas9"),
    (re.compile(r"\bethereum\b", re.IGNORECASE), 2013, "ethereum"),
    (re.compile(r"\bopenai\b", re.IGNORECASE), 2015, "openai"),
    (re.compile(r"\btiktok\b", re.IGNORECASE), 2016, "tiktok"),
    (re.compile(r"\bcovid[\-\s]?19\b|\bsars[\-\s]?cov[\-\s]?2\b", re.IGNORECASE), 2019, "covid-19"),
    (re.compile(r"\bchatgpt\b|\bgpt[\-\s]?4\b", re.IGNORECASE), 2022, "chatgpt/gpt-4"),
    (re.compile(r"\bclaude\s+3\b|\bdeepseek[\-\s]?r1\b", re.IGNORECASE), 2024, "2024-llm"),
]

# Future-year path inside an embedded URL (e.g. https://example.com/2024/05/... in a 1998 doc)
_URL_YEAR_RE = re.compile(r"https?://[^\s]{3,120}/(19[89]\d|20[0-2]\d)/(?:0[1-9]|1[0-2])/", re.IGNORECASE)

# Deep web / CSS / HTML / JS / nav / wiki / email residue scrubbers
DIRTY_ARTIFACT_RE = re.compile(
    r"(?:#[A-Za-z_][\w\-]*\s*\{[^}]*\}|<script\b|<style\b|javascript\s+is\s+disabled|accept\s+all\s+cookies)",
    re.IGNORECASE,
)


_INLINE_CSS_BLOCK_RE = re.compile(r"(?:^|\s)[#.@]?[A-Za-z_][A-Za-z0-9_\-:.#\s,>]{0,60}\{[^{}]{2,300}\}")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_LEFTOVER_HTML_TAG_RE = re.compile(r"</?(?:div|span|p|br|a|img|script|style|table|tr|td|th|ul|ol|li|h[1-6]|nav|footer|header|section|article|iframe|meta|link)\b[^>]{0,200}>", re.IGNORECASE)
_WIKI_CITE_BRACKET_RE = re.compile(r"\[\s*(?:\d{1,3}|citation\s+needed|edit|clarification\s+needed|verify\s+source)\s*\]", re.IGNORECASE)
_EMAIL_SIG_SPLIT_RE = re.compile(r"(?m)^(?:--\s*$|-----Original Message-----|Sent from my (?:iPhone|iPad|Android|BlackBerry))")

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:accept\s+all\s+cookies|we\s+use\s+cookies|cookie\s+policy|privacy\s+policy|"
    r"terms\s+of\s+(?:use|service)|skip\s+to\s+(?:main\s+)?content|jump\s+to\s+(?:navigation|search|content)|"
    r"sign\s+in|log\s+in|register|create\s+account|my\s+account|"
    r"subscribe\s+(?:now|today|to\s+our)|all\s+rights\s+reserved\.?|"
    r"share\s+(?:this|on\s+(?:facebook|twitter|linkedin|email))|follow\s+us\s+on|"
    r"wayback\s+machine|javascript\s+is\s+(?:disabled|required)|please\s+enable\s+javascript|"
    r"read\s+more\.{0,3}|click\s+here|related\s+(?:articles|posts|stories)|"
    r"leave\s+a\s+(?:comment|reply)|comments?\s*\(\d+\)|back\s+to\s+top|"
    r"\[edit\]|\[citation\s+needed\]|page\s+\d+\s+of\s+\d+|\-\s*\d+\s*\-|\d{1,4})$",
    re.IGNORECASE,
)
# Pipe / breadcrumb navigation bars (e.g. `Home | About | Contact | Privacy`, `My Account | Cart | Sign In`)
_NAV_BAR_LINE_RE = re.compile(r"^(?:[^|\n]{1,35}\|){2,}[^|\n]{0,35}$")
_BREADCRUMB_LINE_RE = re.compile(r"^(?:[^>»/\n]{1,30}[>»/]){2,}[^>»/\n]{1,35}$")
_CSS_OR_JS_LINE_RE = re.compile(
    r"^(?:[.#@][A-Za-z_][\w\-]*\s*\{|(?:var|let|const|function|window\.|document\.)\s+[A-Za-z_])"
)

# OCR & invisible-char repair patterns
_INVISIBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200f\ufeff\ufffd]")
_DEHYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "\u00a0": " "})

# PII redaction patterns
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}(?!\d)")

# Lightweight zero-dependency function-word language ID (catches non-English Latin-script docs like French/German/Spanish)
_LANG_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "of", "to", "in", "is", "for", "that", "with", "on",
        "was", "are", "as", "by", "this", "from", "at", "be", "or", "which",
        "a", "an", "it", "its", "have", "has", "had", "not", "but", "can", "will", "were", "been",
    }),
    "fr": frozenset({"le", "la", "les", "des", "une", "est", "dans", "pour", "que", "qui", "pas", "sur", "avec", "plus", "par", "sont", "mais", "nous", "vous", "lui"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "von", "den", "mit", "sich", "des", "auf", "für", "nicht", "ein", "eine", "als", "auch", "dem", "sind", "werden"}),
    "es": frozenset({"el", "la", "los", "las", "del", "que", "por", "para", "con", "una", "como", "más", "pero", "sus", "este", "está", "entre", "sobre", "también", "fue"}),
    "pt": frozenset({"que", "não", "uma", "para", "com", "por", "mais", "como", "dos", "das", "foi", "são", "pelo", "pela", "seu", "sua", "sobre", "também", "entre", "está"}),
    "it": frozenset({"che", "non", "per", "una", "con", "sono", "della", "delle", "degli", "nella", "anche", "come", "più", "dalla", "questo", "questa", "stato", "essere", "suo", "tra"}),
}
_TRACKING_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source", "yclid",
})
_WAYBACK_PREFIX_RE = re.compile(r"^https?://web\.archive\.org/web/\d+(?:[a-z_]+)?/", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ]+")
_BULLET_START_RE = re.compile(r"^(?:[•▪◦●▸►\*\-+]|\d{1,3}[.)])\s+")


@dataclass
class HygieneResult:
    passed: bool
    cleaned_text: str
    quality_score: float = 1.0
    edu_score: float = 1.0
    compression_ratio: float = 0.5
    detected_language: str = "en"
    reason: str | None = None


def canonicalize_url(url: str) -> str:
    """Normalize a URL for cross-source deduplication & leak-free train/eval grouping.

    Strips Wayback wrapper prefixes, scheme (`http`/`https`), `www.`, tracking query params,
    fragments, and trailing slashes.
    """
    if not url:
        return ""
    u = _WAYBACK_PREFIX_RE.sub("", url.strip())
    if "://" not in u and "." in u:
        u = "https://" + u
    try:
        parts = urlsplit(u)
    except Exception:
        return url.strip().lower()
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/") or "/"
    kept_q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if k.lower() not in _TRACKING_PARAMS]
    kept_q.sort()
    query = urlencode(kept_q)
    return urlunsplit(("", host, path, query, "")).lstrip("/")


def detect_language(text: str) -> tuple[str, float]:
    """Fast zero-dependency language detector over English + major European Latin scripts & CJK."""
    sample = text[:3000]
    if not sample:
        return "unknown", 0.0
    cjk = sum(1 for c in sample if "\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff" or "\uac00" <= c <= "\ud7af")
    if cjk / len(sample) > 0.20:
        return "cjk", round(cjk / len(sample), 3)

    words = [w.lower() for w in _WORD_RE.findall(sample)]
    if len(words) < 10:
        return "en", 0.5
    counts = Counter(words)
    total = len(words)
    scores: dict[str, float] = {}
    for lang, sw in _LANG_STOPWORDS.items():
        scores[lang] = sum(counts[w] for w in sw) / total

    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 0.03:
        return "other", round(best_score, 3)
    return best_lang, round(best_score, 3)


def extract_clean_title(text: str, fallback: str = "", max_len: int = 140) -> str:
    """Extract a clean human-readable title, never leaking CSS, JS, breadcrumbs, or nav-bar chrome."""
    for raw in text.splitlines()[:12]:
        line = _INLINE_CSS_BLOCK_RE.sub(" ", raw)
        line = _LEFTOVER_HTML_TAG_RE.sub(" ", line)
        line = _WIKI_CITE_BRACKET_RE.sub("", line)
        line = html_lib.unescape(line)
        line = " ".join(line.split()).strip(" |-•·>")
        if len(line) < 6:
            continue
        if (
            _BOILERPLATE_LINE_RE.match(line)
            or _NAV_BAR_LINE_RE.match(line)
            or _BREADCRUMB_LINE_RE.match(line)
            or _CSS_OR_JS_LINE_RE.match(line)
        ):
            continue
        if "{" in line and "}" in line:
            continue
        if sum(1 for c in line if c.isalpha()) / max(1, len(line)) < 0.45:
            continue
        return line[:max_len]
    return " ".join(fallback.split())[:max_len]


def normalize_and_clean(text: str, redact_pii: bool = False) -> str:
    """Deep v3 purifier: NFC, HTML/CSS/JS scrubbing, OCR de-hyphenation, nav/footer stripping & paragraph preservation."""
    text = unicodedata.normalize("NFC", text).translate(_LIGATURES)
    if "&" in text and ";" in text:
        text = html_lib.unescape(text)
    text = _INVISIBLE_RE.sub("", text)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _LEFTOVER_HTML_TAG_RE.sub(" ", text)
    text = _INLINE_CSS_BLOCK_RE.sub(" ", text)
    text = _WIKI_CITE_BRACKET_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _DEHYPHEN_RE.sub(r"\1\2", text)

    # Strip trailing email signatures (`-- \nSent from my...`) only if after substantial prose
    sig_m = _EMAIL_SIG_SPLIT_RE.search(text)
    if sig_m and sig_m.start() > max(150, int(len(text) * 0.55)):
        text = text[: sig_m.start()]

    # Preserve paragraph boundaries (`\n\n`) while stripping boilerplate/nav/CSS/JS lines
    paragraphs: list[str] = []
    cur_lines: list[str] = []
    for raw_line in text.split("\n"):
        s = " ".join(raw_line.split())
        if not s:
            if cur_lines:
                paragraphs.append("\n".join(cur_lines))
                cur_lines = []
            continue
        if (
            _BOILERPLATE_LINE_RE.match(s)
            or _NAV_BAR_LINE_RE.match(s)
            or _BREADCRUMB_LINE_RE.match(s)
            or _CSS_OR_JS_LINE_RE.match(s)
        ):
            continue
        cur_lines.append(s)
    if cur_lines:
        paragraphs.append("\n".join(cur_lines))

    out = "\n\n".join(paragraphs)
    if redact_pii:
        out = _EMAIL_RE.sub("[EMAIL]", out)
        out = _SSN_RE.sub("[SSN]", out)
        out = _PHONE_RE.sub("[PHONE]", out)
    return out


def detect_temporal_leakage(
    text: str,
    doc_year: int,
    timestamp: str | None = None,
    available_after_epoch: int | None = None,
) -> str | None:
    """Return diagnostic reason if `text`, `timestamp`, or `available_after_epoch` leaks future info."""
    if timestamp and len(timestamp) >= 4 and timestamp[:4].isdigit():
        ts_year = int(timestamp[:4])
        if ts_year > doc_year:
            return f"leakage:timestamp_mismatch({ts_year}>{doc_year})"

    if available_after_epoch and available_after_epoch > year_end_epoch(doc_year):
        return f"leakage:available_after_exceeds_year({doc_year})"

    for m in _RETROACTIVE_SPAN_RE.finditer(text):
        years_in_span = [int(y) for y in _FOUR_DIGIT_YEAR_RE.findall(m.group(0))]
        if years_in_span and max(years_in_span) > doc_year:
            return f"leakage:retroactive_stamp({max(years_in_span)}>{doc_year})"

    for m in _URL_YEAR_RE.finditer(text):
        url_year = int(m.group(1))
        if url_year > doc_year:
            return f"leakage:future_url_year({url_year}>{doc_year})"

    for pattern, min_year, label in _ANACHRONISM_TERMS:
        if doc_year < min_year and pattern.search(text):
            return f"leakage:anachronism({label}<{min_year},doc={doc_year})"

    return None


def _duplicate_ngram_char_ratio(words: list[str], n: int = 5) -> float:
    """Gopher-style duplicate n-gram character fraction (catches SEO spam & scraper loops)."""
    if len(words) < n * 2:
        return 0.0
    ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    dup_chars = sum(len(ng) * (c - 1) for ng, c in counts.items() if c > 1)
    total_chars = sum(len(ng) for ng in ngrams)
    return dup_chars / max(1, total_chars)


def compute_compression_ratio(text: str) -> float:
    """Zlib compression ratio (compressed_bytes / raw_utf8_bytes).

    Clean natural prose sits in ~[0.24, 0.72]. Values <0.16 indicate heavy repetition/boilerplate;
    values >0.85 indicate random/hex/base64/corrupted OCR gibberish.
    """
    raw = text[:16_000].encode("utf-8", errors="ignore")
    if len(raw) < 200:
        return 0.50
    comp = zlib.compress(raw, level=6)
    return round(len(comp) / len(raw), 4)


def score_and_check_quality(
    text: str,
    domain: Domain | str = Domain.WEB,
    preset: str | QualityPreset = "standard",
    min_chars: int | None = None,
    min_words: int | None = None,
    min_alpha_ratio: float | None = None,
    max_dup_line_ratio: float | None = None,
    max_symbol_ratio: float | None = None,
    max_dup_5gram_ratio: float | None = None,
    min_quality_score: float | None = None,
    min_edu_score: float | None = None,
    require_english: bool | None = None,
    causal_classifier: CausalQualityClassifier | None = None,
) -> tuple[float, float, float, str, str | None]:
    """FineWeb/Gopher/C4/DCLM-grade quality gate.

    Returns `(quality_score, edu_score, compression_ratio, language, drop_reason)`.
    """
    p = QUALITY_PRESETS[preset] if isinstance(preset, str) else preset
    _min_chars = p.min_chars if min_chars is None else min_chars
    _min_words = p.min_words if min_words is None else min_words
    _min_alpha = p.min_alpha_ratio if min_alpha_ratio is None else min_alpha_ratio
    _max_dup_line = p.max_dup_line_ratio if max_dup_line_ratio is None else max_dup_line_ratio
    _max_sym = p.max_symbol_ratio if max_symbol_ratio is None else max_symbol_ratio
    _max_dup5 = p.max_dup_5gram_ratio if max_dup_5gram_ratio is None else max_dup_5gram_ratio
    _min_q = p.min_quality_score if min_quality_score is None else min_quality_score
    _min_edu = p.min_edu_score if min_edu_score is None else min_edu_score
    _req_en = p.require_english if require_english is None else require_english

    n_chars = len(text)
    if n_chars < _min_chars:
        return 0.0, 0.0, 0.0, "unknown", "quality:too_short"

    lang, _ = detect_language(text)
    if _req_en and lang not in ("en", "unknown") and len(text) >= 120:
        return 0.0, 0.0, 0.0, lang, f"quality:non_english({lang})"

    words = text.split()
    n_words = len(words)
    if lang != "cjk" and n_words < _min_words:
        return 0.0, 0.0, 0.0, lang, "quality:too_few_words"

    alpha_words = sum(1 for w in words if any(c.isalpha() for c in w))
    alpha_ratio = alpha_words / max(1, n_words)
    if alpha_ratio < _min_alpha:
        return 0.0, 0.0, 0.0, lang, "quality:low_alpha_ratio"

    if lang != "cjk":
        mean_word_len = sum(len(w) for w in words) / max(1, n_words)
        if mean_word_len < 2.2 or mean_word_len > 18.0:
            return 0.0, 0.0, 0.0, lang, "quality:abnormal_word_length"
        if n_words >= 20:
            single_char_ratio = sum(1 for w in words if len(w) == 1 and w.lower() not in ("a", "i")) / n_words
            if single_char_ratio > 0.25:
                return 0.0, 0.0, 0.0, lang, "quality:ocr_fragmented"
        # Gopher English stop-word presence check (rejects word lists, raw JSON/logs & keyword dumps)
        if lang == "en" and n_words >= 40:
            en_sw = _LANG_STOPWORDS["en"]
            sw_hits = sum(1 for w in words[:400] if w.lower().strip(".,;:'\"()!?") in en_sw)
            if sw_hits < 2:
                return 0.0, 0.0, 0.0, lang, "quality:gopher_missing_stopwords"

    symbol_chars = sum(1 for c in text if not c.isalnum() and not c.isspace() and c not in ".,;:'\"-()!?/")
    symbol_ratio = symbol_chars / n_chars
    if symbol_ratio > _max_sym:
        return 0.0, 0.0, 0.0, lang, "quality:high_symbol_ratio"

    # Zlib entropy / compression ratio filter (for >=300-char docs)
    comp_ratio = compute_compression_ratio(text)
    if n_chars >= 300:
        if comp_ratio < 0.16:
            return 0.0, 0.0, comp_ratio, lang, "quality:low_entropy_repetitive"
        if comp_ratio > 0.86:
            return 0.0, 0.0, comp_ratio, lang, "quality:high_entropy_gibberish"

    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 15]
    dup_line_ratio = 0.0
    terminal_punct_ratio = 1.0
    if len(lines) >= 6:
        low_lines = [ln.lower() for ln in lines]
        dup_line_ratio = 1.0 - (len(set(low_lines)) / len(low_lines))
        if dup_line_ratio > _max_dup_line:
            return 0.0, 0.0, comp_ratio, lang, "quality:repetitive_lines"
        # Gopher bullet & ellipsis ratios (catches link farms & truncated RSS feeds)
        bullet_ratio = sum(1 for ln in lines if _BULLET_START_RE.match(ln)) / len(lines)
        if bullet_ratio > 0.90:
            return 0.0, 0.0, comp_ratio, lang, "quality:gopher_bullet_list"
        ellipsis_ratio = sum(1 for ln in lines if ln.endswith("...") or ln.endswith("…")) / len(lines)
        if ellipsis_ratio > 0.30:
            return 0.0, 0.0, comp_ratio, lang, "quality:gopher_truncated_ellipsis"
        # FineWeb line-ending punctuation signal (penalizes nav-menu dumps)
        terminal_punct_ratio = sum(1 for ln in lines if ln[-1] in ".!?:;\"')") / len(lines)
        if len(lines) >= 12 and terminal_punct_ratio < 0.15:
            return 0.0, 0.0, comp_ratio, lang, "quality:nav_menu_scrape"

    dup_5gram = _duplicate_ngram_char_ratio([w.lower() for w in words], n=5)
    if dup_5gram > _max_dup5:
        return 0.0, 0.0, comp_ratio, lang, "quality:gopher_5gram_repetition"

    edu_score = score_educational_quality(text, domain=domain)
    if _min_edu > 0.0 and edu_score < _min_edu:
        return 0.0, edu_score, comp_ratio, lang, "quality:low_educational_density"

    # Structural cleanliness score in [0, 1]
    length_bonus = min(1.0, n_words / 250.0)
    clean_score = (
        0.28 * min(1.0, alpha_ratio / 0.85)
        + 0.18 * (1.0 - min(1.0, dup_line_ratio))
        + 0.16 * (1.0 - min(1.0, dup_5gram / max(_max_dup5, 0.05)))
        + 0.14 * min(1.0, terminal_punct_ratio / 0.6)
        + 0.12 * (1.0 - min(1.0, symbol_ratio / max(_max_sym, 0.05)))
        + 0.12 * length_bonus
    )

    if causal_classifier is not None:
        cls_score = causal_classifier.predict_proba(text)
        final_score = 0.45 * clean_score + 0.30 * edu_score + 0.25 * cls_score
    else:
        final_score = 0.60 * clean_score + 0.40 * edu_score

    final_score = round(max(0.0, min(1.0, final_score)), 4)
    if _min_q > 0.0 and final_score < _min_q:
        return final_score, edu_score, comp_ratio, lang, "quality:below_threshold"

    return final_score, edu_score, comp_ratio, lang, None


def audit_and_clean_document(
    doc: Document,
    check_leakage: bool = True,
    check_quality: bool = True,
    redact_pii: bool = False,
    require_english: bool | None = None,
    quality_preset: str = "standard",
    min_quality_score: float | None = None,
    min_edu_score: float | None = None,
    causal_classifier: CausalQualityClassifier | None = None,
) -> HygieneResult:
    """Clean CSS/HTML/OCR/nav boilerplate, verify causal purity, detect language, and score quality + edu density."""
    cleaned = normalize_and_clean(doc.text, redact_pii=redact_pii)
    if check_leakage:
        # Audit raw text (pre-boilerplate stripping) + title so modern wrappers don't hide future leakage
        raw_check_blob = f"{doc.title}\n{doc.text}" if doc.title else doc.text
        leak_reason = detect_temporal_leakage(
            raw_check_blob,
            doc.year,
            timestamp=doc.timestamp,
            available_after_epoch=doc.available_after_epoch,
        )
        if leak_reason:
            return HygieneResult(passed=False, cleaned_text=cleaned, quality_score=0.0, edu_score=0.0, reason=leak_reason)

    q_score = 1.0
    edu_score = 1.0
    comp_ratio = 0.5
    lang = doc.language
    if check_quality:
        q_score, edu_score, comp_ratio, lang, qual_reason = score_and_check_quality(
            cleaned,
            domain=doc.domain,
            preset=quality_preset,
            min_quality_score=min_quality_score,
            min_edu_score=min_edu_score,
            require_english=require_english,
            causal_classifier=causal_classifier,
        )
        if qual_reason:
            return HygieneResult(
                passed=False,
                cleaned_text=cleaned,
                quality_score=q_score,
                edu_score=edu_score,
                compression_ratio=comp_ratio,
                detected_language=lang,
                reason=qual_reason,
            )
    return HygieneResult(
        passed=True,
        cleaned_text=cleaned,
        quality_score=q_score,
        edu_score=edu_score,
        compression_ratio=comp_ratio,
        detected_language=lang,
    )
