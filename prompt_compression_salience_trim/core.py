"""Clause-level TF-IDF salience scoring, boilerplate detection, and tool-header deduplication."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")

_BOILERPLATE_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"^\s*(?:certainly|sure|of course|happy to help|let me check|i will now)\b", re.IGNORECASE),
    re.compile(r"\b(?:hope this helps|please let me know if you need|feel free to ask)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:status:\s*ok|request_id=|trace_id=|x-request-id:)", re.IGNORECASE),
    re.compile(r"^\s*\[(?:debug|heartbeat|telemetry|tool_schema_header)\]", re.IGNORECASE),
)

_ROLE_WEIGHTS: Dict[str, float] = {
    "system": 2.2,
    "user": 2.0,
    "tool_output": 1.25,
    "assistant": 1.0,
    "tool_call": 0.95,
    "tool_header": 0.55,
    "boilerplate": 0.25,
}


class CompressionError(ValueError):
    """Raised on invalid compression configuration or empty trajectory inputs."""


@dataclass(frozen=True)
class TrajectoryClause:
    """Single structural clause in an agent prompt or conversation trajectory."""
    clause_id: str
    role: str
    text: str
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.clause_id:
            raise CompressionError("clause_id must be non-empty")
        if not self.role:
            raise CompressionError("role must be non-empty")


@dataclass(frozen=True)
class CompressionConfig:
    """Target compression budget and salience/deduplication tuning parameters."""
    target_ratio: float = 0.55
    max_tokens: Optional[int] = None
    keep_recent_turns: int = 1
    pin_system: bool = True
    pin_user_queries: bool = True
    dedup_jaccard_threshold: float = 0.78
    boilerplate_penalty: float = 0.2
    duplicate_penalty: float = 0.08
    recency_boost: float = 0.35

    def __post_init__(self) -> None:
        if not (0.05 <= self.target_ratio <= 1.0):
            raise CompressionError("target_ratio must be in [0.05, 1.0]")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise CompressionError("max_tokens must be positive")
        if self.keep_recent_turns < 0:
            raise CompressionError("keep_recent_turns must be non-negative")
        if not (0.1 <= self.dedup_jaccard_threshold <= 1.0):
            raise CompressionError("dedup_jaccard_threshold must be in [0.1, 1.0]")


@dataclass(frozen=True)
class ClauseAudit:
    """Per-clause salience, boilerplate, and retention diagnostic."""
    clause_id: str
    role: str
    tokens: int
    salience_score: float
    value_per_token: float
    is_pinned: bool
    is_duplicate: bool
    is_boilerplate: bool
    retained: bool


@dataclass(frozen=True)
class CompressionResult:
    """Compressed prompt output along with token savings and audit breakdown."""
    original_tokens: int
    compressed_tokens: int
    token_budget: int
    achieved_ratio: float
    duplicates_pruned: int
    boilerplate_pruned: int
    retained_clauses: Tuple[TrajectoryClause, ...]
    dropped_clause_ids: Tuple[str, ...]
    audits: Tuple[ClauseAudit, ...]
    rendered_prompt: str


def estimate_tokens(text: str) -> int:
    """Deterministic subword-like token count approximation."""
    if not text or not text.strip():
        return 0
    pieces = _TOKEN_RE.findall(text)
    count = 0
    for p in pieces:
        count += max(1, (len(p) + 4) // 5) if p.isalnum() else 1
    return count


def _word_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _shingles(words: Sequence[str], k: int = 3) -> Set[Tuple[str, ...]]:
    if not words:
        return set()
    if len(words) <= k:
        return {tuple(words)}
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: Set[Tuple[str, ...]], b: Set[Tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _is_boilerplate_text(text: str, role: str) -> bool:
    if role == "boilerplate":
        return True
    return any(pat.search(text) for pat in _BOILERPLATE_PATTERNS)


class PromptSalienceTrimmer:
    """Compresses long agent trajectories via TF-IDF salience and duplicate/boilerplate pruning."""

    def __init__(self, config: Optional[CompressionConfig] = None) -> None:
        self.config = config or CompressionConfig()

    def compress(
        self,
        clauses: Sequence[TrajectoryClause],
        query_anchor: Optional[str] = None,
    ) -> CompressionResult:
        """Scores clauses, trims redundant headers/boilerplate, and returns compressed trajectory."""
        if not clauses:
            raise CompressionError("clauses cannot be empty")

        n = len(clauses)
        token_counts = [max(1, estimate_tokens(c.text)) for c in clauses]
        orig_tokens = sum(token_counts)

        ratio_budget = max(1, int(math.floor(orig_tokens * self.config.target_ratio)))
        budget = min(ratio_budget, self.config.max_tokens) if self.config.max_tokens is not None else ratio_budget

        # Build query anchor from explicit query or user clauses
        if query_anchor is None:
            user_texts = [c.text for c in clauses if c.role == "user"]
            query_anchor = " ".join(user_texts) if user_texts else clauses[-1].text

        doc_words = [_word_tokens(c.text) for c in clauses]
        anchor_words = _word_tokens(query_anchor)

        # Compute corpus IDF across clauses
        df: Counter = Counter()
        for words in doc_words:
            for w in set(words):
                df[w] += 1
        idf: Dict[str, float] = {
            w: math.log((n + 1.0) / (freq + 1.0)) + 1.0
            for w, freq in df.items()
        }

        def tfidf_vec(words: Sequence[str]) -> Dict[str, float]:
            if not words:
                return {}
            tf = Counter(words)
            total = len(words)
            return {w: (cnt / total) * idf.get(w, 1.0) for w, cnt in tf.items()}

        def cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
            if not v1 or not v2:
                return 0.0
            dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
            n1 = math.sqrt(sum(v * v for v in v1.values()))
            n2 = math.sqrt(sum(v * v for v in v2.values()))
            return dot / (n1 * n2) if (n1 > 0.0 and n2 > 0.0) else 0.0

        anchor_vec = tfidf_vec(anchor_words)

        # Detect duplicate tool headers / repeated outputs via 3-gram Jaccard shingles
        seen_shingles: List[Tuple[str, Set[Tuple[str, ...]]]] = []
        is_dup: List[bool] = [False] * n
        is_boiler: List[bool] = [_is_boilerplate_text(c.text, c.role) for c in clauses]

        for idx, clause in enumerate(clauses):
            sh = _shingles(doc_words[idx], k=3)
            if not sh:
                continue
            dup_found = False
            for prev_role, prev_sh in seen_shingles:
                if prev_role == clause.role or clause.role in ("tool_header", "tool_call"):
                    if _jaccard(sh, prev_sh) >= self.config.dedup_jaccard_threshold:
                        dup_found = True
                        break
            if dup_found:
                is_dup[idx] = True
            else:
                seen_shingles.append((clause.role, sh))

        # Determine pinned status and salience score
        is_pinned: List[bool] = []
        salience: List[float] = []
        value_density: List[float] = []

        recent_cutoff = max(0, n - self.config.keep_recent_turns)
        for idx, clause in enumerate(clauses):
            pinned = (
                clause.pinned
                or (self.config.pin_system and clause.role == "system")
                or (self.config.pin_user_queries and clause.role == "user")
                or (idx >= recent_cutoff and not is_dup[idx] and not is_boiler[idx])
            )
            is_pinned.append(pinned)

            c_vec = tfidf_vec(doc_words[idx])
            q_sim = cosine(c_vec, anchor_vec)
            uniq_ratio = (len(set(doc_words[idx])) / len(doc_words[idx])) if doc_words[idx] else 0.0
            mean_idf = (sum(idf.get(w, 1.0) for w in set(doc_words[idx])) / max(1, len(set(doc_words[idx]))))
            role_w = _ROLE_WEIGHTS.get(clause.role, 1.0)
            recency_w = 1.0 + self.config.recency_boost * ((idx + 1) / n)

            raw_score = (0.35 + 1.8 * q_sim + 0.4 * uniq_ratio * mean_idf) * role_w * recency_w
            if is_boiler[idx]:
                raw_score *= self.config.boilerplate_penalty
            if is_dup[idx]:
                raw_score *= self.config.duplicate_penalty

            salience.append(round(raw_score, 4))
            value_density.append(round(raw_score / math.sqrt(token_counts[idx]), 6))

        # Select pinned clauses first, then greedy pack unpinned by value density under token budget
        selected: Set[int] = set()
        used_tokens = 0
        for idx in range(n):
            if is_pinned[idx]:
                if used_tokens + token_counts[idx] <= budget or self.config.max_tokens is None:
                    selected.add(idx)
                    used_tokens += token_counts[idx]

        unpinned_order = [idx for idx in range(n) if idx not in selected]
        unpinned_order.sort(key=lambda idx: (-value_density[idx], -salience[idx], idx))
        for idx in unpinned_order:
            if used_tokens + token_counts[idx] <= budget:
                selected.add(idx)
                used_tokens += token_counts[idx]

        # Guarantee at least one clause if budget is tight and nothing pinned fit
        if not selected:
            best_idx = max(range(n), key=lambda idx: salience[idx])
            selected.add(best_idx)
            used_tokens = token_counts[best_idx]

        retained = tuple(clauses[i] for i in range(n) if i in selected)
        dropped_ids = tuple(clauses[i].clause_id for i in range(n) if i not in selected)
        dups_pruned = sum(1 for i in range(n) if i not in selected and is_dup[i])
        boil_pruned = sum(1 for i in range(n) if i not in selected and is_boiler[i])

        audits = tuple(
            ClauseAudit(
                clause_id=clauses[i].clause_id,
                role=clauses[i].role,
                tokens=token_counts[i],
                salience_score=salience[i],
                value_per_token=value_density[i],
                is_pinned=is_pinned[i],
                is_duplicate=is_dup[i],
                is_boilerplate=is_boiler[i],
                retained=(i in selected),
            )
            for i in range(n)
        )
        rendered = "\n".join(f"[{c.role}] {c.text}" for c in retained)

        return CompressionResult(
            original_tokens=orig_tokens,
            compressed_tokens=used_tokens,
            token_budget=budget,
            achieved_ratio=round(used_tokens / orig_tokens, 4),
            duplicates_pruned=dups_pruned,
            boilerplate_pruned=boil_pruned,
            retained_clauses=retained,
            dropped_clause_ids=dropped_ids,
            audits=audits,
            rendered_prompt=rendered,
        )
