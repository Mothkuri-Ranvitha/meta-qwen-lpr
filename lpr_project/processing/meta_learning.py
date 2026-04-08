from __future__ import annotations

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lpr_project.config import ValidationConfig


class MetaLearningCorrector:
    def __init__(self, config: ValidationConfig, memory_file: Path) -> None:
        self.config = config
        self.memory_file = memory_file
        self.memory = self._load_memory()

    def _load_memory(self) -> Dict[str, int]:
        if not self.memory_file.exists():
            return {}
        try:
            return json.loads(self.memory_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def save(self) -> None:
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.memory_file.write_text(
            json.dumps(self.memory, indent=2), encoding="utf-8"
        )

    def is_valid_plate(self, text: str) -> bool:
        normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
        return any(re.fullmatch(pattern, normalized) for pattern in self.config.regex_patterns)

    def normalize(self, text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def _candidate_variations(self, text: str) -> List[str]:
        text = self.normalize(text)
        candidates = {text}
        for idx, char in enumerate(text):
            for alt in self.config.confusion_map.get(char, []):
                candidates.add(text[:idx] + alt + text[idx + 1 :])
            for canonical, confused_chars in self.config.confusion_map.items():
                if char in confused_chars:
                    candidates.add(text[:idx] + canonical + text[idx + 1 :])
        return list(candidates)

    def _memory_match(self, text: str) -> Tuple[Optional[str], float]:
        if not self.memory:
            return None, 0.0
        best_match = None
        best_score = 0.0
        for known_plate, count in self.memory.items():
            similarity = SequenceMatcher(None, text, known_plate).ratio()
            score = similarity + min(count / 20.0, 0.2)
            if score > best_score:
                best_score = score
                best_match = known_plate
        return best_match, best_score

    def _score_candidate(self, candidate: str) -> float:
        candidate = self.normalize(candidate)
        score = 0.0
        if self.is_valid_plate(candidate):
            score += 100.0
        if 8 <= len(candidate) <= 11:
            score += 20.0
        if any(char.isalpha() for char in candidate):
            score += 10.0
        if any(char.isdigit() for char in candidate):
            score += 10.0
        score += min(self.memory.get(candidate, 0), 10)
        return score

    def _repair_text(self, text: str) -> Dict[str, object]:
        normalized = self.normalize(text)
        variations = self._candidate_variations(normalized)
        valid_candidates = [
            candidate for candidate in variations if self.is_valid_plate(candidate)
        ]
        best_candidate = normalized
        reason = "raw"
        confidence = 0.35 if normalized else 0.0

        if valid_candidates:
            valid_candidates.sort(
                key=lambda item: (
                    self.memory.get(item, 0),
                    SequenceMatcher(None, normalized, item).ratio(),
                    self._score_candidate(item),
                ),
                reverse=True,
            )
            best_candidate = valid_candidates[0]
            reason = "regex+confusion"
            confidence = 0.74

        memory_candidate, memory_score = self._memory_match(best_candidate)
        if memory_candidate and memory_score >= 0.86:
            best_candidate = memory_candidate
            reason = "memory_similarity"
            confidence = max(confidence, min(memory_score, 0.95))

        return {
            "raw_text": normalized,
            "candidate_text": best_candidate,
            "valid": self.is_valid_plate(best_candidate),
            "score": self._score_candidate(best_candidate),
            "reason": reason,
            "confidence": confidence,
        }

    def correct(self, raw_text: str, candidates: Optional[List[str]] = None) -> Dict[str, object]:
        candidate_pool = candidates[:] if candidates else []
        if raw_text:
            candidate_pool.insert(0, raw_text)
        normalized_candidates = [self.normalize(text) for text in candidate_pool if text]
        repaired = [self._repair_text(text) for text in normalized_candidates]

        if not repaired:
            return {
                "raw_text": "",
                "corrected_text": "",
                "valid": False,
                "meta_confidence": 0.0,
                "reason": "empty",
                "needs_review": True,
                "votes": {},
                "all_candidates": [],
            }

        vote_counter = Counter(item["candidate_text"] for item in repaired if item["candidate_text"])
        repaired.sort(
            key=lambda item: (
                item["score"],
                vote_counter.get(item["candidate_text"], 0),
                item["confidence"],
            ),
            reverse=True,
        )
        best = repaired[0]
        support_count = vote_counter.get(best["candidate_text"], 0)
        strong_accept = best["valid"] and support_count >= 2
        if strong_accept:
            self.memory[best["candidate_text"]] = self.memory.get(best["candidate_text"], 0) + 1

        return {
            "raw_text": repaired[0]["raw_text"],
            "corrected_text": best["candidate_text"],
            "valid": strong_accept,
            "meta_confidence": round(
                min(best["confidence"] + (0.08 * max(support_count - 1, 0)), 0.97),
                4,
            ),
            "reason": best["reason"],
            "needs_review": not strong_accept,
            "votes": dict(vote_counter),
            "all_candidates": repaired,
        }

    def vote(self, plates: List[str]) -> Dict[str, object]:
        filtered = [plate for plate in plates if plate]
        if not filtered:
            return {
                "final_plate": "",
                "valid": False,
                "needs_review": True,
                "votes": {},
            }
        corrected = [self._repair_text(plate)["candidate_text"] for plate in filtered]
        counts = Counter(corrected)
        final_plate, vote_count = counts.most_common(1)[0]
        valid = self.is_valid_plate(final_plate) and vote_count >= 2
        if valid:
            self.memory[final_plate] = self.memory.get(final_plate, 0) + 1
        return {
            "final_plate": final_plate,
            "valid": valid,
            "needs_review": not valid,
            "votes": dict(counts),
        }
