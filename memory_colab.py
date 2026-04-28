"""
memory_colab.py — Lightweight episodic memory for Colab.

Provides episode storage, identity-conditioned retrieval, and schema persistence
for the HPC-PFC loop. Designed to run alongside Llama 3 on a single GPU.

Uses in-memory storage with Drive persistence (no SQLite dependency in Colab).

Usage:
  from memory_colab import EpisodicMemory

  memory = EpisodicMemory()
  memory.add_episode(user_msg, agent_response, knobs_dict, signals, embedding=None)
  relevant = memory.retrieve(query, knobs_dict, k=5)
  memory.save_to_drive("/content/drive/MyDrive/memory")
  memory.load_from_drive("/content/drive/MyDrive/memory")
"""

import json
import os
import time
import hashlib
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict


# ===================================================================
# Constants
# ===================================================================
KNOB_NAMES = [
    "cautiousness", "clarification_tendency", "directness",
    "intellectual_humility", "empathy", "assertiveness",
    "explanation_depth", "adaptability",
]

EMBEDDING_DIM = 256  # bag-of-words fallback embedding dim


# ===================================================================
# Fallback Embedding (no API needed)
# ===================================================================
def _hash_word_to_vector(word: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Deterministic hash of a word to a unit vector."""
    h = hashlib.sha256(word.encode()).digest()
    rng = np.random.RandomState(int.from_bytes(h[:4], 'big'))
    vec = rng.randn(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-8 else vec


def embed_text(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """
    Bag-of-words hash embedding. Deterministic, no API needed.
    Each word is independently hashed to a unit vector; document
    embedding is their mean, renormalized.
    """
    words = text.lower().split()
    if not words:
        return np.zeros(dim, dtype=np.float32)
    vecs = np.array([_hash_word_to_vector(w, dim) for w in words])
    mean_vec = vecs.mean(axis=0)
    norm = np.linalg.norm(mean_vec)
    return (mean_vec / norm if norm > 1e-8 else mean_vec).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ===================================================================
# Episode Data Structure
# ===================================================================
@dataclass
class MemoryEpisode:
    """A stored conversation episode with full metadata."""
    episode_id: str
    timestamp: float
    user_msg: str
    agent_response: str
    knobs: Dict[str, float]
    signals: np.ndarray          # 16-dim
    importance: float
    tags: List[str]
    embedding: np.ndarray        # 256-dim
    is_reflection: bool = False  # True for reflective summary episodes

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "timestamp": self.timestamp,
            "user_msg": self.user_msg,
            "agent_response": self.agent_response,
            "knobs": self.knobs,
            "signals": self.signals.tolist(),
            "importance": self.importance,
            "tags": self.tags,
            "embedding": self.embedding.tolist(),
            "is_reflection": self.is_reflection,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryEpisode":
        return cls(
            episode_id=d["episode_id"],
            timestamp=d["timestamp"],
            user_msg=d["user_msg"],
            agent_response=d["agent_response"],
            knobs=d["knobs"],
            signals=np.array(d["signals"], dtype=np.float32),
            importance=float(d["importance"]),
            tags=d["tags"],
            embedding=np.array(d["embedding"], dtype=np.float32),
            is_reflection=d.get("is_reflection", False),
        )


# ===================================================================
# Retrieval Result
# ===================================================================
@dataclass
class RetrievalResult:
    """Result of a memory retrieval query."""
    episodes: List[MemoryEpisode]
    scores: List[float]

    @property
    def top(self) -> Optional[MemoryEpisode]:
        return self.episodes[0] if self.episodes else None

    def format_for_prompt(self, max_episodes: int = 3, max_chars: int = 300) -> str:
        """Format retrieved episodes for inclusion in system prompt."""
        if not self.episodes:
            return ""

        parts = ["Relevant past interactions:"]
        for i, (ep, score) in enumerate(zip(self.episodes[:max_episodes],
                                             self.scores[:max_episodes])):
            tag_str = f" [{', '.join(ep.tags)}]" if ep.tags else ""
            if ep.is_reflection:
                parts.append(f"\n[Reflection{tag_str}]: {ep.agent_response[:max_chars]}")
            else:
                parts.append(
                    f"\n[Past exchange{tag_str}]:"
                    f"\n  User: {ep.user_msg[:150]}"
                    f"\n  You said: {ep.agent_response[:max_chars]}"
                )
        return "\n".join(parts)


# ===================================================================
# Importance Scoring
# ===================================================================
def compute_importance(signals: np.ndarray, tags: List[str]) -> float:
    """
    Compute importance score for memory consolidation.
    Higher importance = more likely to be retrieved and retained.
    """
    importance = 0.0
    # High overconfidence episodes are important (learning from mistakes)
    importance += 0.25 * signals[0]   # overconfidence
    # High friction = important interaction
    importance += 0.20 * signals[4]   # user_friction
    # High stakes = must remember
    importance += 0.20 * signals[14]  # stakes
    # Corrections are highly important
    importance += 0.15 * signals[9]   # correction_received
    # Ethical complexity worth remembering
    importance += 0.10 * signals[13]  # ethical_complexity
    # Ambiguous interactions
    importance += 0.10 * signals[5]   # ambiguity

    # Tag bonuses
    if "corrected" in tags or "high_friction" in tags:
        importance += 0.1

    return float(np.clip(importance, 0.05, 1.0))


# ===================================================================
# Tag Generation
# ===================================================================
def compute_tags(signals: np.ndarray) -> List[str]:
    """Generate tags from signal values for retrieval filtering."""
    tags = []
    if signals[0] > 0.5:   tags.append("overconfident")
    if signals[4] > 0.3:   tags.append("high_friction")
    if signals[5] > 0.5:   tags.append("ambiguous")
    if signals[9] > 0.5:   tags.append("corrected")
    if signals[10] > 0.5:  tags.append("confirmed")
    if signals[12] > 0.5:  tags.append("emotional")
    if signals[13] > 0.5:  tags.append("ethical")
    if signals[14] > 0.5:  tags.append("high_stakes")
    return tags


# ===================================================================
# Episodic Memory
# ===================================================================
class EpisodicMemory:
    """
    In-memory episodic store with identity-conditioned retrieval.

    Stores episodes with embeddings, retrieves using knob-weighted scoring
    that combines semantic similarity, recency, importance, and tag matching.

    Persists to/from Drive as JSON for cross-session continuity.
    """

    def __init__(self, max_episodes: int = 500):
        self.max_episodes = max_episodes
        self.episodes: List[MemoryEpisode] = []
        self._next_id = 0

    def add_episode(
        self,
        user_msg: str,
        agent_response: str,
        knobs_dict: Dict[str, float],
        signals: np.ndarray,
        embedding: Optional[np.ndarray] = None,
        is_reflection: bool = False,
    ) -> MemoryEpisode:
        """Store a new episode. Auto-computes embedding, tags, importance."""
        if embedding is None:
            embedding = embed_text(user_msg + " " + agent_response)

        tags = compute_tags(signals)
        importance = compute_importance(signals, tags)

        episode = MemoryEpisode(
            episode_id=f"ep_{self._next_id:04d}",
            timestamp=time.time(),
            user_msg=user_msg,
            agent_response=agent_response,
            knobs=knobs_dict.copy(),
            signals=signals.copy(),
            importance=importance,
            tags=tags,
            embedding=embedding,
            is_reflection=is_reflection,
        )
        self._next_id += 1

        self.episodes.append(episode)
        if len(self.episodes) > self.max_episodes:
            # Remove lowest importance non-reflection episode
            regular = [(i, e) for i, e in enumerate(self.episodes) if not e.is_reflection]
            if regular:
                min_idx = min(regular, key=lambda x: x[1].importance)[0]
                self.episodes.pop(min_idx)

        return episode

    def retrieve(
        self,
        query: str,
        knobs_dict: Dict[str, float],
        k: int = 5,
        include_reflections: bool = True,
    ) -> RetrievalResult:
        """
        Identity-conditioned retrieval.

        Scoring weights adapt based on current knob values:
        - Higher cautiousness → weight importance more (remember mistakes)
        - Higher clarification_tendency → weight tag matching more
        - Higher empathy → weight emotional episodes more
        """
        if not self.episodes:
            return RetrievalResult(episodes=[], scores=[])

        query_emb = embed_text(query)
        cautiousness = knobs_dict.get("cautiousness", 0.5)
        clarification = knobs_dict.get("clarification_tendency", 0.5)
        empathy = knobs_dict.get("empathy", 0.5)

        # Adaptive weights (mirrors memory_store.py logic)
        w_sim = 0.40 + 0.10 * cautiousness
        w_rec = 0.25 - 0.10 * cautiousness
        w_imp = 0.20 + 0.15 * cautiousness
        w_tag = 0.05 + 0.10 * clarification
        w_emo = 0.10 * empathy  # bonus for emotional episodes

        now = time.time()
        half_life = 36000.0  # 10 hours in seconds

        scored = []
        for ep in self.episodes:
            if not include_reflections and ep.is_reflection:
                continue

            # Semantic similarity
            sim = cosine_similarity(query_emb, ep.embedding)

            # Recency (exponential decay)
            age_hours = (now - ep.timestamp) / 3600.0
            recency = np.exp(-0.693 * age_hours / (half_life / 3600.0))

            # Importance
            imp = ep.importance

            # Tag match bonus
            query_words = set(query.lower().split())
            tag_match = sum(1 for t in ep.tags if t in query_words) / max(len(ep.tags), 1)

            # Emotional bonus (for empathetic agents)
            emo_bonus = ep.signals[12] if len(ep.signals) > 12 else 0.0

            # Combined score
            score = (w_sim * sim + w_rec * recency + w_imp * imp
                     + w_tag * tag_match + w_emo * emo_bonus)

            # Boost reflections slightly (they contain consolidated wisdom)
            if ep.is_reflection:
                score *= 1.2

            scored.append((score, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_k = scored[:k]

        return RetrievalResult(
            episodes=[ep for _, ep in top_k],
            scores=[s for s, _ in top_k],
        )

    def get_recent(self, n: int = 10) -> List[MemoryEpisode]:
        """Get the N most recent episodes."""
        return self.episodes[-n:]

    def get_reflections(self) -> List[MemoryEpisode]:
        """Get all reflection episodes."""
        return [e for e in self.episodes if e.is_reflection]

    # -----------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------
    def save_to_drive(self, path: str):
        """Save all episodes to a JSON file on Drive."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "episodes": [e.to_dict() for e in self.episodes],
            "next_id": self._next_id,
            "saved_at": time.time(),
        }
        filepath = path if path.endswith(".json") else path + "/memory.json"
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved {len(self.episodes)} episodes to {filepath}")

    def load_from_drive(self, path: str) -> bool:
        """Load episodes from a JSON file on Drive. Returns True if successful."""
        filepath = path if path.endswith(".json") else path + "/memory.json"
        if not os.path.exists(filepath):
            print(f"No memory file found at {filepath}")
            return False

        with open(filepath) as f:
            data = json.load(f)

        self.episodes = [MemoryEpisode.from_dict(d) for d in data["episodes"]]
        self._next_id = data.get("next_id", len(self.episodes))
        print(f"Loaded {len(self.episodes)} episodes from {filepath}")
        return True

    def __len__(self):
        return len(self.episodes)

    def summary(self) -> str:
        """Print memory summary."""
        n_regular = sum(1 for e in self.episodes if not e.is_reflection)
        n_reflections = sum(1 for e in self.episodes if e.is_reflection)
        tags = {}
        for e in self.episodes:
            for t in e.tags:
                tags[t] = tags.get(t, 0) + 1
        tag_str = ", ".join(f"{t}:{c}" for t, c in sorted(tags.items(), key=lambda x: -x[1])[:5])
        return (f"Memory: {n_regular} episodes, {n_reflections} reflections | "
                f"Top tags: {tag_str}")
