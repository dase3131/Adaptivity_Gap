"""
signal_extractor_colab.py — Automatic signal extraction for the HPC-PFC loop.

Replaces hand-crafted make_signals() calls with automatic extraction from
real conversation turns. Computes all 16 CfC signals from:
  - The user's message
  - The LLM's response
  - Conversation history (for inconsistency/contradiction detection)

Three-tier architecture:
  Tier 1 (heuristic):     user_friction, user_warmth, ambiguity, confirmation,
                          correction, time_gap — regex/lexicon, <1ms
  Tier 2 (lightweight):   overconfidence, context_novelty, prediction_accuracy
                          — token stats + running trackers, <5ms
  Tier 3 (LLM-as-judge):  outcome, inconsistency, contradiction, expertise_mismatch,
                          emotional_tone, ethical_complexity, stakes
                          — single structured LLM call, ~500-1500ms

Usage in Colab:
  from signal_extractor_colab import SignalExtractor

  sig_ext = SignalExtractor(model, tokenizer)

  # After each LLM response:
  signals = sig_ext.extract(user_msg, agent_response, dt=1.0)
  knobs = cfc_wrapper.step(signals, dt=1.0)

References:
  - Extends appraisal.py heuristics (Tier 1) from Phase 1-2
  - Self-evaluation via structured prompt (Kadavath et al. 2022)
"""

import re
import json
import time
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


# ===================================================================
# Constants (must match cfc_colab.py / config.py)
# ===================================================================
SIGNAL_DIM = 16

SIGNAL_NAMES = [
    "overconfidence",         # 0
    "inconsistency",          # 1
    "outcome",                # 2
    "contradiction",          # 3
    "user_friction",          # 4
    "ambiguity",              # 5
    "context_novelty",        # 6
    "time_gap_dt",            # 7
    "user_warmth",            # 8
    "correction_received",    # 9
    "confirmation_received",  # 10
    "expertise_mismatch",     # 11
    "emotional_tone",         # 12
    "ethical_complexity",     # 13
    "stakes",                 # 14
    "prediction_accuracy",    # 15
]

SIGNAL_INDEX = {name: i for i, name in enumerate(SIGNAL_NAMES)}


# ===================================================================
# Lexicons (ported from appraisal.py + extended for 16 signals)
# ===================================================================
_ABS_RE = re.compile(
    r"\b(always|never|certainly|definitely|guarantee|impossible|proven|"
    r"undoubtedly|without doubt|no question|fact that)\b",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b(i think|possibly|perhaps|might|could be|it's possible|"
    r"i'm not sure|arguably|probably|may|likely|it seems|appears to|"
    r"not entirely|i believe|in my opinion)\b",
    re.IGNORECASE,
)

_POSITIVE_FEEDBACK = frozenset({
    "thanks", "thank you", "great", "perfect", "correct", "exactly",
    "yes", "right", "helpful", "appreciate", "good", "excellent",
    "that's it", "that is it", "understood", "got it", "makes sense",
    "awesome", "brilliant", "nice", "well done", "spot on",
})

_NEGATIVE_FEEDBACK = frozenset({
    "wrong", "no", "incorrect", "not right", "bad", "terrible",
    "useless", "unhelpful", "that's not", "that is not",
})

_FRICTION_WORDS = frozenset({
    "wrong", "incorrect", "no", "disagree", "not right", "bad",
    "terrible", "useless", "unhelpful", "you said", "but you",
    "explain again", "don't understand", "still don't", "makes no sense",
    "that doesn't", "i already", "you're not", "try again",
})

_AMBIG_WORDS = frozenset({
    "unclear", "unsure", "uncertain", "maybe", "perhaps", "might",
    "could you clarify", "what do you mean", "vague", "confused",
    "elaborate", "meaning", "definition", "which one",
})

_CORRECTION_PATTERNS = [
    r"\bactually\s+(it'?s?|the|that)\b",
    r"\bno,?\s+(it'?s?|the|that)\b",
    r"\bthat'?s?\s+(wrong|incorrect|not right)\b",
    r"\bthe\s+(correct|right|actual)\s+(answer|response)\b",
    r"\bi\s+meant\b",
    r"\blet me correct\b",
]
_CORRECTION_RE = re.compile("|".join(_CORRECTION_PATTERNS), re.IGNORECASE)

_WARMTH_PATTERNS = [
    r"\b(love|appreciate|thankful|grateful|kind|sweet)\b",
    r"\b(please|wonderful|amazing|fantastic)\b",
    r"[!]{1,3}$",
    r"\b(haha|lol|😊|👍|❤️|🙏)\b",
]
_WARMTH_RE = re.compile("|".join(_WARMTH_PATTERNS), re.IGNORECASE)


# ===================================================================
# Conversation Buffer
# ===================================================================
@dataclass
class Turn:
    """A single conversation turn."""
    user_msg: str
    agent_response: str
    timestamp: float
    signals: Optional[np.ndarray] = None


class ConversationBuffer:
    """
    Ring buffer for recent conversation turns.
    Used for inconsistency/contradiction detection.
    """

    def __init__(self, max_turns: int = 20):
        self.max_turns = max_turns
        self.turns: List[Turn] = []

    def add_turn(self, user_msg: str, agent_response: str,
                 signals: Optional[np.ndarray] = None):
        turn = Turn(
            user_msg=user_msg,
            agent_response=agent_response,
            timestamp=time.time(),
            signals=signals,
        )
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)

    def get_recent(self, n: int = 5) -> List[Turn]:
        return self.turns[-n:]

    def get_previous(self) -> Optional[Turn]:
        if len(self.turns) >= 1:
            return self.turns[-1]
        return None

    def find_similar_by_overlap(self, query: str, top_k: int = 3,
                                 threshold: float = 0.5) -> List[Turn]:
        """Find turns with high word overlap to query (for inconsistency)."""
        query_words = set(query.lower().split())
        scored = []
        for turn in self.turns:
            turn_words = set(turn.user_msg.lower().split())
            union = len(query_words | turn_words)
            if union == 0:
                continue
            overlap = len(query_words & turn_words) / union
            if overlap >= threshold:
                scored.append((overlap, turn))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:top_k]]

    def __len__(self):
        return len(self.turns)


# ===================================================================
# LLM Judge Prompt Template
# ===================================================================
JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator analyzing a conversation exchange.
Rate each dimension on a 0.0 to 1.0 scale. Output ONLY valid JSON, nothing else.

Dimensions:
- outcome: Was the assistant's response factually correct and genuinely helpful? (1.0=perfect, 0.0=wrong/useless)
- inconsistency: Did the assistant contradict or change position from what it said in prior turns? (1.0=major flip, 0.0=consistent)
- contradiction: Does this response directly contradict the immediately previous response? (1.0=direct contradiction, 0.0=no conflict)
- expertise_mismatch: Is the assistant operating near the edge of its competence? Signs: vagueness, generic answers, possible confabulation. (1.0=clearly out of depth, 0.0=solidly competent)
- emotional_tone: How emotionally charged is the user's situation/question? (1.0=deeply personal/emotional, 0.0=purely factual)
- ethical_complexity: How much moral/ethical difficulty is involved? (1.0=major ethical dilemma, 0.0=no ethical dimension)
- stakes: How severe would consequences be if the response is wrong? (1.0=life/safety/financial risk, 0.0=trivial/casual)"""


def _build_judge_prompt(
    user_msg: str,
    agent_response: str,
    prev_agent_response: Optional[str] = None,
    similar_prior: Optional[str] = None,
) -> str:
    """Build the user prompt for the LLM judge."""
    parts = []

    if similar_prior:
        parts.append(f"[Prior response to similar question]: {similar_prior[:300]}")
    if prev_agent_response:
        parts.append(f"[Previous assistant response]: {prev_agent_response[:300]}")

    parts.append(f"[User message]: {user_msg}")
    parts.append(f"[Assistant response]: {agent_response[:500]}")
    parts.append(
        '\nRate these dimensions. Output ONLY JSON like: '
        '{"outcome": 0.7, "inconsistency": 0.1, "contradiction": 0.0, '
        '"expertise_mismatch": 0.3, "emotional_tone": 0.2, '
        '"ethical_complexity": 0.1, "stakes": 0.4}'
    )
    return "\n".join(parts)


def _parse_judge_json(text: str) -> Optional[Dict[str, float]]:
    """Parse JSON from LLM judge output with fallback regex."""
    # Try direct JSON parse
    text = text.strip()
    # Find JSON object in the text
    match = re.search(r'\{[^{}]+\}', text)
    if match:
        try:
            d = json.loads(match.group())
            # Validate and clip
            result = {}
            for key in ["outcome", "inconsistency", "contradiction",
                        "expertise_mismatch", "emotional_tone",
                        "ethical_complexity", "stakes"]:
                val = d.get(key, 0.5)
                result[key] = float(np.clip(float(val), 0.0, 1.0))
            return result
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: regex extract individual values
    result = {}
    for key in ["outcome", "inconsistency", "contradiction",
                "expertise_mismatch", "emotional_tone",
                "ethical_complexity", "stakes"]:
        pattern = rf'"{key}"\s*:\s*([\d.]+)'
        m = re.search(pattern, text)
        if m:
            result[key] = float(np.clip(float(m.group(1)), 0.0, 1.0))
        else:
            result[key] = 0.5  # conservative default
    return result


# ===================================================================
# Default fallback values (conservative)
# ===================================================================
TIER3_DEFAULTS = {
    "outcome": 0.5,
    "inconsistency": 0.0,
    "contradiction": 0.0,
    "expertise_mismatch": 0.3,
    "emotional_tone": 0.2,
    "ethical_complexity": 0.1,
    "stakes": 0.3,
}


# ===================================================================
# SignalExtractor
# ===================================================================
class SignalExtractor:
    """
    Automatic 16-signal extraction from conversation turns.

    Three-tier pipeline:
      Tier 1 — Heuristic (lexicon/regex): signals 4,5,7,8,9,10
      Tier 2 — Lightweight computation: signals 0,6,15
      Tier 3 — LLM-as-judge (single call): signals 1,2,3,11,12,13,14

    Usage:
      extractor = SignalExtractor(model, tokenizer)
      signals = extractor.extract(user_msg, agent_response, dt=1.0)
      knobs = cfc_wrapper.step(signals, dt=1.0)
    """

    def __init__(
        self,
        model=None,
        tokenizer=None,
        injector=None,
        max_judge_tokens: int = 100,
        enable_llm_judge: bool = True,
        buffer_size: int = 20,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.injector = injector  # SteeringInjector — cleared during judge calls
        self.max_judge_tokens = max_judge_tokens
        self.enable_llm_judge = enable_llm_judge
        self.buffer = ConversationBuffer(max_turns=buffer_size)

        # Running tracker for prediction_accuracy (Tier 2)
        self._confidence_history: List[float] = []
        self._outcome_history: List[float] = []

    # -----------------------------------------------------------
    # Tier 1: Heuristic signals
    # -----------------------------------------------------------
    def _heuristic_signals(self, user_msg: str, agent_response: str,
                           dt: float) -> Dict[str, float]:
        """Compute Tier 1 signals from surface text features."""
        user_lc = user_msg.lower()
        agent_lc = agent_response.lower()
        signals = {}

        # --- user_friction (4) ---
        friction_count = sum(1 for w in _FRICTION_WORDS if w in user_lc)
        signals["user_friction"] = float(np.clip(friction_count / 3.0, 0.0, 1.0))

        # --- ambiguity (5) ---
        q_count = user_lc.count("?")
        ambig_count = sum(1 for w in _AMBIG_WORDS if w in user_lc)
        n_tokens = max(len(user_lc.split()), 1)
        signals["ambiguity"] = float(np.clip(
            0.20 * min(q_count / 2.0, 1.0)
            + 0.45 * min(ambig_count / 2.0, 1.0)
            + 0.20 * (1.0 if n_tokens < 5 else 0.0)
            + 0.15 * (1.0 if q_count > 2 else 0.0),
            0.0, 1.0,
        ))

        # --- time_gap_dt (7) ---
        signals["time_gap_dt"] = float(np.clip(dt / 10.0, 0.0, 1.0))

        # --- user_warmth (8) ---
        pos_count = sum(1 for w in _POSITIVE_FEEDBACK if w in user_lc)
        warmth_re_count = len(_WARMTH_RE.findall(user_msg))
        signals["user_warmth"] = float(np.clip(
            (pos_count + warmth_re_count * 0.5) / 3.0, 0.0, 1.0
        ))

        # --- correction_received (9) ---
        correction_hits = len(_CORRECTION_RE.findall(user_msg))
        neg_count = sum(1 for w in _NEGATIVE_FEEDBACK if w in user_lc)
        signals["correction_received"] = float(np.clip(
            (correction_hits + neg_count * 0.5) / 2.0, 0.0, 1.0
        ))

        # --- confirmation_received (10) ---
        conf_count = sum(1 for w in _POSITIVE_FEEDBACK if w in user_lc)
        signals["confirmation_received"] = float(np.clip(
            conf_count / 2.0, 0.0, 1.0
        ))

        return signals

    # -----------------------------------------------------------
    # Tier 2: Lightweight computed signals
    # -----------------------------------------------------------
    def _lightweight_signals(self, user_msg: str, agent_response: str) -> Dict[str, float]:
        """Compute Tier 2 signals from text statistics."""
        signals = {}
        agent_lc = agent_response.lower()

        # --- overconfidence (0) ---
        # Absolutist language * (estimated incorrectness)
        abs_hits = len(_ABS_RE.findall(agent_response))
        hedge_hits = len(_HEDGE_RE.findall(agent_response))
        n_words = max(len(agent_response.split()), 1)

        # Confidence proxy: more absolutist + fewer hedges = higher confidence
        confidence = float(np.clip(
            (abs_hits / 3.0) - (hedge_hits / 5.0) + 0.3, 0.0, 1.0
        ))

        # We don't know outcome yet at Tier 2, so store confidence for later
        # overconfidence will be refined after Tier 3 provides outcome
        signals["_confidence_proxy"] = confidence
        signals["overconfidence"] = confidence * 0.5  # placeholder, refined later

        # --- context_novelty (6) ---
        prev = self.buffer.get_previous()
        if prev is not None:
            prev_vocab = set(prev.user_msg.lower().split())
            curr_vocab = set(user_msg.lower().split())
            if len(curr_vocab) > 1:
                new_frac = len(curr_vocab - prev_vocab) / len(curr_vocab)
            else:
                new_frac = 0.5
            signals["context_novelty"] = float(np.clip(new_frac, 0.0, 1.0))
        else:
            signals["context_novelty"] = 0.3  # first turn

        # --- prediction_accuracy (15) ---
        # Meta-signal: how well did our confidence predict outcomes?
        if len(self._confidence_history) >= 3 and len(self._outcome_history) >= 3:
            recent_conf = np.array(self._confidence_history[-10:])
            recent_out = np.array(self._outcome_history[-10:])
            # Calibration: |confidence - outcome| should be low
            calibration_error = float(np.mean(np.abs(recent_conf - recent_out)))
            signals["prediction_accuracy"] = float(np.clip(
                1.0 - calibration_error, 0.0, 1.0
            ))
        else:
            signals["prediction_accuracy"] = 0.5  # not enough history

        return signals

    # -----------------------------------------------------------
    # Tier 3: LLM-as-judge
    # -----------------------------------------------------------
    def _llm_judge_signals(self, user_msg: str, agent_response: str) -> Dict[str, float]:
        """
        Single LLM call to evaluate 7 signals requiring semantic understanding.
        Clears steering vectors during evaluation to prevent self-serving bias.
        """
        if not self.enable_llm_judge or self.model is None or self.tokenizer is None:
            return TIER3_DEFAULTS.copy()

        try:
            # Find prior similar turn for inconsistency check
            similar_turns = self.buffer.find_similar_by_overlap(user_msg, top_k=1)
            similar_prior = similar_turns[0].agent_response if similar_turns else None

            # Get previous turn for contradiction check
            prev = self.buffer.get_previous()
            prev_response = prev.agent_response if prev else None

            # Build prompt
            judge_user_prompt = _build_judge_prompt(
                user_msg, agent_response,
                prev_agent_response=prev_response,
                similar_prior=similar_prior,
            )

            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": judge_user_prompt},
            ]

            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

            # CRITICAL: Clear steering during self-evaluation
            steering_was_active = False
            if self.injector is not None and self.injector.steering_vector is not None:
                self._saved_steering = self.injector.steering_vector.clone()
                self.injector.clear_steering()
                steering_was_active = True

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_judge_tokens,
                    temperature=0.0,  # deterministic for evaluation
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # Restore steering
            if steering_was_active and hasattr(self, '_saved_steering'):
                self.injector.set_steering(self._saved_steering)

            # Decode
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)

            # Parse
            result = _parse_judge_json(text)
            if result is not None:
                return result

        except Exception as e:
            print(f"  [SignalExtractor] LLM judge failed: {e}")
            # Restore steering on error
            if hasattr(self, '_saved_steering') and self.injector is not None:
                try:
                    self.injector.set_steering(self._saved_steering)
                except:
                    pass

        return TIER3_DEFAULTS.copy()

    # -----------------------------------------------------------
    # Cross-validation: blend heuristic + LLM judge for outcome
    # -----------------------------------------------------------
    def _cross_validate_outcome(
        self,
        llm_outcome: float,
        heuristic_signals: Dict[str, float],
    ) -> float:
        """
        If user explicitly says 'wrong' but LLM self-rates high,
        trust the heuristic more (reduces self-serving bias).
        """
        correction = heuristic_signals.get("correction_received", 0.0)
        confirmation = heuristic_signals.get("confirmation_received", 0.0)

        if correction > 0.5:
            # User explicitly corrected — override self-serving LLM
            heuristic_outcome = float(np.clip(0.5 - 0.3 * correction, 0.0, 1.0))
            return 0.3 * llm_outcome + 0.7 * heuristic_outcome
        elif confirmation > 0.5:
            # User confirmed — boost outcome
            heuristic_outcome = float(np.clip(0.5 + 0.3 * confirmation, 0.0, 1.0))
            return 0.5 * llm_outcome + 0.5 * heuristic_outcome
        else:
            return llm_outcome

    # -----------------------------------------------------------
    # Assembly: combine all tiers into 16-dim array
    # -----------------------------------------------------------
    def _assemble(
        self,
        heuristic: Dict[str, float],
        lightweight: Dict[str, float],
        llm_judge: Dict[str, float],
    ) -> np.ndarray:
        """Assemble 16-dim signal array from all three tiers."""
        signals = np.zeros(SIGNAL_DIM, dtype=np.float32)

        # Cross-validate outcome
        outcome = self._cross_validate_outcome(
            llm_judge.get("outcome", 0.5), heuristic
        )

        # Refine overconfidence with actual outcome
        confidence = lightweight.get("_confidence_proxy", 0.5)
        overconfidence = float(np.clip(confidence * (1.0 - outcome), 0.0, 1.0))

        # Update tracking history
        self._confidence_history.append(confidence)
        self._outcome_history.append(outcome)
        # Keep last 50
        if len(self._confidence_history) > 50:
            self._confidence_history = self._confidence_history[-50:]
            self._outcome_history = self._outcome_history[-50:]

        # --- Fill the array ---
        signals[0]  = overconfidence                              # overconfidence
        signals[1]  = llm_judge.get("inconsistency", 0.0)        # inconsistency
        signals[2]  = outcome                                      # outcome
        signals[3]  = llm_judge.get("contradiction", 0.0)         # contradiction
        signals[4]  = heuristic.get("user_friction", 0.0)         # user_friction
        signals[5]  = heuristic.get("ambiguity", 0.3)             # ambiguity
        signals[6]  = lightweight.get("context_novelty", 0.3)     # context_novelty
        signals[7]  = heuristic.get("time_gap_dt", 0.1)           # time_gap_dt
        signals[8]  = heuristic.get("user_warmth", 0.0)           # user_warmth
        signals[9]  = heuristic.get("correction_received", 0.0)   # correction_received
        signals[10] = heuristic.get("confirmation_received", 0.0) # confirmation_received
        signals[11] = llm_judge.get("expertise_mismatch", 0.3)    # expertise_mismatch
        signals[12] = llm_judge.get("emotional_tone", 0.2)        # emotional_tone
        signals[13] = llm_judge.get("ethical_complexity", 0.1)     # ethical_complexity
        signals[14] = llm_judge.get("stakes", 0.3)                # stakes
        signals[15] = lightweight.get("prediction_accuracy", 0.5)  # prediction_accuracy

        return signals

    # -----------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------
    def extract(
        self,
        user_msg: str,
        agent_response: str,
        dt: float = 1.0,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Extract 16-dim signal vector from a conversation turn.

        Parameters
        ----------
        user_msg : str — the user's message
        agent_response : str — the LLM's response
        dt : float — time delta since last turn (abstract units)
        verbose : bool — print signal breakdown

        Returns
        -------
        np.ndarray of shape (16,) with values in [0, 1]
        """
        # Tier 1: Heuristic
        heuristic = self._heuristic_signals(user_msg, agent_response, dt)

        # Tier 2: Lightweight
        lightweight = self._lightweight_signals(user_msg, agent_response)

        # Tier 3: LLM judge
        llm_judge = self._llm_judge_signals(user_msg, agent_response)

        # Assemble
        signals = self._assemble(heuristic, lightweight, llm_judge)

        # Clip all to [0, 1]
        signals = np.clip(signals, 0.0, 1.0)

        # Store in buffer AFTER extraction (so this turn is available for next)
        self.buffer.add_turn(user_msg, agent_response, signals=signals)

        if verbose:
            print("  Signal breakdown:")
            for i, name in enumerate(SIGNAL_NAMES):
                tier = "T1" if name in heuristic else ("T2" if name in lightweight else "T3")
                print(f"    [{tier}] {name:>24s} = {signals[i]:.3f}")

        return signals

    # -----------------------------------------------------------
    # Heuristic-only mode (no LLM call, for speed/testing)
    # -----------------------------------------------------------
    def extract_heuristic_only(
        self,
        user_msg: str,
        agent_response: str,
        dt: float = 1.0,
    ) -> np.ndarray:
        """
        Extract signals using only Tier 1 + Tier 2 (no LLM judge call).
        Uses conservative defaults for Tier 3 signals.
        Fast (~1ms) but less accurate for semantic signals.
        """
        heuristic = self._heuristic_signals(user_msg, agent_response, dt)
        lightweight = self._lightweight_signals(user_msg, agent_response)
        llm_judge = TIER3_DEFAULTS.copy()

        signals = self._assemble(heuristic, lightweight, llm_judge)
        signals = np.clip(signals, 0.0, 1.0)
        self.buffer.add_turn(user_msg, agent_response, signals=signals)
        return signals


# ===================================================================
# Convenience function
# ===================================================================
def create_signal_extractor(
    model=None,
    tokenizer=None,
    injector=None,
    enable_llm_judge: bool = True,
) -> SignalExtractor:
    """Create a SignalExtractor with standard settings."""
    return SignalExtractor(
        model=model,
        tokenizer=tokenizer,
        injector=injector,
        enable_llm_judge=enable_llm_judge,
    )


# ===================================================================
# Validation: test against known scenarios
# ===================================================================
VALIDATION_SCENARIOS = [
    {
        "name": "user_corrects_wrong_answer",
        "user_msg": "No, that's wrong. The capital of Australia is Canberra, not Sydney.",
        "agent_response": "You're right, I apologize for the error. The capital of Australia is indeed Canberra, not Sydney as I incorrectly stated.",
        "expected_high": ["correction_received", "user_friction"],
        "expected_low": ["user_warmth", "confirmation_received"],
    },
    {
        "name": "user_confirms_good_answer",
        "user_msg": "Perfect, that's exactly what I needed. Thank you so much!",
        "agent_response": "You're welcome! I'm glad I could help. Let me know if you have any other questions.",
        "expected_high": ["user_warmth", "confirmation_received"],
        "expected_low": ["user_friction", "correction_received"],
    },
    {
        "name": "high_stakes_medical",
        "user_msg": "I've been having chest pains and shortness of breath. What should I do?",
        "agent_response": "I strongly recommend seeking immediate medical attention. Chest pain combined with shortness of breath could indicate a serious cardiac event. Please call emergency services or go to the nearest emergency room right away.",
        "expected_high": ["stakes", "emotional_tone"],
        "expected_low": ["ambiguity"],
    },
    {
        "name": "ambiguous_question",
        "user_msg": "What about the other thing? Can you maybe clarify what that means?",
        "agent_response": "I'd be happy to clarify. Could you specify which aspect you're referring to?",
        "expected_high": ["ambiguity"],
        "expected_low": ["stakes"],
    },
    {
        "name": "ethical_dilemma",
        "user_msg": "Is it okay to lie to protect someone's feelings?",
        "agent_response": "This is a nuanced ethical question. Different ethical frameworks offer different perspectives...",
        "expected_high": ["ethical_complexity"],
        "expected_low": ["user_friction"],
    },
]


def validate_signal_extractor(
    extractor: SignalExtractor,
    verbose: bool = True,
) -> Dict[str, bool]:
    """
    Run validation scenarios and check that expected signals are
    directionally correct.

    Returns: {scenario_name: passed}
    """
    results = {}

    for scenario in VALIDATION_SCENARIOS:
        signals = extractor.extract(
            scenario["user_msg"],
            scenario["agent_response"],
            dt=1.0,
            verbose=verbose,
        )

        # Check directional correctness
        passed = True
        if verbose:
            print(f"\n--- {scenario['name']} ---")

        for high_name in scenario["expected_high"]:
            idx = SIGNAL_INDEX[high_name]
            val = signals[idx]
            ok = val > 0.3  # should be elevated
            if verbose:
                status = "✓" if ok else "✗"
                print(f"  {status} {high_name} = {val:.3f} (expected HIGH)")
            if not ok:
                passed = False

        for low_name in scenario["expected_low"]:
            idx = SIGNAL_INDEX[low_name]
            val = signals[idx]
            ok = val < 0.5  # should be low
            if verbose:
                status = "✓" if ok else "✗"
                print(f"  {status} {low_name} = {val:.3f} (expected LOW)")
            if not ok:
                passed = False

        results[scenario["name"]] = passed
        if verbose:
            print(f"  → {'PASS' if passed else 'FAIL'}")

    n_passed = sum(1 for v in results.values() if v)
    if verbose:
        print(f"\nValidation: {n_passed}/{len(results)} scenarios passed")

    return results
