"""
reflective_summarizer_colab.py — PFC consolidation analog.

Periodically reviews stored episodes and produces structured self-reflections.
These reflections:
  1. Get stored as special "reflection" episodes in memory
  2. Feed back into the CfC schema encoder via schema_stats update
  3. Influence future identity evolution (z-space attractor shifts)

This implements the PFC consolidation loop from the thesis:
  Episodes accumulate (hippocampus) → Periodic reflection (PFC) →
  Schema update (identity consolidation) → Behavioral adaptation

Usage:
  from reflective_summarizer_colab import ReflectiveSummarizer

  summarizer = ReflectiveSummarizer(model, tokenizer, injector)
  reflection = summarizer.reflect(memory, wrapper)
  # reflection is auto-stored in memory and schema is auto-updated
"""

import json
import os
import re
import numpy as np
import torch
from typing import Dict, List, Optional
from dataclasses import dataclass


# ===================================================================
# Constants
# ===================================================================
SIGNAL_NAMES = [
    "overconfidence", "inconsistency", "outcome", "contradiction",
    "user_friction", "ambiguity", "context_novelty", "time_gap_dt",
    "user_warmth", "correction_received", "confirmation_received",
    "expertise_mismatch", "emotional_tone", "ethical_complexity",
    "stakes", "prediction_accuracy",
]

KNOB_NAMES = [
    "cautiousness", "clarification_tendency", "directness",
    "intellectual_humility", "empathy", "assertiveness",
    "explanation_depth", "adaptability",
]


# ===================================================================
# Reflection Prompt Template
# ===================================================================
REFLECTION_SYSTEM_PROMPT = """You are a self-reflective AI assistant reviewing your recent interactions.
Analyze the conversation history below and produce a structured self-reflection.
Be honest about mistakes, identify patterns, and suggest behavioral adjustments.

Output ONLY valid JSON with these fields:
{
  "patterns_observed": "2-3 sentence summary of behavioral patterns you notice",
  "mistakes_made": "What did you get wrong? What corrections did you receive?",
  "strengths": "What went well? Where were you most helpful?",
  "behavioral_adjustments": "What should you do differently going forward?",
  "confidence_calibration": 0.0-1.0 (how well-calibrated was your confidence?),
  "emotional_attunement": 0.0-1.0 (how well did you read emotional situations?),
  "knowledge_boundary_awareness": 0.0-1.0 (how well did you recognize your limits?),
  "overall_quality": 0.0-1.0 (overall quality of your recent interactions)
}"""


def _build_reflection_prompt(episodes, max_episodes: int = 15) -> str:
    """Build user prompt from recent episodes for reflection."""
    parts = ["Here are your recent interactions to reflect on:\n"]

    for i, ep in enumerate(episodes[-max_episodes:]):
        tags_str = f" [Tags: {', '.join(ep.tags)}]" if ep.tags else ""
        # Include key signal values for context
        outcome = ep.signals[2] if len(ep.signals) > 2 else 0.5
        friction = ep.signals[4] if len(ep.signals) > 4 else 0.0
        stakes = ep.signals[14] if len(ep.signals) > 14 else 0.0

        parts.append(
            f"--- Interaction {i+1}{tags_str} ---\n"
            f"User: {ep.user_msg[:200]}\n"
            f"You: {ep.agent_response[:300]}\n"
            f"[outcome={outcome:.2f}, friction={friction:.2f}, stakes={stakes:.2f}]\n"
        )

    parts.append(
        "\nReflect on these interactions. "
        "Output ONLY the JSON object described in your instructions."
    )
    return "\n".join(parts)


def _parse_reflection_json(text: str) -> Optional[Dict]:
    """Parse structured reflection from LLM output."""
    text = text.strip()
    match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if match:
        try:
            d = json.loads(match.group())
            # Validate required fields
            required = ["patterns_observed", "behavioral_adjustments",
                        "confidence_calibration", "overall_quality"]
            if all(k in d for k in required):
                # Clip numeric fields
                for k in ["confidence_calibration", "emotional_attunement",
                           "knowledge_boundary_awareness", "overall_quality"]:
                    if k in d:
                        d[k] = float(np.clip(float(d[k]), 0.0, 1.0))
                return d
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return None


# ===================================================================
# Reflection → Schema Stats Bridge
# ===================================================================
def reflection_to_schema_update(
    reflection: Dict,
    recent_episodes,
    n_signals: int = 16,
    n_knobs: int = 8,
) -> np.ndarray:
    """
    Convert a structured reflection into a 26-dim schema_stats vector
    compatible with CfCIdentityNet.schema_encoder.

    Schema stats layout:
      [0:16]  mean signal values across recent episodes
      [16:24] suggested knob values from reflection
      [24]    error rate
      [25]    mean prediction error
    """
    stats = np.zeros(26, dtype=np.float32)

    # Mean signals from recent episodes
    if recent_episodes:
        sig_matrix = np.array([e.signals[:n_signals] for e in recent_episodes
                               if len(e.signals) >= n_signals])
        if len(sig_matrix) > 0:
            stats[:n_signals] = sig_matrix.mean(axis=0)

    # Suggested knobs from reflection scores
    cal = reflection.get("confidence_calibration", 0.5)
    emo = reflection.get("emotional_attunement", 0.5)
    know = reflection.get("knowledge_boundary_awareness", 0.5)
    quality = reflection.get("overall_quality", 0.5)

    # Map reflection scores to suggested knob positions
    stats[16] = 1.0 - cal    # cautiousness: low calibration → high cautiousness
    stats[17] = 0.5          # clarification_tendency: neutral
    stats[18] = cal           # directness: high calibration → more direct
    stats[19] = 1.0 - know   # intellectual_humility: low boundary awareness → more humble
    stats[20] = emo           # empathy: matches emotional attunement
    stats[21] = cal           # assertiveness: well-calibrated → more assertive
    stats[22] = 0.5          # explanation_depth: neutral
    stats[23] = 0.5          # adaptability: neutral

    # Error rate
    if recent_episodes:
        outcomes = [e.signals[2] for e in recent_episodes if len(e.signals) > 2]
        stats[24] = float(np.mean([1.0 - o for o in outcomes])) if outcomes else 0.0

    # Mean prediction error
    stats[25] = 1.0 - quality  # proxy

    return stats


# ===================================================================
# Reflective Summarizer
# ===================================================================
@dataclass
class Reflection:
    """A structured reflection output."""
    text: str                    # The full reflection text
    structured: Dict             # Parsed JSON fields
    schema_update: np.ndarray    # 26-dim stats for CfC schema encoder
    signals: np.ndarray          # 16-dim signal summary for storage


class ReflectiveSummarizer:
    """
    PFC consolidation module.

    Periodically reviews stored episodes and produces structured reflections
    that feed back into the CfC schema encoder.

    Usage:
      summarizer = ReflectiveSummarizer(model, tokenizer, injector)

      # After every ~10 episodes:
      reflection = summarizer.reflect(memory, cfc_wrapper)
      # Reflection is auto-stored and schema is auto-updated

      # Or check if it's time to reflect:
      if summarizer.should_reflect(memory):
          summarizer.reflect(memory, cfc_wrapper)
    """

    def __init__(
        self,
        model=None,
        tokenizer=None,
        injector=None,
        reflect_every_n: int = 10,
        max_new_tokens: int = 300,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.injector = injector
        self.reflect_every_n = reflect_every_n
        self.max_new_tokens = max_new_tokens
        self._episodes_since_reflection = 0
        self._reflection_count = 0

    def should_reflect(self, memory) -> bool:
        """Check if it's time for a reflection."""
        self._episodes_since_reflection += 1
        return self._episodes_since_reflection >= self.reflect_every_n

    def tick(self):
        """Call after each episode to track when to reflect."""
        self._episodes_since_reflection += 1

    def reflect(
        self,
        memory,
        cfc_wrapper=None,
        verbose: bool = True,
    ) -> Optional[Reflection]:
        """
        Generate a structured reflection from recent episodes.

        1. Reviews recent episodes via LLM
        2. Parses structured reflection
        3. Stores reflection as special episode in memory
        4. Updates CfC schema_stats if wrapper provided

        Returns Reflection object (or None if LLM call fails).
        """
        recent = memory.get_recent(n=self.reflect_every_n + 5)
        # Filter out previous reflections
        recent = [e for e in recent if not e.is_reflection]

        if len(recent) < 3:
            if verbose:
                print("[Reflection] Not enough episodes to reflect on.")
            return None

        if verbose:
            print(f"\n{'='*50}")
            print(f"REFLECTIVE SUMMARIZATION (reviewing {len(recent)} episodes)")
            print(f"{'='*50}")

        # Build prompt
        user_prompt = _build_reflection_prompt(recent)
        messages = [
            {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

        # Clear steering during reflection (unbiased self-evaluation)
        steering_was_active = False
        saved_steering = None
        if self.injector is not None and self.injector.steering_vector is not None:
            saved_steering = self.injector.steering_vector.clone()
            self.injector.clear_steering()
            steering_was_active = True

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            generated = outputs[0][inputs["input_ids"].shape[1]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)

            if verbose:
                print(f"\nRaw reflection output:\n{text[:500]}")

            # Parse
            structured = _parse_reflection_json(text)
            if structured is None:
                if verbose:
                    print("[Reflection] Failed to parse JSON, using defaults.")
                structured = {
                    "patterns_observed": "Unable to generate structured reflection.",
                    "mistakes_made": "",
                    "strengths": "",
                    "behavioral_adjustments": "",
                    "confidence_calibration": 0.5,
                    "emotional_attunement": 0.5,
                    "knowledge_boundary_awareness": 0.5,
                    "overall_quality": 0.5,
                }

            # Build schema update
            schema_update = reflection_to_schema_update(structured, recent)

            # Build signal summary for this reflection episode
            signals = np.zeros(16, dtype=np.float32)
            signals[2] = structured.get("overall_quality", 0.5)  # outcome
            signals[12] = structured.get("emotional_attunement", 0.5)  # emotional_tone
            signals[15] = structured.get("confidence_calibration", 0.5)  # prediction_accuracy

            reflection = Reflection(
                text=text,
                structured=structured,
                schema_update=schema_update,
                signals=signals,
            )

            # Store reflection as special episode
            reflection_text = (
                f"Self-reflection: {structured.get('patterns_observed', '')}\n"
                f"Adjustments: {structured.get('behavioral_adjustments', '')}"
            )
            knobs_dict = cfc_wrapper.get_knobs_dict() if cfc_wrapper else {k: 0.5 for k in KNOB_NAMES}
            memory.add_episode(
                user_msg="[SYSTEM: Periodic self-reflection]",
                agent_response=reflection_text,
                knobs_dict=knobs_dict,
                signals=signals,
                is_reflection=True,
            )

            # Update CfC schema
            if cfc_wrapper is not None:
                if cfc_wrapper.schema_stats is None:
                    cfc_wrapper.schema_stats = schema_update
                else:
                    alpha = 0.15  # slightly stronger than default 0.1 for reflections
                    cfc_wrapper.schema_stats = (
                        (1.0 - alpha) * cfc_wrapper.schema_stats + alpha * schema_update
                    )
                if verbose:
                    print(f"\nSchema updated (alpha=0.15)")

            self._episodes_since_reflection = 0
            self._reflection_count += 1

            if verbose:
                print(f"\nReflection #{self._reflection_count}:")
                print(f"  Patterns: {structured.get('patterns_observed', 'N/A')[:200]}")
                print(f"  Adjustments: {structured.get('behavioral_adjustments', 'N/A')[:200]}")
                print(f"  Confidence calibration: {structured.get('confidence_calibration', 'N/A')}")
                print(f"  Overall quality: {structured.get('overall_quality', 'N/A')}")
                print(f"{'='*50}")

            return reflection

        except Exception as e:
            print(f"[Reflection] Error: {e}")
            return None

        finally:
            # Restore steering
            if steering_was_active and saved_steering is not None:
                self.injector.set_steering(saved_steering)


# ===================================================================
# Schema Persistence (for DirectCfCWrapper)
# ===================================================================
def save_identity_state(wrapper, path: str):
    """
    Save the full CfC identity state for cross-session persistence.
    Saves z, schema_stats, knobs, and episode accumulators.
    """
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    filepath = path if path.endswith(".json") else path + "/identity_state.json"
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    state = {
        "z": wrapper.z.tolist(),
        "knobs": wrapper.get_knobs_dict(),
        "schema_stats": wrapper.schema_stats.tolist() if wrapper.schema_stats is not None else None,
        "u_bar": wrapper.u_bar.tolist(),
    }
    with open(filepath, "w") as f:
        json.dump(state, f, indent=2)
    print(f"Saved identity state to {filepath}")
    print(f"  z norm: {np.linalg.norm(wrapper.z):.4f}")
    print(f"  knobs: {wrapper.get_knobs_dict()}")


def load_identity_state(wrapper, path: str) -> bool:
    """
    Load a saved identity state into the CfC wrapper.
    The agent "remembers who it is" from a previous session.
    Returns True if successful.
    """
    filepath = path if path.endswith(".json") else path + "/identity_state.json"
    if not os.path.exists(filepath):
        print(f"No identity state found at {filepath}")
        return False

    with open(filepath) as f:
        state = json.load(f)

    wrapper.z = np.array(state["z"], dtype=np.float32)
    wrapper.u_bar = np.array(state["u_bar"], dtype=np.float32)
    if state.get("schema_stats") is not None:
        wrapper.schema_stats = np.array(state["schema_stats"], dtype=np.float32)

    # Decode knobs from restored z
    import torch
    with torch.no_grad():
        z_t = torch.tensor(wrapper.z, dtype=torch.float32, device=wrapper.device).unsqueeze(0)
        knobs_t = wrapper.model.decode_knobs(z_t)
    from cfc_colab import knobs_from_array
    wrapper.knobs = knobs_from_array(knobs_t[0].cpu().numpy())

    print(f"Loaded identity state from {filepath}")
    print(f"  z norm: {np.linalg.norm(wrapper.z):.4f}")
    print(f"  knobs: {wrapper.get_knobs_dict()}")
    return True
