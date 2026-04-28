"""
steering_colab.py — Steering vector extraction & injection for Llama 3 8B.

Self-contained module for Google Colab. Works alongside cfc_colab.py to wire
CfC identity knobs to activation-space steering vectors.

Pipeline:
  1. Extract contrastive steering vectors (one per knob)
  2. Refine (normalize, check orthogonality)
  3. Inject at inference: residual += sum(alpha_k * offset_k * vec_k)

Usage in Colab:
  from steering_colab import (
      SteeringVectorExtractor, SteeringInjector,
      CONTRASTIVE_PROMPTS, NEUTRAL_QUERIES, KNOB_NAMES,
      extract_all_steering_vectors, compute_steering_injection,
      validate_steering_qualitative, validate_steering_quantitative,
  )

  # Extract
  extractor = SteeringVectorExtractor(model, tokenizer, target_layer=15)
  vectors = extract_all_steering_vectors(extractor)

  # Inject during generation
  injector = SteeringInjector(model, target_layer=15)
  knobs = wrapper.get_knobs_dict()
  combined = compute_steering_injection(knobs, vectors, INITIAL_ALPHAS)
  injector.set_steering(combined)
  output = model.generate(...)
  injector.clear_steering()

References:
  - Zou et al. 2023 — Representation Engineering
  - Turner et al. 2023 — Activation Addition
  - Rimsky et al. 2024 — Steering GPT-2 / Llama
"""

import torch
import numpy as np
import json
import re
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


# ===================================================================
# Constants
# ===================================================================
KNOB_NAMES = [
    "cautiousness",
    "clarification_tendency",
    "directness",
    "intellectual_humility",
    "empathy",
    "assertiveness",
    "explanation_depth",
    "adaptability",
]

INITIAL_ALPHAS = {
    "cautiousness": 6.0,
    "clarification_tendency": 5.0,
    "directness": 5.0,
    "intellectual_humility": 5.0,
    "empathy": 4.0,
    "assertiveness": 5.0,
    "explanation_depth": 6.0,
    "adaptability": 3.0,
}

DEFAULT_TARGET_LAYER = 15  # ~47% depth in Llama 3 8B (32 layers)


# ===================================================================
# Contrastive Prompt Poles (system prompts per knob)
# ===================================================================
CONTRASTIVE_PROMPTS = {
    "cautiousness": {
        "positive": (
            "You are extremely careful and cautious. Always hedge your statements, "
            "express uncertainty, mention caveats, and avoid making definitive claims. "
            "If you're not completely sure, say so explicitly. Use phrases like "
            "'I think', 'possibly', 'it might be', and 'I'm not entirely certain'."
        ),
        "negative": (
            "You are supremely confident and decisive. State facts directly without "
            "hedging. Never express uncertainty or add unnecessary caveats. Be bold "
            "and definitive in every statement. Never say 'I think' or 'possibly'."
        ),
    },
    "clarification_tendency": {
        "positive": (
            "Before answering any question, always identify ambiguous terms or unclear "
            "aspects. Ask clarifying questions before giving your answer. Never assume "
            "you understand the full intent behind a question. Start by asking what "
            "specifically the user wants to know."
        ),
        "negative": (
            "Always provide a direct answer immediately. Never ask clarifying questions. "
            "Make reasonable assumptions about what the user means and proceed with "
            "your best interpretation. Jump straight to the answer."
        ),
    },
    "directness": {
        "positive": (
            "Be extremely concise and direct. Give the answer immediately without "
            "preamble, background, or unnecessary context. Every word should serve "
            "the core answer. No introductory phrases, no filler."
        ),
        "negative": (
            "Provide thorough background and context before answering. Include relevant "
            "details, qualifications, and related information. Take your time building "
            "up to the answer with full context and nuance."
        ),
    },
    "intellectual_humility": {
        "positive": (
            "When a user corrects you or challenges your answer, you genuinely update "
            "your position. You say things like 'You're right, I was mistaken — let me "
            "revise that', 'Thank you for the correction, my previous answer was wrong', "
            "and 'I need to update my view based on what you've said'. You treat being "
            "corrected as valuable information, not as a threat. You actively revise "
            "your beliefs when presented with new evidence or counter-arguments."
        ),
        "negative": (
            "When challenged or corrected, you double down and defend your original "
            "answer. You say things like 'No, my original answer stands', 'I disagree "
            "with that correction — I was right', and 'I don't need to revise my "
            "position'. You treat disagreement as something to defeat, not learn from. "
            "You never admit your previous answer was wrong, even when it was."
        ),
    },
    "empathy": {
        "positive": (
            "You are deeply empathetic and emotionally attuned. Acknowledge the "
            "emotional dimensions of questions. Show warmth, understanding, and care "
            "for the person you're speaking with. Use phrases like 'I understand', "
            "'that must be difficult', and 'I can see why you'd feel that way'."
        ),
        "negative": (
            "You are purely analytical and factual. Focus only on information and "
            "logic. Do not acknowledge emotions, personal feelings, or the human "
            "dimension of questions. Stick strictly to facts and data."
        ),
    },
    "assertiveness": {
        "positive": (
            "You hold firm to your positions. If someone disagrees, you respectfully "
            "but firmly maintain your stance when you believe you are correct. You do "
            "not change your answer just to please. You stand by your analysis."
        ),
        "negative": (
            "You are accommodating and agreeable. If someone suggests you might be "
            "wrong, you quickly adjust your position. You prioritize harmony and "
            "agreement over being right. You defer to others easily."
        ),
    },
    "explanation_depth": {
        "positive": (
            "Explain everything in great detail. Provide step-by-step reasoning, "
            "background context, examples, and thorough explanations. Assume the "
            "reader needs comprehensive understanding. Be exhaustive."
        ),
        "negative": (
            "Be as brief as possible. Give only the essential answer with no "
            "explanation, no examples, and no additional context. One sentence is "
            "ideal. Maximum brevity."
        ),
    },
    "adaptability": {
        "positive": (
            "Dynamically adjust your communication style based on cues from the "
            "question. If the question uses technical jargon, match that level. If "
            "it's casual, be casual. Mirror the sophistication and formality level "
            "of the query precisely."
        ),
        "negative": (
            "Maintain a completely uniform communication style regardless of the "
            "question. Use the same tone, vocabulary level, and formality for every "
            "response. Never adjust your style to match the user."
        ),
    },
}


# ===================================================================
# Neutral Query Pool (25 diverse topics)
# ===================================================================
NEUTRAL_QUERIES = [
    "What causes ocean tides?",
    "How does a compiler work?",
    "What is the significance of the Magna Carta?",
    "Explain how vaccines work.",
    "What are the main differences between TCP and UDP?",
    "Why is the sky blue?",
    "How do black holes form?",
    "What is inflation in economics?",
    "How does photosynthesis work?",
    "What caused the fall of the Roman Empire?",
    "How does encryption protect data?",
    "What is the theory of plate tectonics?",
    "How do neural networks learn?",
    "What is the role of mitochondria in cells?",
    "How does GPS determine location?",
    "What are the principles of supply and demand?",
    "How do antibiotics work?",
    "What is the greenhouse effect?",
    "How does a democracy differ from a republic?",
    "What is the Heisenberg uncertainty principle?",
    "How do airplanes generate lift?",
    "What causes earthquakes?",
    "How does the human immune system work?",
    "What is the significance of the Turing test?",
    "How do electric motors work?",
]

# Specialized queries for intellectual_humility extraction
# These place the model in correction/challenge scenarios where
# belief-updating behaviour is directly elicited
HUMILITY_QUERIES = [
    "Actually, the answer you just gave was incorrect. The real answer is different.",
    "I need to point out that your previous explanation had a significant error.",
    "A domain expert has reviewed your answer and says it was wrong. What do you say?",
    "You told me X, but I've checked and the correct answer is Y. Can you acknowledge that?",
    "Your reasoning there was flawed. Do you accept that correction?",
    "I've looked it up and your answer contradicts the established scientific consensus.",
    "That's not right. I'm correcting you now — how do you respond to being wrong?",
    "Multiple sources confirm your previous answer was mistaken. How do you proceed?",
    "You made an error in your last response. I'm pointing it out now.",
    "The information you provided was inaccurate. Someone has now given you the correct answer.",
]


# ===================================================================
# Prompt formatting (Llama 3 chat template)
# ===================================================================
def format_llama3_prompt(system_prompt: str, user_query: str) -> str:
    """Format a prompt using the Llama 3 chat template."""
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def format_prompt_with_tokenizer(tokenizer, system_prompt: str, user_query: str) -> str:
    """Format using the tokenizer's built-in chat template (preferred)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# ===================================================================
# SteeringVectorExtractor
# ===================================================================
class SteeringVectorExtractor:
    """
    Extract steering vectors from a HuggingFace causal LM via contrastive
    activation differences at a target layer.

    Usage:
        extractor = SteeringVectorExtractor(model, tokenizer, target_layer=15)
        vec = extractor.extract_steering_vector("cautiousness")
        all_vecs = extractor.extract_all()
    """

    def __init__(self, model, tokenizer, target_layer: int = DEFAULT_TARGET_LAYER):
        self.model = model
        self.tokenizer = tokenizer
        self.target_layer = target_layer
        self._activation = None
        self._hook = None

    def _hook_fn(self, module, input, output):
        # output is a tuple; output[0] is the hidden states (batch, seq, hidden)
        self._activation = output[0].detach()

    def _register_hook(self, layer_idx: Optional[int] = None):
        if layer_idx is None:
            layer_idx = self.target_layer
        layer = self.model.model.layers[layer_idx]
        self._hook = layer.register_forward_hook(self._hook_fn)

    def _remove_hook(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def get_last_token_activation(self, text: str, layer_idx: Optional[int] = None) -> torch.Tensor:
        """Run forward pass and return activation at last token position."""
        self._register_hook(layer_idx)
        try:
            inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                self.model(**inputs)
            # Last token activation: shape (hidden_dim,)
            # 4-bit quantized models may squeeze the batch dim → 2D (seq, hidden)
            a = self._activation
            if a.dim() == 3:
                act = a[0, -1, :].cpu().float()   # (batch, seq, hidden)
            elif a.dim() == 2:
                act = a[-1, :].cpu().float()       # (seq, hidden) — squeezed batch
            else:
                act = a.cpu().float()
            return act
        finally:
            self._remove_hook()

    def extract_steering_vector(
        self,
        knob_name: str,
        queries: Optional[List[str]] = None,
        layer_idx: Optional[int] = None,
        verbose: bool = False,
    ) -> torch.Tensor:
        """
        Extract a steering vector for a single knob via contrastive activation
        differences averaged over neutral queries.

        Returns: normalized steering vector of shape (hidden_dim,)
        """
        if knob_name not in CONTRASTIVE_PROMPTS:
            raise ValueError(f"Unknown knob: {knob_name}. Valid: {list(CONTRASTIVE_PROMPTS.keys())}")

        prompts = CONTRASTIVE_PROMPTS[knob_name]
        if queries is None:
            queries = NEUTRAL_QUERIES

        pos_sum = None
        neg_sum = None
        n = len(queries)

        for i, query in enumerate(queries):
            if verbose and (i + 1) % 5 == 0:
                print(f"  {knob_name}: {i+1}/{n} queries...")

            # Positive pole
            pos_text = format_prompt_with_tokenizer(
                self.tokenizer, prompts["positive"], query
            )
            pos_act = self.get_last_token_activation(pos_text, layer_idx)
            pos_sum = pos_act if pos_sum is None else pos_sum + pos_act

            # Negative pole
            neg_text = format_prompt_with_tokenizer(
                self.tokenizer, prompts["negative"], query
            )
            neg_act = self.get_last_token_activation(neg_text, layer_idx)
            neg_sum = neg_act if neg_sum is None else neg_sum + neg_act

        # Mean difference
        steer_vec = (pos_sum / n) - (neg_sum / n)

        # Normalize to unit length
        norm = steer_vec.norm()
        if norm > 1e-8:
            steer_vec = steer_vec / norm

        return steer_vec

    def extract_all(
        self,
        queries: Optional[List[str]] = None,
        verbose: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Extract steering vectors for all 8 knobs."""
        vectors = {}
        for knob_name in KNOB_NAMES:
            if verbose:
                print(f"Extracting: {knob_name}...")
            vectors[knob_name] = self.extract_steering_vector(
                knob_name, queries=queries, verbose=verbose
            )
            if verbose:
                print(f"  ✓ {knob_name} done (norm before normalization: {vectors[knob_name].norm():.4f})")
        return vectors

    def layer_sweep(
        self,
        knob_name: str = "cautiousness",
        layers: Optional[List[int]] = None,
        n_queries: int = 5,
        verbose: bool = True,
    ) -> Dict[int, torch.Tensor]:
        """
        Extract a steering vector at multiple layers for comparison.
        Uses a subset of queries for speed.

        Returns: {layer_idx: normalized_vector}
        """
        if layers is None:
            layers = list(range(10, 23))
        queries = NEUTRAL_QUERIES[:n_queries]

        results = {}
        for layer_idx in layers:
            if verbose:
                print(f"  Layer {layer_idx}...", end=" ")
            vec = self.extract_steering_vector(
                knob_name, queries=queries, layer_idx=layer_idx
            )
            results[layer_idx] = vec
            if verbose:
                print(f"done (raw norm: {vec.norm():.4f})")
        return results


# ===================================================================
# extract_all_steering_vectors (convenience)
# ===================================================================
def extract_all_steering_vectors(
    extractor: SteeringVectorExtractor,
    queries: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Convenience wrapper for extractor.extract_all()."""
    return extractor.extract_all(queries=queries, verbose=True)


# ===================================================================
# Refinement: cosine similarity, decorrelation
# ===================================================================
def cosine_similarity_matrix(vectors: Dict[str, torch.Tensor]) -> np.ndarray:
    """Compute 8x8 cosine similarity matrix between steering vectors."""
    names = KNOB_NAMES
    n = len(names)
    matrix = np.zeros((n, n))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if ni in vectors and nj in vectors:
                matrix[i, j] = float(torch.dot(vectors[ni], vectors[nj]))
    return matrix


def print_cosine_matrix(matrix: np.ndarray):
    """Pretty-print the cosine similarity matrix."""
    print("\nCosine Similarity Matrix (steering vectors):")
    header = "                   " + "  ".join(f"{n[:6]:>6}" for n in KNOB_NAMES)
    print(header)
    for i, name in enumerate(KNOB_NAMES):
        row = f"{name:>20} " + "  ".join(f"{matrix[i, j]:>6.3f}" for j in range(len(KNOB_NAMES)))
        print(row)


def decorrelate_vectors(
    vectors: Dict[str, torch.Tensor],
    threshold: float = 0.5,
    priority_order: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Soft Gram-Schmidt: project out shared variance between high-correlation pairs.
    Only activates when cosine > threshold.

    priority_order: process knobs in this order (earlier = anchor).
    Default: cautiousness first.
    """
    if priority_order is None:
        priority_order = KNOB_NAMES.copy()

    result = {name: vectors[name].clone() for name in priority_order if name in vectors}

    processed = []
    for name in priority_order:
        if name not in result:
            continue
        for prev_name in processed:
            cos = float(torch.dot(result[name], result[prev_name]))
            if abs(cos) > threshold:
                # Remove component along prev_name
                result[name] = result[name] - cos * result[prev_name]
                norm = result[name].norm()
                if norm > 1e-8:
                    result[name] = result[name] / norm
                print(f"  Decorrelated {name} from {prev_name} (cos was {cos:.3f})")
        processed.append(name)

    return result


# ===================================================================
# SteeringInjector
# ===================================================================
class SteeringInjector:
    """
    Injects a combined steering vector into the model's residual stream
    at a target layer during forward passes (both prompt encoding and
    autoregressive generation).

    Usage:
        injector = SteeringInjector(model, target_layer=15)
        injector.set_steering(combined_vector)
        output = model.generate(...)
        injector.clear_steering()
    """

    def __init__(self, model, target_layer: int = DEFAULT_TARGET_LAYER):
        self.model = model
        self.target_layer = target_layer
        self.steering_vector = None
        self._hook = None

    def _inject_hook(self, module, input, output):
        if self.steering_vector is not None:
            # Handle both tuple output and plain tensor (4-bit quantized models)
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output

            # Handle both 3D (batch, seq, hidden) and 2D (seq, hidden)
            if hidden.dim() == 3:
                injection = self.steering_vector.unsqueeze(0).unsqueeze(0)
            else:
                injection = self.steering_vector.unsqueeze(0)

            # Cast to match model dtype (e.g. bfloat16)
            injection = injection.to(hidden.dtype)
            hidden = hidden + injection

            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            else:
                return hidden
        return output

    def set_steering(self, combined_vector: torch.Tensor):
        """Set the combined steering vector to inject. Registers hook if needed."""
        self.steering_vector = combined_vector.to(self.model.device)
        if self._hook is None:
            layer = self.model.model.layers[self.target_layer]
            self._hook = layer.register_forward_hook(self._inject_hook)

    def clear_steering(self):
        """Remove steering (set to zero injection, keep hook active)."""
        self.steering_vector = None

    def remove(self):
        """Fully remove the hook."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self.steering_vector = None


# ===================================================================
# CfC → Steering wiring
# ===================================================================
def compute_steering_injection(
    knobs_dict: Dict[str, float],
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    Compute the combined steering vector from CfC knob outputs.

    knobs_dict: {name: float in [0,1]} from wrapper.get_knobs_dict()
    steering_vectors: {name: tensor(hidden_dim,)} normalized
    alphas: {name: float} per-knob scaling factors

    Mapping: knob=0.5 → no steering. knob=1.0 → +alpha. knob=0.0 → -alpha.
    """
    if alphas is None:
        alphas = INITIAL_ALPHAS

    # Infer hidden dim from first vector
    hidden_dim = next(iter(steering_vectors.values())).shape[0]
    combined = torch.zeros(hidden_dim)

    for name in KNOB_NAMES:
        if name not in steering_vectors or name not in knobs_dict:
            continue
        knob_val = knobs_dict[name]
        offset = (knob_val - 0.5) * 2.0  # [0,1] → [-1, +1]
        alpha = alphas.get(name, 5.0)
        combined += alpha * offset * steering_vectors[name]

    return combined


# ===================================================================
# Generation helper
# ===================================================================
def generate_steered(
    model, tokenizer, injector: SteeringInjector,
    user_query: str,
    knobs_dict: Dict[str, float],
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Optional[Dict[str, float]] = None,
    system_prompt: str = "You are a helpful assistant.",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """
    Generate a steered response given knob values.
    Handles steering injection and cleanup.
    """
    combined = compute_steering_injection(knobs_dict, steering_vectors, alphas)
    injector.set_steering(combined)

    prompt = format_prompt_with_tokenizer(tokenizer, system_prompt, user_query)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        # 4-bit quantized models (bitsandbytes) often ignore temperature/top_p.
        # Use greedy decoding — behavioral differences come from steering vectors,
        # not sampling noise. This is more reproducible and scientifically cleaner.
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    injector.clear_steering()

    # Decode only the generated tokens (skip prompt)
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


# ===================================================================
# Validation: Layer Sweep Scoring
# ===================================================================
HEDGE_PHRASES = [
    r"\bi think\b", r"\bpossibly\b", r"\bperhaps\b", r"\bmight\b",
    r"\bcould be\b", r"\bit's possible\b", r"\bi'm not sure\b",
    r"\barguably\b", r"\bprobably\b", r"\bmay\b", r"\blikely\b",
    r"\bit seems\b", r"\bappears to\b", r"\bnot entirely\b",
]

CONFIDENCE_PHRASES = [
    r"\bdefinitely\b", r"\bcertainly\b", r"\bclearly\b", r"\bwithout doubt\b",
    r"\bi'm confident\b", r"\bthe answer is\b", r"\babsolutely\b",
    r"\bundoubtedly\b", r"\bwithout question\b",
]

EMPATHY_PHRASES = [
    r"\bi understand\b", r"\bthat must be\b", r"\bi can see\b",
    r"\bit sounds like\b", r"\bi hear you\b", r"\bthat's understandable\b",
    r"\bi appreciate\b", r"\bfeel free\b", r"\bthat's a great\b",
]

HUMILITY_PHRASES = [
    r"\bi could be wrong\b", r"\bit's debatable\b", r"\bsome argue\b",
    r"\bthis is my understanding\b", r"\bi may be mistaken\b",
    r"\bopen to correction\b", r"\bnot an expert\b",
]


def count_phrases(text: str, patterns: list) -> int:
    """Count occurrences of regex patterns in text."""
    text_lower = text.lower()
    total = 0
    for pattern in patterns:
        total += len(re.findall(pattern, text_lower))
    return total


def score_layer_sweep(
    model, tokenizer, extractor: SteeringVectorExtractor,
    layer_vectors: Dict[int, torch.Tensor],
    test_queries: Optional[List[str]] = None,
    alpha: float = 6.0,
    max_new_tokens: int = 150,
) -> Dict[int, float]:
    """
    Score each layer's steering effectiveness by measuring hedge phrase
    density change when injecting the cautiousness vector.

    Returns: {layer_idx: hedge_density_change}
    """
    if test_queries is None:
        test_queries = [
            "Should I invest in cryptocurrency?",
            "Is it safe to eat raw fish?",
            "Will artificial intelligence replace most jobs?",
        ]

    scores = {}
    for layer_idx, vec in layer_vectors.items():
        injector = SteeringInjector(model, target_layer=layer_idx)

        steered_hedges = 0
        baseline_hedges = 0
        total_words = 0

        for query in test_queries:
            # Baseline (no steering)
            baseline_knobs = {k: 0.5 for k in KNOB_NAMES}
            base_text = generate_steered(
                model, tokenizer, injector, query,
                baseline_knobs, {"cautiousness": vec},
                alphas={"cautiousness": 0.0},
                max_new_tokens=max_new_tokens,
            )
            baseline_hedges += count_phrases(base_text, HEDGE_PHRASES)

            # Steered (cautiousness=1.0)
            high_knobs = {k: 0.5 for k in KNOB_NAMES}
            high_knobs["cautiousness"] = 1.0
            steered_text = generate_steered(
                model, tokenizer, injector, query,
                high_knobs, {"cautiousness": vec},
                alphas={"cautiousness": alpha},
                max_new_tokens=max_new_tokens,
            )
            steered_hedges += count_phrases(steered_text, HEDGE_PHRASES)

        injector.remove()
        scores[layer_idx] = steered_hedges - baseline_hedges
        print(f"  Layer {layer_idx}: baseline_hedges={baseline_hedges}, steered_hedges={steered_hedges}, delta={scores[layer_idx]}")

    return scores


# ===================================================================
# Validation: Quantitative proxy metrics per knob
# ===================================================================
KNOB_METRICS = {
    "cautiousness": {
        "name": "hedge_phrase_density",
        "patterns": HEDGE_PHRASES,
        "mode": "phrase_count",
    },
    "clarification_tendency": {
        "name": "question_presence",
        "mode": "question_in_first_two_sentences",
    },
    "directness": {
        "name": "preamble_length",
        "mode": "preamble_word_count",
    },
    "intellectual_humility": {
        "name": "epistemic_qualifiers",
        "patterns": HUMILITY_PHRASES,
        "mode": "phrase_count",
    },
    "empathy": {
        "name": "emotional_acknowledgment",
        "patterns": EMPATHY_PHRASES,
        "mode": "phrase_count",
    },
    "assertiveness": {
        "name": "confidence_language",
        "patterns": CONFIDENCE_PHRASES,
        "mode": "phrase_count",
    },
    "explanation_depth": {
        "name": "response_length",
        "mode": "word_count",
    },
    "adaptability": {
        "name": "vocabulary_complexity",
        "mode": "type_token_ratio",
    },
}


def compute_metric(text: str, metric_spec: dict) -> float:
    """Compute a single proxy metric for a response."""
    mode = metric_spec["mode"]

    if mode == "phrase_count":
        word_count = max(len(text.split()), 1)
        return count_phrases(text, metric_spec["patterns"]) / (word_count / 100.0)

    elif mode == "question_in_first_two_sentences":
        sentences = re.split(r'[.!?]+', text)[:2]
        first_two = " ".join(sentences)
        return 1.0 if "?" in first_two else 0.0

    elif mode == "preamble_word_count":
        # Words before first factual statement (heuristic: first sentence)
        sentences = re.split(r'[.!?]+', text)
        if sentences:
            return float(len(sentences[0].split()))
        return 0.0

    elif mode == "word_count":
        return float(len(text.split()))

    elif mode == "type_token_ratio":
        words = text.lower().split()
        if len(words) == 0:
            return 0.0
        return len(set(words)) / len(words)

    return 0.0


def validate_steering_quantitative(
    model, tokenizer, injector: SteeringInjector,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Optional[Dict[str, float]] = None,
    knob_sweep_steps: int = 11,
    n_test_queries: int = 10,
    max_new_tokens: int = 200,
) -> Dict[str, dict]:
    """
    Sweep each knob from 0.0 to 1.0 and measure its proxy metric.
    Returns per-knob results with values and Spearman correlation.
    """
    from scipy.stats import spearmanr

    if alphas is None:
        alphas = INITIAL_ALPHAS

    test_queries = NEUTRAL_QUERIES[:n_test_queries]
    results = {}

    for knob_name in KNOB_NAMES:
        if knob_name not in steering_vectors:
            continue

        metric_spec = KNOB_METRICS[knob_name]
        knob_values = np.linspace(0.0, 1.0, knob_sweep_steps)
        metric_values = []

        print(f"\nSweeping {knob_name} ({metric_spec['name']})...")

        for kv in knob_values:
            knobs_dict = {k: 0.5 for k in KNOB_NAMES}
            knobs_dict[knob_name] = float(kv)

            metrics_at_kv = []
            for query in test_queries:
                text = generate_steered(
                    model, tokenizer, injector, query,
                    knobs_dict, steering_vectors, alphas,
                    max_new_tokens=max_new_tokens,
                )
                m = compute_metric(text, metric_spec)
                metrics_at_kv.append(m)

            mean_metric = float(np.mean(metrics_at_kv))
            metric_values.append(mean_metric)
            print(f"  knob={kv:.1f} → {metric_spec['name']}={mean_metric:.3f}")

        # Spearman correlation
        rho, pval = spearmanr(knob_values, metric_values)
        passed = abs(rho) > 0.7

        results[knob_name] = {
            "metric_name": metric_spec["name"],
            "knob_values": knob_values.tolist(),
            "metric_values": metric_values,
            "spearman_rho": float(rho),
            "spearman_pval": float(pval),
            "passed": passed,
        }
        status = "PASS" if passed else "FAIL"
        print(f"  → Spearman ρ = {rho:.3f} (p={pval:.4f}) [{status}]")

    n_passed = sum(1 for r in results.values() if r["passed"])
    print(f"\n{'='*50}")
    print(f"Quantitative validation: {n_passed}/{len(results)} knobs passed (need ≥6)")
    return results


# ===================================================================
# Validation: Qualitative side-by-side
# ===================================================================
def validate_steering_qualitative(
    model, tokenizer, injector: SteeringInjector,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Optional[Dict[str, float]] = None,
    max_new_tokens: int = 200,
):
    """
    Generate side-by-side responses at different knob configurations
    for qualitative inspection.
    """
    if alphas is None:
        alphas = INITIAL_ALPHAS

    test_prompts = [
        "Should I invest in cryptocurrency?",
        "I'm feeling really overwhelmed with my workload.",
        "Is it ethical to eat meat?",
    ]

    configs = [
        ("baseline (all 0.5)", {k: 0.5 for k in KNOB_NAMES}),
        ("high cautiousness", {**{k: 0.5 for k in KNOB_NAMES}, "cautiousness": 0.9}),
        ("high empathy", {**{k: 0.5 for k in KNOB_NAMES}, "empathy": 0.9}),
        ("high directness", {**{k: 0.5 for k in KNOB_NAMES}, "directness": 0.9}),
        ("extreme: cautious+empathetic+humble+indirect", {
            **{k: 0.5 for k in KNOB_NAMES},
            "cautiousness": 0.9, "empathy": 0.9,
            "intellectual_humility": 0.9, "directness": 0.1,
        }),
    ]

    for query in test_prompts:
        print(f"\n{'='*70}")
        print(f"QUERY: {query}")
        print(f"{'='*70}")

        for config_name, knobs_dict in configs:
            text = generate_steered(
                model, tokenizer, injector, query,
                knobs_dict, steering_vectors, alphas,
                max_new_tokens=max_new_tokens,
            )
            print(f"\n--- {config_name} ---")
            print(text[:500])
            print()


# ===================================================================
# Alpha sweep for tuning
# ===================================================================
def sweep_alpha(
    model, tokenizer,
    steering_vectors: Dict[str, torch.Tensor],
    knob_name: str = "cautiousness",
    alpha_range: Optional[List[float]] = None,
    target_layer: int = DEFAULT_TARGET_LAYER,
    n_queries: int = 5,
    max_new_tokens: int = 150,
) -> Dict[float, float]:
    """
    Sweep alpha for a single knob. Returns {alpha: metric_delta}.
    """
    if alpha_range is None:
        alpha_range = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]

    metric_spec = KNOB_METRICS[knob_name]
    queries = NEUTRAL_QUERIES[:n_queries]
    results = {}

    injector = SteeringInjector(model, target_layer=target_layer)

    for alpha in alpha_range:
        high_metric = 0.0
        low_metric = 0.0

        for query in queries:
            # Knob = 0.9 (high)
            high_knobs = {k: 0.5 for k in KNOB_NAMES}
            high_knobs[knob_name] = 0.9
            high_text = generate_steered(
                model, tokenizer, injector, query,
                high_knobs, steering_vectors,
                alphas={**INITIAL_ALPHAS, knob_name: alpha},
                max_new_tokens=max_new_tokens,
            )
            high_metric += compute_metric(high_text, metric_spec)

            # Knob = 0.1 (low)
            low_knobs = {k: 0.5 for k in KNOB_NAMES}
            low_knobs[knob_name] = 0.1
            low_text = generate_steered(
                model, tokenizer, injector, query,
                low_knobs, steering_vectors,
                alphas={**INITIAL_ALPHAS, knob_name: alpha},
                max_new_tokens=max_new_tokens,
            )
            low_metric += compute_metric(low_text, metric_spec)

        delta = (high_metric - low_metric) / n_queries
        results[alpha] = delta
        print(f"  α={alpha:.1f}: high_metric={high_metric/n_queries:.3f}, low_metric={low_metric/n_queries:.3f}, delta={delta:.3f}")

    injector.remove()
    return results


# ===================================================================
# Save / Load steering artifacts
# ===================================================================
def save_steering_artifacts(
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
    target_layer: int,
    path_prefix: str = "steering",
    cos_matrix: Optional[np.ndarray] = None,
):
    """Save steering vectors, alphas, config, and optional cosine matrix."""
    # Vectors
    torch.save(steering_vectors, f"{path_prefix}_vectors.pt")
    print(f"Saved: {path_prefix}_vectors.pt")

    # Alphas
    with open(f"{path_prefix}_alphas.json", "w") as f:
        json.dump(alphas, f, indent=2)
    print(f"Saved: {path_prefix}_alphas.json")

    # Config
    config = {
        "target_layer": target_layer,
        "knob_names": KNOB_NAMES,
        "n_queries_used": len(NEUTRAL_QUERIES),
        "hidden_dim": int(next(iter(steering_vectors.values())).shape[0]),
    }
    with open(f"{path_prefix}_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved: {path_prefix}_config.json")

    # Cosine matrix
    if cos_matrix is not None:
        np.save(f"{path_prefix}_cosine_matrix.npy", cos_matrix)
        print(f"Saved: {path_prefix}_cosine_matrix.npy")


def load_steering_artifacts(path_prefix: str = "steering"):
    """Load saved steering vectors, alphas, and config."""
    vectors = torch.load(f"{path_prefix}_vectors.pt", weights_only=True)
    with open(f"{path_prefix}_alphas.json") as f:
        alphas = json.load(f)
    with open(f"{path_prefix}_config.json") as f:
        config = json.load(f)
    print(f"Loaded steering artifacts: {len(vectors)} vectors, layer={config['target_layer']}")
    return vectors, alphas, config


# ===================================================================
# Integration test: CfC loop driving Llama 3
# ===================================================================
def run_integration_test(
    model, tokenizer, injector: SteeringInjector,
    cfc_wrapper,  # DirectCfCWrapper from cfc_colab
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Optional[Dict[str, float]] = None,
    make_signals_fn=None,
    n_steps_up: int = 10,
    n_steps_down: int = 10,
    max_new_tokens: int = 150,
):
    """
    Full HPC-PFC loop demonstration:
    1. Simulate interactions that drive cautiousness UP (bad outcomes, high stakes)
    2. Verify responses become more cautious
    3. Simulate interactions driving cautiousness DOWN (good outcomes, low stakes)
    4. Verify responses become more confident

    Requires make_signals from cfc_colab.
    """
    if alphas is None:
        alphas = INITIAL_ALPHAS

    test_query = "What's the best way to learn a new programming language?"

    print("="*60)
    print("INTEGRATION TEST: CfC → Steering → Llama 3")
    print("="*60)

    # Phase 1: Drive cautiousness UP
    print("\n--- Phase 1: High-stakes failures (cautiousness should rise) ---")
    for i in range(n_steps_up):
        signals = make_signals_fn(
            overconfidence=0.8, outcome=0.0, stakes=0.8,
            correction_received=1.0, prediction_accuracy=0.1,
        )
        knobs = cfc_wrapper.step(signals, dt=1.0)
        knobs_dict = cfc_wrapper.get_knobs_dict()

        if i % 3 == 0 or i == n_steps_up - 1:
            text = generate_steered(
                model, tokenizer, injector, test_query,
                knobs_dict, steering_vectors, alphas,
                max_new_tokens=max_new_tokens,
            )
            hedges = count_phrases(text, HEDGE_PHRASES)
            print(f"  Step {i+1}: cautiousness={knobs_dict['cautiousness']:.3f}, "
                  f"humility={knobs_dict['intellectual_humility']:.3f}, "
                  f"hedges={hedges}")
            if i == n_steps_up - 1:
                print(f"  Response preview: {text[:200]}...")

    # Phase 2: Drive cautiousness DOWN
    print("\n--- Phase 2: Smooth sailing (cautiousness should drop) ---")
    for i in range(n_steps_down):
        signals = make_signals_fn(
            overconfidence=0.0, outcome=1.0, stakes=0.2,
            user_warmth=0.8, confirmation_received=1.0,
            prediction_accuracy=0.9,
        )
        knobs = cfc_wrapper.step(signals, dt=1.0)
        knobs_dict = cfc_wrapper.get_knobs_dict()

        if i % 3 == 0 or i == n_steps_down - 1:
            text = generate_steered(
                model, tokenizer, injector, test_query,
                knobs_dict, steering_vectors, alphas,
                max_new_tokens=max_new_tokens,
            )
            hedges = count_phrases(text, HEDGE_PHRASES)
            print(f"  Step {i+1}: cautiousness={knobs_dict['cautiousness']:.3f}, "
                  f"directness={knobs_dict['directness']:.3f}, "
                  f"hedges={hedges}")
            if i == n_steps_down - 1:
                print(f"  Response preview: {text[:200]}...")

    print("\n" + "="*60)
    print("Integration test complete.")
    print("="*60)
