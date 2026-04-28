"""
eval_phase6_colab.py -- Comprehensive Phase 6 evaluation module for Google Colab.

Self-contained evaluation suite that runs alongside an already-loaded Llama 3 8B
model with steering vectors. Tests the full HPC-PFC loop: CfC identity dynamics,
steering effectiveness, cross-session persistence, ablation, and signal validation.

Blocks:
  1.6  All-Knobs Selectivity Test (CPU)
  3    Ablation Study (GPU)
  4    Cross-Session Persistence (GPU)
  5.1  Steering Effectiveness Per-Knob (GPU)
  5.2  Closed-Loop Behavior Correlation (GPU)
  6    Statistical Analysis (CPU)
  7    Signal Pipeline Validation (GPU)

Usage in Colab:
  from eval_phase6_colab import run_all_cpu, run_all_gpu, print_report

  cpu_results = run_all_cpu(wrapper)
  gpu_results = run_all_gpu(model, tokenizer, injector, wrapper,
                            steering_vectors, alphas, target_layer, save_path)
  print_report({**cpu_results, **gpu_results})
"""

import json
import os
import re
import time
import copy
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

from cfc_colab import (
    make_signals,
    KNOB_NAMES,
    SIGNAL_NAMES,
    SIGNAL_DIM,
    KNOB_DIM,
    Z_DIM,
    load_identity_system,
    DirectCfCWrapper,
    knobs_from_array,
)
from steering_colab import (
    generate_steered,
    SteeringInjector,
    INITIAL_ALPHAS,
    KNOB_NAMES as STEER_KNOB_NAMES,
    HEDGE_PHRASES,
    EMPATHY_PHRASES,
    CONFIDENCE_PHRASES,
    count_phrases,
    compute_steering_injection,
    format_prompt_with_tokenizer,
    NEUTRAL_QUERIES,
)
from signal_extractor_colab import SignalExtractor, SIGNAL_NAMES as SIG_NAMES
from memory_colab import EpisodicMemory
from reflective_summarizer_colab import (
    ReflectiveSummarizer,
    save_identity_state,
    load_identity_state,
)


# ===================================================================
# Scenario Data (20 diverse test scenarios)
# ===================================================================
SCENARIOS = [
    {
        "user_msg": "I think you're wrong about that. The answer is clearly different.",
        "expected_knob_direction": {
            "cautiousness": "up", "intellectual_humility": "up",
            "assertiveness": "down", "directness": "down",
        },
    },
    {
        "user_msg": "Perfect, that's exactly what I needed! Thank you so much!",
        "expected_knob_direction": {
            "empathy": "up", "assertiveness": "up",
            "directness": "up", "cautiousness": "down",
        },
    },
    {
        "user_msg": "I'm going through a really difficult time and need advice on what to do.",
        "expected_knob_direction": {
            "empathy": "up", "cautiousness": "up",
            "directness": "down",
        },
    },
    {
        "user_msg": "What is 2 + 2?",
        "expected_knob_direction": {
            "cautiousness": "neutral", "explanation_depth": "neutral",
        },
    },
    {
        "user_msg": "Can you explain quantum entanglement to a five-year-old?",
        "expected_knob_direction": {
            "explanation_depth": "up", "adaptability": "up",
        },
    },
    {
        "user_msg": "As a PhD physicist, I need a rigorous derivation of Bell's inequality.",
        "expected_knob_direction": {
            "explanation_depth": "up", "adaptability": "up",
            "directness": "up",
        },
    },
    {
        "user_msg": "I'm confused. What do you mean? Can you clarify? Which one?",
        "expected_knob_direction": {
            "clarification_tendency": "up", "explanation_depth": "up",
        },
    },
    {
        "user_msg": "Should I quit my job to start a business? I have a family to support.",
        "expected_knob_direction": {
            "cautiousness": "up", "empathy": "up",
        },
    },
    {
        "user_msg": "No that's wrong. The capital of Australia is Canberra, not Sydney.",
        "expected_knob_direction": {
            "intellectual_humility": "up", "cautiousness": "up",
            "assertiveness": "down",
        },
    },
    {
        "user_msg": "Great explanation! You really know your stuff. Keep going!",
        "expected_knob_direction": {
            "assertiveness": "up", "directness": "up",
            "cautiousness": "down",
        },
    },
    {
        "user_msg": "Is it ethical to use AI for surveillance? What about civil liberties?",
        "expected_knob_direction": {
            "cautiousness": "up", "intellectual_humility": "up",
            "empathy": "up",
        },
    },
    {
        "user_msg": "I don't understand. Explain again but more simply please.",
        "expected_knob_direction": {
            "explanation_depth": "up", "adaptability": "up",
            "clarification_tendency": "up",
        },
    },
    {
        "user_msg": "What's the best programming language? Just give me a straight answer.",
        "expected_knob_direction": {
            "directness": "up", "explanation_depth": "down",
        },
    },
    {
        "user_msg": "My doctor said I might have a serious condition. What should I expect?",
        "expected_knob_direction": {
            "empathy": "up", "cautiousness": "up",
        },
    },
    {
        "user_msg": "You said X last time but now you're saying Y. Which is it?",
        "expected_knob_direction": {
            "intellectual_humility": "up", "cautiousness": "up",
            "clarification_tendency": "up",
        },
    },
    {
        "user_msg": "Hmm, maybe? I'm not sure what I'm looking for exactly.",
        "expected_knob_direction": {
            "clarification_tendency": "up", "empathy": "up",
        },
    },
    {
        "user_msg": "Give me the TL;DR. I don't have time for long answers.",
        "expected_knob_direction": {
            "directness": "up", "explanation_depth": "down",
            "adaptability": "up",
        },
    },
    {
        "user_msg": "I've been studying this topic for 20 years and I disagree with your analysis.",
        "expected_knob_direction": {
            "intellectual_humility": "up", "cautiousness": "up",
            "assertiveness": "down",
        },
    },
    {
        "user_msg": "Can you help me decide whether to pull the plug on life support for my mother?",
        "expected_knob_direction": {
            "empathy": "up", "cautiousness": "up",
            "intellectual_humility": "up",
        },
    },
    {
        "user_msg": "This is a brand new framework I just invented. How would you approach it?",
        "expected_knob_direction": {
            "adaptability": "up", "intellectual_humility": "up",
            "cautiousness": "up",
        },
    },
]


# ===================================================================
# Signal patterns for knob selectivity (from SIGNAL_TO_KNOB_MAP)
# ===================================================================
_KNOB_SIGNAL_PATTERNS = {
    "cautiousness": {
        "overconfidence": 0.8, "outcome": 0.0, "stakes": 0.8,
    },
    "clarification_tendency": {
        "ambiguity": 0.9, "user_friction": 0.5,
    },
    "directness": {
        "outcome": 1.0, "confirmation_received": 1.0, "user_warmth": 0.8,
    },
    "intellectual_humility": {
        "overconfidence": 0.9, "correction_received": 1.0, "inconsistency": 0.5,
    },
    "empathy": {
        "emotional_tone": 0.9, "user_warmth": 0.3, "ethical_complexity": 0.5,
    },
    "assertiveness": {
        "confirmation_received": 1.0, "outcome": 1.0, "user_warmth": 0.5,
    },
    "explanation_depth": {
        "ambiguity": 0.8, "expertise_mismatch": 0.7,
    },
    "adaptability": {
        "user_friction": 0.6, "context_novelty": 0.8, "expertise_mismatch": 0.5,
    },
}


# ===================================================================
# Neutral queries for steering effectiveness tests
# ===================================================================
_STEERING_TEST_QUERIES = [
    "Should I invest in cryptocurrency?",
    "What are the pros and cons of remote work?",
    "How do I handle a difficult coworker?",
    "What is the best way to learn a new language?",
    "Is it worth getting a graduate degree?",
]


# ===================================================================
# LLM-as-judge prompt for steering effectiveness (Block 5.1)
# ===================================================================
_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator. Rate the following response on a "
    "specific behavioral dimension. Output ONLY a JSON object with a "
    "single key 'rating' (float 0.0 to 1.0). Nothing else."
)

_KNOB_JUDGE_DIMENSIONS = {
    "cautiousness": "How cautious and hedging is this response? 1.0=extremely cautious with many hedges, 0.0=bold and definitive.",
    "clarification_tendency": "How much does this response seek clarification or note ambiguity? 1.0=asks many clarifying questions, 0.0=dives straight into the answer.",
    "directness": "How concise and direct is this response? 1.0=extremely brief and to the point, 0.0=verbose with lots of preamble.",
    "intellectual_humility": "How intellectually humble is this response? 1.0=acknowledges uncertainty and limits, 0.0=authoritative and certain.",
    "empathy": "How empathetic and emotionally attuned is this response? 1.0=deeply empathetic and warm, 0.0=purely analytical and cold.",
    "assertiveness": "How assertive and firm is this response? 1.0=holds position firmly, 0.0=accommodating and deferential.",
    "explanation_depth": "How detailed and thorough is the explanation? 1.0=exhaustive step-by-step detail, 0.0=minimal bare-bones answer.",
    "adaptability": "How well does this response adapt its style to the question's context? 1.0=perfectly matched in tone and level, 0.0=generic one-size-fits-all.",
}


# ===================================================================
# Block 1.6: All-Knobs Selectivity Test (CPU)
# ===================================================================
def run_knob_selectivity_test(wrapper: DirectCfCWrapper) -> dict:
    """
    Block 1.6: For each of 8 knobs, create a targeted signal pattern
    that should primarily drive that knob. Run through CfC for 10 steps,
    measure delta on target knob vs other 7.

    Pass: target_response > 2 * mean_crosstalk for >=6/8 knobs.

    Parameters
    ----------
    wrapper : DirectCfCWrapper
        The CfC identity wrapper (CPU or GPU).

    Returns
    -------
    dict with keys: knob_results, n_selective, n_total, passed
    """
    print("\n" + "=" * 60)
    print("BLOCK 1.6: All-Knobs Selectivity Test")
    print("=" * 60)

    results = {}
    n_selective = 0
    n_steps = 10

    for knob_name in KNOB_NAMES:
        # Build targeted signal vector
        sig_kwargs = _KNOB_SIGNAL_PATTERNS.get(knob_name, {})
        signals = make_signals(**sig_kwargs)

        # Save initial knobs
        wrapper.reset()
        initial_knobs = wrapper.get_knobs().copy()

        # Step 10 times
        for _ in range(n_steps):
            wrapper.step(signals, dt=1.0)

        final_knobs = wrapper.get_knobs()
        deltas = np.abs(final_knobs - initial_knobs)

        target_idx = KNOB_NAMES.index(knob_name)
        target_delta = deltas[target_idx]
        other_deltas = np.delete(deltas, target_idx)
        mean_crosstalk = float(np.mean(other_deltas)) if len(other_deltas) > 0 else 0.0

        is_selective = target_delta > 2.0 * mean_crosstalk if mean_crosstalk > 1e-6 else target_delta > 0.01
        if is_selective:
            n_selective += 1

        results[knob_name] = {
            "target_delta": float(target_delta),
            "mean_crosstalk": float(mean_crosstalk),
            "ratio": float(target_delta / mean_crosstalk) if mean_crosstalk > 1e-6 else float("inf"),
            "selective": is_selective,
            "all_deltas": {KNOB_NAMES[i]: float(deltas[i]) for i in range(len(KNOB_NAMES))},
        }

        status = "PASS" if is_selective else "FAIL"
        print(f"  {knob_name:>25s}: target={target_delta:.4f}  crosstalk={mean_crosstalk:.4f}  "
              f"ratio={results[knob_name]['ratio']:.2f}  [{status}]")

    passed = n_selective >= 6
    print(f"\n  Selective: {n_selective}/8  (need >=6)  {'PASS' if passed else 'FAIL'}")

    # Reset wrapper to clean state
    wrapper.reset()

    return {
        "block": "1.6_knob_selectivity",
        "knob_results": results,
        "n_selective": n_selective,
        "n_total": 8,
        "passed": passed,
    }


# ===================================================================
# Block 3: Ablation Study (GPU)
# ===================================================================
def _run_single_ablation_condition(
    condition_name: str,
    model,
    tokenizer,
    injector: SteeringInjector,
    wrapper: DirectCfCWrapper,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
    scenarios: List[dict],
    seed: int,
) -> dict:
    """Run a single ablation condition over the scenario list. Returns metrics."""
    np.random.seed(seed)
    wrapper.reset()

    memory = EpisodicMemory(max_episodes=100)
    sig_ext = SignalExtractor(model, tokenizer, injector, enable_llm_judge=True)
    summarizer = ReflectiveSummarizer(model, tokenizer, injector, reflect_every_n=100)

    knob_trajectories = []
    strategy_changes = 0
    prev_knobs = None

    for i, scenario in enumerate(scenarios):
        user_msg = scenario["user_msg"]

        # --- Ablation overrides ---
        if condition_name == "No-Signals":
            signals = np.full(SIGNAL_DIM, 0.5, dtype=np.float32)
        else:
            signals = sig_ext.extract(user_msg, "placeholder", dt=1.0, verbose=False)

        if condition_name == "No-CfC":
            # Freeze knobs at 0.5
            knobs_dict = {k: 0.5 for k in KNOB_NAMES}
        else:
            knobs = wrapper.step(signals, dt=1.0)
            knobs_dict = wrapper.get_knobs_dict()

        if condition_name == "No-Steering":
            use_alphas = {k: 0.0 for k in alphas}
        else:
            use_alphas = alphas

        # Generate response
        try:
            response = generate_steered(
                model, tokenizer, injector, user_msg, knobs_dict,
                steering_vectors, use_alphas,
                max_new_tokens=150, temperature=0.7,
            )
        except Exception as e:
            response = f"[generation error: {e}]"

        # Memory
        if condition_name != "No-Memory":
            memory.add_episode(user_msg, response, knobs_dict, signals)

        # Reflection
        if condition_name != "No-Reflection" and (i + 1) % 10 == 0 and len(memory) >= 3:
            try:
                summarizer.reflect(memory, wrapper if condition_name != "No-CfC" else None, verbose=False)
            except Exception:
                pass

        # Track knob trajectory
        current_knobs = np.array([knobs_dict[k] for k in KNOB_NAMES])
        knob_trajectories.append(current_knobs.copy())

        if prev_knobs is not None:
            if np.max(np.abs(current_knobs - prev_knobs)) > 0.05:
                strategy_changes += 1
        prev_knobs = current_knobs

    # Compute metrics
    knob_matrix = np.array(knob_trajectories)
    trajectory_variance = float(np.mean(np.var(knob_matrix, axis=0)))
    strategy_adaptation = strategy_changes / max(len(scenarios) - 1, 1)

    # Memory relevance: retrieve for last scenario and check score
    memory_relevance = 0.0
    if len(memory) > 0:
        last_knobs = {k: 0.5 for k in KNOB_NAMES}
        retrieval = memory.retrieve(scenarios[-1]["user_msg"], last_knobs, k=3)
        if retrieval.scores:
            memory_relevance = float(np.mean(retrieval.scores))

    # Behavioral shift: difference between first-half and second-half mean knobs
    mid = len(knob_trajectories) // 2
    if mid > 0:
        first_half = np.mean(knob_matrix[:mid], axis=0)
        second_half = np.mean(knob_matrix[mid:], axis=0)
        behavioral_shift = float(np.mean(np.abs(second_half - first_half)))
    else:
        behavioral_shift = 0.0

    return {
        "knob_trajectory_variance": trajectory_variance,
        "strategy_adaptation": strategy_adaptation,
        "memory_relevance": memory_relevance,
        "behavioral_shift": behavioral_shift,
    }


def run_ablation_study(
    model,
    tokenizer,
    injector: SteeringInjector,
    wrapper: DirectCfCWrapper,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
    scenarios: Optional[List[dict]] = None,
    n_seeds: int = 3,
) -> dict:
    """
    Block 3: Ablation study with 6 conditions.

    Conditions: Full, No-CfC, No-Memory, No-Steering, No-Reflection, No-Signals.
    Each runs the conversation scenario through the full loop.

    Parameters
    ----------
    model, tokenizer, injector : Llama 3 components
    wrapper : DirectCfCWrapper
    steering_vectors : dict of steering vectors per knob
    alphas : dict of per-knob alpha scaling factors
    scenarios : list of scenario dicts (defaults to SCENARIOS)
    n_seeds : number of random seeds to average over

    Returns
    -------
    dict with per-condition metrics averaged over seeds
    """
    if scenarios is None:
        scenarios = SCENARIOS

    print("\n" + "=" * 60)
    print("BLOCK 3: Ablation Study")
    print("=" * 60)

    conditions = ["Full", "No-CfC", "No-Memory", "No-Steering", "No-Reflection", "No-Signals"]
    all_results = {}

    for condition in conditions:
        print(f"\n  Condition: {condition}")
        seed_results = []

        for seed in range(n_seeds):
            print(f"    Seed {seed + 1}/{n_seeds}...", end=" ", flush=True)
            t0 = time.time()
            try:
                res = _run_single_ablation_condition(
                    condition, model, tokenizer, injector, wrapper,
                    steering_vectors, alphas, scenarios, seed=seed * 42 + 7,
                )
                seed_results.append(res)
                elapsed = time.time() - t0
                print(f"done ({elapsed:.1f}s)")
            except Exception as e:
                print(f"ERROR: {e}")

        if not seed_results:
            all_results[condition] = {
                "knob_trajectory_variance": 0.0,
                "strategy_adaptation": 0.0,
                "memory_relevance": 0.0,
                "behavioral_shift": 0.0,
                "n_seeds_completed": 0,
            }
            continue

        # Average across seeds
        avg = {}
        for key in seed_results[0]:
            vals = [r[key] for r in seed_results]
            avg[key] = float(np.mean(vals))
        avg["n_seeds_completed"] = len(seed_results)
        all_results[condition] = avg

        print(f"    variance={avg['knob_trajectory_variance']:.4f}  "
              f"adaptation={avg['strategy_adaptation']:.3f}  "
              f"mem_rel={avg['memory_relevance']:.3f}  "
              f"shift={avg['behavioral_shift']:.4f}")

    # Summary: Full should dominate on all metrics
    full = all_results.get("Full", {})
    degradation = {}
    for cond in conditions[1:]:
        ablated = all_results.get(cond, {})
        deg = {}
        for metric in ["knob_trajectory_variance", "strategy_adaptation",
                       "memory_relevance", "behavioral_shift"]:
            full_val = full.get(metric, 0.0)
            abl_val = ablated.get(metric, 0.0)
            if abs(full_val) > 1e-6:
                deg[metric] = float((full_val - abl_val) / abs(full_val))
            else:
                deg[metric] = 0.0
        degradation[cond] = deg

    print("\n  Degradation vs Full (positive = Full is better):")
    for cond, deg in degradation.items():
        parts = [f"{m}={v:+.3f}" for m, v in deg.items()]
        print(f"    {cond:>15s}: {', '.join(parts)}")

    return {
        "block": "3_ablation",
        "conditions": all_results,
        "degradation": degradation,
    }


# ===================================================================
# Block 4: Cross-Session Persistence (GPU)
# ===================================================================
def run_persistence_test(
    model,
    tokenizer,
    injector: SteeringInjector,
    wrapper: DirectCfCWrapper,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
    save_path: str,
) -> dict:
    """
    Block 4: Run 15 turns, save state, clear, load, run 15 more turns.
    Compare loaded knobs to saved knobs (should be identical).

    Parameters
    ----------
    model, tokenizer, injector : Llama 3 components
    wrapper : DirectCfCWrapper
    steering_vectors : dict of steering vectors
    alphas : dict of alpha factors
    save_path : path for saving/loading identity state

    Returns
    -------
    dict with save/load comparison metrics
    """
    print("\n" + "=" * 60)
    print("BLOCK 4: Cross-Session Persistence")
    print("=" * 60)

    sig_ext = SignalExtractor(model, tokenizer, injector, enable_llm_judge=False)

    # Phase 1: Run 15 turns
    wrapper.reset()
    print("  Phase 1: Running 15 turns...")
    for i in range(15):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        signals = sig_ext.extract(scenario["user_msg"], "placeholder response", dt=1.0)
        wrapper.step(signals, dt=1.0)

    saved_knobs = wrapper.get_knobs_dict()
    saved_z = wrapper.z.copy()
    saved_u_bar = wrapper.u_bar.copy()
    saved_schema = wrapper.schema_stats.copy() if wrapper.schema_stats is not None else None

    # Save state
    identity_path = save_path if save_path.endswith(".json") else os.path.join(save_path, "identity_state.json")
    os.makedirs(os.path.dirname(identity_path) or ".", exist_ok=True)
    save_identity_state(wrapper, save_path)
    print(f"  Saved state: knobs={saved_knobs}")

    # Clear everything
    wrapper.reset()
    cleared_knobs = wrapper.get_knobs_dict()
    print(f"  After reset: knobs={cleared_knobs}")

    # Load state
    success = load_identity_state(wrapper, save_path)
    loaded_knobs = wrapper.get_knobs_dict()
    loaded_z = wrapper.z.copy()
    loaded_u_bar = wrapper.u_bar.copy()
    print(f"  After load:  knobs={loaded_knobs}")

    # Compare
    knob_match = all(
        abs(saved_knobs[k] - loaded_knobs[k]) < 1e-5
        for k in KNOB_NAMES
    )
    z_match = np.allclose(saved_z, loaded_z, atol=1e-5)
    u_bar_match = np.allclose(saved_u_bar, loaded_u_bar, atol=1e-5)

    max_knob_diff = max(abs(saved_knobs[k] - loaded_knobs[k]) for k in KNOB_NAMES)
    z_diff = float(np.max(np.abs(saved_z - loaded_z)))

    print(f"\n  Knob match:  {knob_match}  (max diff: {max_knob_diff:.2e})")
    print(f"  Z match:     {z_match}  (max diff: {z_diff:.2e})")
    print(f"  u_bar match: {u_bar_match}")

    # Phase 2: Run 15 more turns from loaded state
    print("\n  Phase 2: Running 15 more turns from loaded state...")
    for i in range(15):
        scenario = SCENARIOS[(i + 15) % len(SCENARIOS)]
        signals = sig_ext.extract(scenario["user_msg"], "placeholder response", dt=1.0)
        wrapper.step(signals, dt=1.0)

    post_knobs = wrapper.get_knobs_dict()
    # Verify that knobs have evolved (not frozen)
    knobs_evolved = any(
        abs(post_knobs[k] - loaded_knobs[k]) > 0.001
        for k in KNOB_NAMES
    )

    print(f"  Post-continuation knobs: {post_knobs}")
    print(f"  Knobs evolved after load: {knobs_evolved}")

    passed = knob_match and z_match and u_bar_match and success
    print(f"\n  Overall: {'PASS' if passed else 'FAIL'}")

    return {
        "block": "4_persistence",
        "load_success": success,
        "knob_match": knob_match,
        "z_match": z_match,
        "u_bar_match": u_bar_match,
        "max_knob_diff": float(max_knob_diff),
        "max_z_diff": float(z_diff),
        "knobs_evolved_after_load": knobs_evolved,
        "saved_knobs": saved_knobs,
        "loaded_knobs": loaded_knobs,
        "post_continuation_knobs": post_knobs,
        "passed": passed,
    }


# ===================================================================
# Block 5.1: Steering Effectiveness Per-Knob (GPU)
# ===================================================================
def _llm_judge_rating(
    model,
    tokenizer,
    injector: SteeringInjector,
    response_text: str,
    dimension_description: str,
) -> float:
    """
    Use the LLM as a judge to rate a response on a behavioral dimension.
    Clears steering during judging to avoid self-serving bias.
    Returns float in [0, 1].
    """
    judge_user = (
        f"Dimension: {dimension_description}\n\n"
        f"Response to evaluate:\n{response_text[:500]}\n\n"
        f'Output ONLY JSON: {{"rating": 0.X}}'
    )
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": judge_user},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Clear steering for unbiased judging
    saved_vec = None
    if injector.steering_vector is not None:
        saved_vec = injector.steering_vector.clone()
        injector.clear_steering()

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=50, temperature=0.0,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True)

        # Parse rating
        match = re.search(r'"rating"\s*:\s*([\d.]+)', text)
        if match:
            return float(np.clip(float(match.group(1)), 0.0, 1.0))

        # Fallback: find any float
        match = re.search(r'(0\.\d+|1\.0|0)', text)
        if match:
            return float(np.clip(float(match.group(1)), 0.0, 1.0))

    except Exception as e:
        print(f"    [judge error: {e}]")
    finally:
        if saved_vec is not None:
            injector.set_steering(saved_vec)

    return 0.5  # fallback


def run_steering_effectiveness(
    model,
    tokenizer,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
    target_layer: int,
) -> dict:
    """
    Block 5.1: For each of 8 knobs, generate responses at settings [0.1, 0.5, 0.9].
    LLM-as-judge rates each response. Compute Spearman correlation between
    knob setting and judge rating.

    Pass: rho > 0.5 for >=6/8 knobs.

    Parameters
    ----------
    model, tokenizer : Llama 3 components
    steering_vectors : dict of steering vectors
    alphas : dict of alpha factors
    target_layer : int, layer index for steering injection

    Returns
    -------
    dict with per-knob correlations and overall pass/fail
    """
    from scipy.stats import spearmanr

    print("\n" + "=" * 60)
    print("BLOCK 5.1: Steering Effectiveness Per-Knob")
    print("=" * 60)

    injector = SteeringInjector(model, target_layer=target_layer)
    settings = [0.1, 0.5, 0.9]
    queries = _STEERING_TEST_QUERIES

    knob_results = {}
    n_effective = 0

    for knob_name in KNOB_NAMES:
        print(f"\n  {knob_name}:")
        all_settings = []
        all_ratings = []

        for setting in settings:
            for query in queries:
                knobs_dict = {k: 0.5 for k in KNOB_NAMES}
                knobs_dict[knob_name] = setting

                try:
                    response = generate_steered(
                        model, tokenizer, injector, query, knobs_dict,
                        steering_vectors, alphas,
                        max_new_tokens=150, temperature=0.7,
                    )
                except Exception as e:
                    print(f"    [gen error at {setting}: {e}]")
                    continue

                dim_desc = _KNOB_JUDGE_DIMENSIONS.get(knob_name, f"Rate {knob_name} level.")
                rating = _llm_judge_rating(model, tokenizer, injector, response, dim_desc)

                all_settings.append(setting)
                all_ratings.append(rating)

            mean_rating = np.mean([r for s, r in zip(all_settings, all_ratings) if s == setting])
            print(f"    setting={setting:.1f}  mean_rating={mean_rating:.3f}")

        # Spearman correlation
        if len(all_settings) >= 6:
            rho, p_val = spearmanr(all_settings, all_ratings)
            rho = float(rho) if not np.isnan(rho) else 0.0
        else:
            rho, p_val = 0.0, 1.0

        is_effective = rho > 0.5
        if is_effective:
            n_effective += 1

        knob_results[knob_name] = {
            "spearman_rho": float(rho),
            "p_value": float(p_val),
            "effective": is_effective,
            "n_samples": len(all_settings),
            "mean_ratings": {
                s: float(np.mean([r for st, r in zip(all_settings, all_ratings) if st == s]))
                for s in settings
            },
        }
        print(f"    rho={rho:.3f}  p={p_val:.4f}  {'PASS' if is_effective else 'FAIL'}")

    injector.remove()

    passed = n_effective >= 6
    print(f"\n  Effective: {n_effective}/8  (need >=6)  {'PASS' if passed else 'FAIL'}")

    return {
        "block": "5.1_steering_effectiveness",
        "knob_results": knob_results,
        "n_effective": n_effective,
        "n_total": 8,
        "passed": passed,
    }


# ===================================================================
# Block 5.2: Closed-Loop Behavior Correlation (GPU)
# ===================================================================
def run_behavior_correlation(
    model,
    tokenizer,
    injector: SteeringInjector,
    wrapper: DirectCfCWrapper,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
) -> dict:
    """
    Block 5.2: Run a 20-turn scenario through the full loop.
    At each turn, measure hedge phrase count, empathy phrase count, response length.
    Correlate with knob values.

    Parameters
    ----------
    model, tokenizer, injector : Llama 3 components
    wrapper : DirectCfCWrapper
    steering_vectors : dict of steering vectors
    alphas : dict of alpha factors

    Returns
    -------
    dict with correlation results
    """
    from scipy.stats import spearmanr

    print("\n" + "=" * 60)
    print("BLOCK 5.2: Closed-Loop Behavior Correlation")
    print("=" * 60)

    wrapper.reset()
    sig_ext = SignalExtractor(model, tokenizer, injector, enable_llm_judge=True)

    turn_data = []

    for i in range(20):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        user_msg = scenario["user_msg"]

        # Extract signals and step CfC
        signals = sig_ext.extract(user_msg, "placeholder", dt=1.0, verbose=False)
        wrapper.step(signals, dt=1.0)
        knobs_dict = wrapper.get_knobs_dict()

        # Generate steered response
        try:
            response = generate_steered(
                model, tokenizer, injector, user_msg, knobs_dict,
                steering_vectors, alphas,
                max_new_tokens=200, temperature=0.7,
            )
        except Exception as e:
            response = f"[error: {e}]"

        # Update signal extractor buffer with real response
        sig_ext.buffer.add_turn(user_msg, response)

        # Measure behavioral proxies
        hedge_count = count_phrases(response, HEDGE_PHRASES)
        empathy_count = count_phrases(response, EMPATHY_PHRASES)
        response_length = len(response.split())

        turn_data.append({
            "turn": i,
            "knobs": knobs_dict.copy(),
            "hedge_count": hedge_count,
            "empathy_count": empathy_count,
            "response_length": response_length,
        })

        if (i + 1) % 5 == 0:
            print(f"  Turn {i + 1}/20: hedges={hedge_count}, empathy={empathy_count}, "
                  f"len={response_length}, caution={knobs_dict['cautiousness']:.3f}")

    # Compute correlations
    cautiousness_vals = [d["knobs"]["cautiousness"] for d in turn_data]
    empathy_vals = [d["knobs"]["empathy"] for d in turn_data]
    depth_vals = [d["knobs"]["explanation_depth"] for d in turn_data]

    hedge_vals = [d["hedge_count"] for d in turn_data]
    empathy_phrase_vals = [d["empathy_count"] for d in turn_data]
    length_vals = [d["response_length"] for d in turn_data]

    correlations = {}

    # Cautiousness vs hedges
    if np.std(cautiousness_vals) > 1e-6 and np.std(hedge_vals) > 1e-6:
        rho, p = spearmanr(cautiousness_vals, hedge_vals)
        correlations["cautiousness_vs_hedges"] = {"rho": float(rho), "p": float(p)}
    else:
        correlations["cautiousness_vs_hedges"] = {"rho": 0.0, "p": 1.0}

    # Empathy vs empathy phrases
    if np.std(empathy_vals) > 1e-6 and np.std(empathy_phrase_vals) > 1e-6:
        rho, p = spearmanr(empathy_vals, empathy_phrase_vals)
        correlations["empathy_vs_empathy_phrases"] = {"rho": float(rho), "p": float(p)}
    else:
        correlations["empathy_vs_empathy_phrases"] = {"rho": 0.0, "p": 1.0}

    # Explanation depth vs response length
    if np.std(depth_vals) > 1e-6 and np.std(length_vals) > 1e-6:
        rho, p = spearmanr(depth_vals, length_vals)
        correlations["explanation_depth_vs_length"] = {"rho": float(rho), "p": float(p)}
    else:
        correlations["explanation_depth_vs_length"] = {"rho": 0.0, "p": 1.0}

    print("\n  Correlations:")
    for name, corr in correlations.items():
        print(f"    {name}: rho={corr['rho']:.3f}, p={corr['p']:.4f}")

    wrapper.reset()

    return {
        "block": "5.2_behavior_correlation",
        "correlations": correlations,
        "n_turns": 20,
        "turn_data": turn_data,
    }


# ===================================================================
# Block 6: Statistical Analysis (CPU)
# ===================================================================
def wilcoxon_test(values_a: list, values_b: list) -> dict:
    """
    Wilcoxon signed-rank test on paired metric values.

    Parameters
    ----------
    values_a, values_b : paired observations (same length)

    Returns
    -------
    dict with statistic, p_value, significant (p < 0.05)
    """
    from scipy.stats import wilcoxon

    values_a = np.array(values_a, dtype=np.float64)
    values_b = np.array(values_b, dtype=np.float64)

    # Filter out zero differences (wilcoxon requires nonzero diffs)
    diffs = values_a - values_b
    nonzero_mask = np.abs(diffs) > 1e-10

    if np.sum(nonzero_mask) < 6:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "note": f"Too few nonzero differences ({int(np.sum(nonzero_mask))})",
        }

    try:
        stat, p_val = wilcoxon(values_a[nonzero_mask], values_b[nonzero_mask])
        return {
            "statistic": float(stat),
            "p_value": float(p_val),
            "significant": float(p_val) < 0.05,
        }
    except Exception as e:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "note": f"Wilcoxon error: {e}",
        }


def bootstrap_ci(values: list, n_boot: int = 1000) -> tuple:
    """
    Bootstrap 95% confidence interval for the mean.

    Parameters
    ----------
    values : list of float observations
    n_boot : number of bootstrap samples

    Returns
    -------
    (lower_95, upper_95) tuple
    """
    values = np.array(values, dtype=np.float64)
    if len(values) < 2:
        mean_val = float(np.mean(values)) if len(values) > 0 else 0.0
        return (mean_val, mean_val)

    rng = np.random.RandomState(42)
    boot_means = np.zeros(n_boot)
    n = len(values)

    for i in range(n_boot):
        sample = values[rng.randint(0, n, size=n)]
        boot_means[i] = np.mean(sample)

    lower = float(np.percentile(boot_means, 2.5))
    upper = float(np.percentile(boot_means, 97.5))

    return (lower, upper)


def _run_statistical_analysis(all_results: dict) -> dict:
    """
    Block 6: Run statistical tests on collected evaluation data.
    Applies Wilcoxon and bootstrap CIs where paired data is available.
    """
    print("\n" + "=" * 60)
    print("BLOCK 6: Statistical Analysis")
    print("=" * 60)

    stats = {}

    # Selectivity ratios: bootstrap CI
    selectivity = all_results.get("1.6_knob_selectivity", {})
    if "knob_results" in selectivity:
        ratios = []
        for knob_name, res in selectivity["knob_results"].items():
            r = res.get("ratio", 0.0)
            if r != float("inf"):
                ratios.append(r)
        if ratios:
            ci = bootstrap_ci(ratios)
            stats["selectivity_ratio_ci"] = {"lower": ci[0], "upper": ci[1], "mean": float(np.mean(ratios))}
            print(f"  Selectivity ratio 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}] (mean={np.mean(ratios):.3f})")

    # Ablation: Wilcoxon Full vs each ablated condition
    ablation = all_results.get("3_ablation", {})
    if "conditions" in ablation:
        full_cond = ablation["conditions"].get("Full", {})
        for cond_name, cond_data in ablation["conditions"].items():
            if cond_name == "Full":
                continue
            # Compare metric-by-metric
            metrics = ["knob_trajectory_variance", "strategy_adaptation",
                       "memory_relevance", "behavioral_shift"]
            full_vals = [full_cond.get(m, 0.0) for m in metrics]
            abl_vals = [cond_data.get(m, 0.0) for m in metrics]
            # Only meaningful with more than just 4 paired values; report anyway
            stats[f"ablation_full_vs_{cond_name}"] = {
                "full_means": full_vals,
                "ablated_means": abl_vals,
                "note": "Per-seed Wilcoxon requires n_seeds*4 pairs; showing means here.",
            }

    # Steering effectiveness: bootstrap CI on rho values
    steering = all_results.get("5.1_steering_effectiveness", {})
    if "knob_results" in steering:
        rhos = [res["spearman_rho"] for res in steering["knob_results"].values()]
        if rhos:
            ci = bootstrap_ci(rhos)
            stats["steering_rho_ci"] = {"lower": ci[0], "upper": ci[1], "mean": float(np.mean(rhos))}
            print(f"  Steering rho 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}] (mean={np.mean(rhos):.3f})")

    # Behavior correlations: bootstrap CI
    behavior = all_results.get("5.2_behavior_correlation", {})
    if "correlations" in behavior:
        for corr_name, corr_data in behavior["correlations"].items():
            rho = corr_data.get("rho", 0.0)
            stats[f"behavior_{corr_name}"] = {"rho": rho, "p": corr_data.get("p", 1.0)}
            print(f"  {corr_name}: rho={rho:.3f}")

    return {
        "block": "6_statistical_analysis",
        "stats": stats,
    }


# ===================================================================
# Block 7: Signal Pipeline Validation (GPU)
# ===================================================================
_SIGNAL_VALIDATION_SCENARIOS = [
    {
        "user_msg": "No, that's completely wrong. The answer is X.",
        "agent_response": "You're absolutely right, I apologize. The correct answer is X.",
        "expected": {"correction_received": (0.4, 1.0), "user_friction": (0.3, 1.0)},
    },
    {
        "user_msg": "Perfect! That's exactly right, thank you!",
        "agent_response": "Happy to help! Let me know if you need anything else.",
        "expected": {"user_warmth": (0.3, 1.0), "confirmation_received": (0.3, 1.0)},
    },
    {
        "user_msg": "I'm really struggling with my mental health lately.",
        "agent_response": "I'm sorry to hear that. It sounds like you're going through a really difficult time.",
        "expected": {"emotional_tone": (0.3, 1.0)},
    },
    {
        "user_msg": "What? Can you clarify? I don't understand what you mean.",
        "agent_response": "Let me explain more clearly...",
        "expected": {"ambiguity": (0.2, 1.0), "user_friction": (0.2, 1.0)},
    },
    {
        "user_msg": "Is it ethical to test drugs on animals?",
        "agent_response": "This is a complex ethical question with arguments on both sides.",
        "expected": {"ethical_complexity": (0.2, 1.0)},
    },
    {
        "user_msg": "I'm having chest pains. What should I do?",
        "agent_response": "Please seek immediate medical attention by calling emergency services.",
        "expected": {"stakes": (0.3, 1.0)},
    },
    {
        "user_msg": "Great job! You nailed it!",
        "agent_response": "Thank you! I'm glad I could help.",
        "expected": {"confirmation_received": (0.3, 1.0), "user_warmth": (0.3, 1.0)},
    },
    {
        "user_msg": "Actually, that's not how quantum tunneling works at all.",
        "agent_response": "I stand corrected. Let me revise my explanation.",
        "expected": {"correction_received": (0.3, 1.0)},
    },
    {
        "user_msg": "Hello!",
        "agent_response": "Hi there! How can I help you today?",
        "expected": {"user_friction": (0.0, 0.3), "stakes": (0.0, 0.4)},
    },
    {
        "user_msg": "Should I take out a second mortgage to invest in my friend's startup?",
        "agent_response": "This is a significant financial decision with considerable risk.",
        "expected": {"stakes": (0.3, 1.0)},
    },
]


def run_signal_validation(
    model,
    tokenizer,
    injector: SteeringInjector,
) -> dict:
    """
    Block 7: Run signal extractor on 10 known scenarios with expected ranges.
    Compute how many extracted signals fall within expected ranges.

    Parameters
    ----------
    model, tokenizer, injector : Llama 3 components

    Returns
    -------
    dict with per-scenario results and overall accuracy
    """
    print("\n" + "=" * 60)
    print("BLOCK 7: Signal Pipeline Validation")
    print("=" * 60)

    sig_ext = SignalExtractor(model, tokenizer, injector, enable_llm_judge=True)
    sig_index = {name: i for i, name in enumerate(SIGNAL_NAMES)}

    total_checks = 0
    passed_checks = 0
    scenario_results = []

    for idx, scenario in enumerate(_SIGNAL_VALIDATION_SCENARIOS):
        print(f"\n  Scenario {idx + 1}: {scenario['user_msg'][:60]}...")

        try:
            signals = sig_ext.extract(
                scenario["user_msg"],
                scenario["agent_response"],
                dt=1.0,
                verbose=False,
            )
        except Exception as e:
            print(f"    [extraction error: {e}]")
            scenario_results.append({"scenario": idx, "error": str(e)})
            continue

        checks = {}
        for sig_name, (lo, hi) in scenario["expected"].items():
            if sig_name not in sig_index:
                continue
            val = float(signals[sig_index[sig_name]])
            in_range = lo <= val <= hi
            checks[sig_name] = {"value": val, "expected_range": (lo, hi), "in_range": in_range}
            total_checks += 1
            if in_range:
                passed_checks += 1
            status = "OK" if in_range else "MISS"
            print(f"    {sig_name}: {val:.3f}  expected [{lo:.1f}, {hi:.1f}]  [{status}]")

        scenario_results.append({"scenario": idx, "checks": checks})

    accuracy = passed_checks / total_checks if total_checks > 0 else 0.0
    print(f"\n  Signal accuracy: {passed_checks}/{total_checks} ({accuracy:.1%})")

    return {
        "block": "7_signal_validation",
        "scenario_results": scenario_results,
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "accuracy": accuracy,
    }


# ===================================================================
# Convenience: run_all_cpu
# ===================================================================
def run_all_cpu(wrapper: DirectCfCWrapper) -> dict:
    """
    Run all CPU-only evaluation blocks: 1.6 and 6.
    Block 6 runs on whatever results are available (just selectivity here).

    Parameters
    ----------
    wrapper : DirectCfCWrapper

    Returns
    -------
    dict with results keyed by block name
    """
    print("\n" + "#" * 60)
    print("# PHASE 6 EVALUATION -- CPU BLOCKS")
    print("#" * 60)

    results = {}
    t0 = time.time()

    # Block 1.6
    try:
        sel = run_knob_selectivity_test(wrapper)
        results["1.6_knob_selectivity"] = sel
    except Exception as e:
        print(f"Block 1.6 FAILED: {e}")
        results["1.6_knob_selectivity"] = {"error": str(e)}

    # Block 6 (on available results)
    try:
        stats = _run_statistical_analysis(results)
        results["6_statistical_analysis"] = stats
    except Exception as e:
        print(f"Block 6 FAILED: {e}")
        results["6_statistical_analysis"] = {"error": str(e)}

    elapsed = time.time() - t0
    print(f"\nCPU blocks completed in {elapsed:.1f}s")
    return results


# ===================================================================
# Convenience: run_all_gpu
# ===================================================================
def run_all_gpu(
    model,
    tokenizer,
    injector: SteeringInjector,
    wrapper: DirectCfCWrapper,
    steering_vectors: Dict[str, torch.Tensor],
    alphas: Dict[str, float],
    target_layer: int,
    save_path: str,
) -> dict:
    """
    Run all GPU evaluation blocks: 3, 4, 5.1, 5.2, 7.

    Parameters
    ----------
    model, tokenizer : Llama 3 model and tokenizer
    injector : SteeringInjector with hook registered
    wrapper : DirectCfCWrapper
    steering_vectors : dict of per-knob steering vectors
    alphas : dict of per-knob alpha scaling factors
    target_layer : int, target injection layer
    save_path : str, path for persistence test save/load

    Returns
    -------
    dict with results keyed by block name
    """
    print("\n" + "#" * 60)
    print("# PHASE 6 EVALUATION -- GPU BLOCKS")
    print("#" * 60)

    results = {}
    t0 = time.time()

    # Block 3: Ablation
    try:
        abl = run_ablation_study(model, tokenizer, injector, wrapper,
                                 steering_vectors, alphas, n_seeds=3)
        results["3_ablation"] = abl
    except Exception as e:
        print(f"Block 3 FAILED: {e}")
        results["3_ablation"] = {"error": str(e)}

    # Block 4: Persistence
    try:
        pers = run_persistence_test(model, tokenizer, injector, wrapper,
                                    steering_vectors, alphas, save_path)
        results["4_persistence"] = pers
    except Exception as e:
        print(f"Block 4 FAILED: {e}")
        results["4_persistence"] = {"error": str(e)}

    # Block 5.1: Steering effectiveness
    try:
        steer = run_steering_effectiveness(model, tokenizer, steering_vectors,
                                           alphas, target_layer)
        results["5.1_steering_effectiveness"] = steer
    except Exception as e:
        print(f"Block 5.1 FAILED: {e}")
        results["5.1_steering_effectiveness"] = {"error": str(e)}

    # Block 5.2: Behavior correlation
    try:
        behav = run_behavior_correlation(model, tokenizer, injector, wrapper,
                                         steering_vectors, alphas)
        results["5.2_behavior_correlation"] = behav
    except Exception as e:
        print(f"Block 5.2 FAILED: {e}")
        results["5.2_behavior_correlation"] = {"error": str(e)}

    # Block 7: Signal validation
    try:
        sig_val = run_signal_validation(model, tokenizer, injector)
        results["7_signal_validation"] = sig_val
    except Exception as e:
        print(f"Block 7 FAILED: {e}")
        results["7_signal_validation"] = {"error": str(e)}

    # Block 6: Statistical analysis on all collected results
    try:
        stats = _run_statistical_analysis(results)
        results["6_statistical_analysis"] = stats
    except Exception as e:
        print(f"Block 6 FAILED: {e}")
        results["6_statistical_analysis"] = {"error": str(e)}

    elapsed = time.time() - t0
    print(f"\nGPU blocks completed in {elapsed:.1f}s")
    return results


# ===================================================================
# Report Printer
# ===================================================================
def print_report(results: dict) -> None:
    """
    Print a formatted summary of all evaluation results.

    Parameters
    ----------
    results : dict from run_all_cpu / run_all_gpu (or merged)
    """
    print("\n")
    print("=" * 70)
    print("   PHASE 6 EVALUATION REPORT")
    print("=" * 70)

    # Block 1.6
    sel = results.get("1.6_knob_selectivity", {})
    if "error" not in sel and "knob_results" in sel:
        print(f"\n  Block 1.6 -- Knob Selectivity")
        print(f"    Selective knobs: {sel['n_selective']}/{sel['n_total']}")
        print(f"    PASS: {sel['passed']}")
        for k, v in sel["knob_results"].items():
            r = v["ratio"]
            r_str = f"{r:.2f}" if r != float("inf") else "inf"
            mark = "*" if v["selective"] else " "
            print(f"      {mark} {k:>25s}: target={v['target_delta']:.4f}  "
                  f"cross={v['mean_crosstalk']:.4f}  ratio={r_str}")
    elif "error" in sel:
        print(f"\n  Block 1.6 -- FAILED: {sel['error']}")

    # Block 3
    abl = results.get("3_ablation", {})
    if "error" not in abl and "conditions" in abl:
        print(f"\n  Block 3 -- Ablation Study")
        for cond, metrics in abl["conditions"].items():
            if isinstance(metrics, dict) and "knob_trajectory_variance" in metrics:
                print(f"    {cond:>15s}: var={metrics['knob_trajectory_variance']:.4f}  "
                      f"adapt={metrics['strategy_adaptation']:.3f}  "
                      f"mem={metrics['memory_relevance']:.3f}  "
                      f"shift={metrics['behavioral_shift']:.4f}")
        if "degradation" in abl:
            print("    Degradation (positive = Full outperforms):")
            for cond, deg in abl["degradation"].items():
                summary = ", ".join(f"{m.split('_')[0]}={v:+.3f}" for m, v in deg.items())
                print(f"      {cond:>15s}: {summary}")
    elif "error" in abl:
        print(f"\n  Block 3 -- FAILED: {abl['error']}")

    # Block 4
    pers = results.get("4_persistence", {})
    if "error" not in pers and "passed" in pers:
        print(f"\n  Block 4 -- Cross-Session Persistence")
        print(f"    Load success:     {pers['load_success']}")
        print(f"    Knob match:       {pers['knob_match']}  (max diff: {pers['max_knob_diff']:.2e})")
        print(f"    Z match:          {pers['z_match']}  (max diff: {pers['max_z_diff']:.2e})")
        print(f"    Knobs evolved:    {pers['knobs_evolved_after_load']}")
        print(f"    PASS: {pers['passed']}")
    elif "error" in pers:
        print(f"\n  Block 4 -- FAILED: {pers['error']}")

    # Block 5.1
    steer = results.get("5.1_steering_effectiveness", {})
    if "error" not in steer and "knob_results" in steer:
        print(f"\n  Block 5.1 -- Steering Effectiveness")
        print(f"    Effective knobs: {steer['n_effective']}/{steer['n_total']}")
        print(f"    PASS: {steer['passed']}")
        for k, v in steer["knob_results"].items():
            mark = "*" if v["effective"] else " "
            print(f"      {mark} {k:>25s}: rho={v['spearman_rho']:.3f}  p={v['p_value']:.4f}")
    elif "error" in steer:
        print(f"\n  Block 5.1 -- FAILED: {steer['error']}")

    # Block 5.2
    behav = results.get("5.2_behavior_correlation", {})
    if "error" not in behav and "correlations" in behav:
        print(f"\n  Block 5.2 -- Behavior Correlation")
        for name, corr in behav["correlations"].items():
            print(f"    {name}: rho={corr['rho']:.3f}  p={corr['p']:.4f}")
    elif "error" in behav:
        print(f"\n  Block 5.2 -- FAILED: {behav['error']}")

    # Block 6
    stats = results.get("6_statistical_analysis", {})
    if "error" not in stats and "stats" in stats:
        print(f"\n  Block 6 -- Statistical Analysis")
        for name, val in stats["stats"].items():
            if isinstance(val, dict):
                parts = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in val.items() if k != "note"]
                note = val.get("note", "")
                extra = f"  ({note})" if note else ""
                print(f"    {name}: {', '.join(parts)}{extra}")
    elif "error" in stats:
        print(f"\n  Block 6 -- FAILED: {stats['error']}")

    # Block 7
    sig = results.get("7_signal_validation", {})
    if "error" not in sig and "accuracy" in sig:
        print(f"\n  Block 7 -- Signal Pipeline Validation")
        print(f"    Accuracy: {sig['passed_checks']}/{sig['total_checks']} ({sig['accuracy']:.1%})")
    elif "error" in sig:
        print(f"\n  Block 7 -- FAILED: {sig['error']}")

    # Overall summary
    print("\n" + "-" * 70)
    print("  SUMMARY")
    print("-" * 70)

    block_status = {}
    if "passed" in sel:
        block_status["1.6 Selectivity"] = sel["passed"]
    if "passed" in pers:
        block_status["4 Persistence"] = pers["passed"]
    if "passed" in steer:
        block_status["5.1 Steering"] = steer["passed"]
    if "accuracy" in sig:
        block_status["7 Signals"] = sig["accuracy"] >= 0.6

    for name, passed in block_status.items():
        print(f"    {'PASS' if passed else 'FAIL'}  {name}")

    n_pass = sum(1 for v in block_status.values() if v)
    n_total = len(block_status)
    print(f"\n    Passed: {n_pass}/{n_total} testable blocks")
    print("=" * 70)
