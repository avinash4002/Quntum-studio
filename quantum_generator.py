from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

try:
    from qiskit_aer import AerSimulator

    _HAS_AER = True
except ImportError:  # pragma: no cover - optional dependency
    AerSimulator = None
    _HAS_AER = False
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class GenerationConfig:
    """User-facing settings collected from the Streamlit UI."""

    theme: str
    tone: str
    audience: str
    creativity: float  # 0 — conservative, 1 — highly imaginative
    keywords: str
    max_new_tokens: int = 80
    decoding_strategy: str = "auto"  # auto, sampling, beam
    num_beams: int = 4


@dataclass
class GenerationResult:
    prompt: str
    completion: str
    measurements: List[Tuple[str, float]]
    fragments: Dict[str, str]
    circuit: QuantumCircuit


class PromptFragmentLibrary:
    """Small curated fragment bank to keep the project lightweight."""

    def __init__(self, data_path: Path | None = None) -> None:
        self._catalog: Dict[str, Dict[str, List[str]]] = self._load_catalog(data_path)

    @staticmethod
    def _default_catalog() -> Dict[str, Dict[str, List[str]]]:
        return {
            "default": {
                "opening": [
                    "Whispers of possibility gather at the horizon",
                    "Somewhere between logic and wonder, a spark forms",
                    "We begin with a question that refuses to stay quiet",
                ],
                "imagery": [
                    "holographic tides fold over cities of glass",
                    "data-fireflies orbit ideas still warm from the forge",
                    "clouds of qubits bloom like midnight lanterns",
                ],
                "twist": [
                    "a single decision refracts into countless timelines",
                    "the ordinary artifact becomes a compass for tomorrow",
                    "collaboration turns into a gravity well for insight",
                ],
                "cta": [
                    "Invite the curious to trace this resonance.",
                    "Document the experiment before it fades.",
                    "Let the prototype breathe in public.",
                ],
            },
            "space": {
                "opening": [
                    "Orbit paths sketch loose calligraphy across the dark",
                    "Mission control counts heartbeats between stars",
                    "A silent rover hums lullabies to distant dunes",
                ],
                "imagery": [
                    "ion wisps braid through solar wind",
                    "galactic coral reefs glow cyan and gold",
                    "microgravity turns ideas into slow-dancing spheres",
                ],
                "twist": [
                    "a quantum ping returns with an unexpected echo",
                    "the astronaut's curiosity outpaces the speed of light",
                    "star-maps redraw themselves mid-mission",
                ],
                "cta": [
                    "Chart the unknown corridors of tonight's sky.",
                    "Tune receivers to the hush between pulses.",
                    "Send a postcard to the moon, addressed to the future.",
                ],
            },
            "eco": {
                "opening": [
                    "Morning dew translates carbon into quiet music",
                    "Roots gossip beneath sidewalks about resilience",
                    "Wind turbines rehearse choreography with storms",
                ],
                "imagery": [
                    "lichen paints neon circuitry across bark",
                    "tidal batteries inhale and exhale with the moon",
                    "reclaimed rainwater tastes of copper and hope",
                ],
                "twist": [
                    "a pollinator swarm adopts a blockchain mindset",
                    "the wetland becomes a quantum sensor array",
                    "cities plant orchards on their own rooftops",
                ],
                "cta": [
                    "Invite neighbors to code alongside nature.",
                    "Archive today's sunlight for winter experiments.",
                    "Trade blueprints like seeds at a midnight market.",
                ],
            },
        }

    def _load_catalog(self, data_path: Path | None) -> Dict[str, Dict[str, List[str]]]:
        candidate = data_path or (Path(__file__).resolve().parent / "data" / "fragments.json")
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as fh:
                try:
                    data = json.load(fh)
                    if isinstance(data, dict) and data:
                        return data
                except json.JSONDecodeError as exc:
                    warnings.warn(f"Invalid fragment JSON: {exc}", RuntimeWarning)
        warnings.warn("Fragments file missing or invalid; using fallback catalog.", RuntimeWarning)
        return self._default_catalog()

    def get_fragments(self, theme: str) -> Dict[str, List[str]]:
        return self._catalog.get(theme.lower(), self._catalog.get("default", {}))


class HybridQuantumGenerator:
    """Hybrid quantum-classical text generator with negligible training cost."""

    def __init__(self, model_name: str = "distilgpt2") -> None:
        self._library = PromptFragmentLibrary()
        if _HAS_AER:
            self._backend = AerSimulator()
        else:
            warnings.warn(
                "qiskit-aer not available; falling back to statevector simulation.\n"
                "Install qiskit-aer for faster sampling.",
                RuntimeWarning,
            )
            self._backend = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_source = self._resolve_model_path(model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(model_source)
        self._model = AutoModelForCausalLM.from_pretrained(model_source).to(self._device)
        # GPT-2 family does not define a padding token by default.
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def _resolve_model_path(self, model_name: str) -> str:
        """Use local snapshot if available to avoid re-downloading."""
        base_dir = Path(__file__).resolve().parent / "models" / model_name
        config_file = base_dir / "config.json"
        if config_file.exists():
            return str(base_dir)
        return model_name

    # --------------------------------------------------------------------- #
    # Quantum pipeline
    # --------------------------------------------------------------------- #
    def _encode_inputs(self, cfg: GenerationConfig) -> List[float]:
        """Map user inputs onto circuit parameters."""
        theme_hash = hashlib.sha256(cfg.theme.lower().encode("utf-8")).hexdigest()
        base_vals = [int(theme_hash[i : i + 2], 16) / 255 for i in range(0, 16, 2)]
        tone_scalar = min(max(len(cfg.tone) / 20, 0), 1)
        creativity = np.interp(cfg.creativity, [0, 1], [0.15, 0.95])

        params = []
        for idx in range(4):
            seed = base_vals[idx % len(base_vals)]
            angle = math.pi * ((seed + tone_scalar + creativity) % 1.0)
            params.append(angle)
        return params

    def _build_circuit(self, params: List[float]) -> QuantumCircuit:
        qc = QuantumCircuit(4, 4)
        for i, theta in enumerate(params):
            qc.rx(theta, i)
            qc.ry(theta / 2 + math.pi / 4, i)
        qc.cz(0, 1)
        qc.cz(1, 2)
        qc.cz(2, 3)
        for i, theta in enumerate(params):
            qc.rz(theta / 3 + math.pi / 8, i)
        qc.barrier()
        qc.measure(range(4), range(4))
        return qc

    def _sample_distribution(
        self, params: List[float], shots: int = 256, return_circuit: bool = False
    ) -> Tuple[List[Tuple[str, float]], QuantumCircuit | None]:
        qc = self._build_circuit(params)
        if self._backend is not None:
            compiled = transpile(qc, self._backend)
            result = self._backend.run(compiled, shots=shots).result()
            counts = result.get_counts()
        else:
            bare = qc.remove_final_measurements(inplace=False)
            state = Statevector.from_instruction(bare)
            probabilities = state.probabilities_dict()
            counts = {
                bits.zfill(qc.num_clbits): prob * shots for bits, prob in probabilities.items()
            }
        total = sum(counts.values())
        probs = [(bitstring, count / total) for bitstring, count in counts.items()]
        distribution = sorted(probs, key=lambda x: x[1], reverse=True)
        if return_circuit:
            return distribution, qc
        return distribution, None

    def _spsa_refine(
        self,
        params: List[float],
        target: float,
        iterations: int = 8,
        alpha: float = 0.15,
    ) -> List[float]:
        """Very small SPSA loop; target nudges parameters toward desired creativity."""
        updated = np.array(params, dtype=float)
        for k in range(1, iterations + 1):
            delta = np.random.choice([-1, 1], size=len(params))
            gain = alpha / k
            plus = np.clip(updated + gain * delta, 0, math.pi)
            minus = np.clip(updated - gain * delta, 0, math.pi)
            plus_dist, _ = self._sample_distribution(plus)
            minus_dist, _ = self._sample_distribution(minus)
            plus_score = self._distribution_entropy(plus_dist)
            minus_score = self._distribution_entropy(minus_dist)
            gradient = (plus_score - minus_score) / (2 * gain * delta)
            updated -= gain * (gradient - target)
        return updated.tolist()

    @staticmethod
    def _distribution_entropy(distribution: List[Tuple[str, float]]) -> float:
        probs = np.array([p for _, p in distribution if p > 0])
        return float(-np.sum(probs * np.log(probs)))

    # --------------------------------------------------------------------- #
    # Prompt synthesis
    # --------------------------------------------------------------------- #
    def _bitstring_to_index(self, bitstring: str) -> int:
        return int(bitstring, 2)

    def _select_fragments(
        self, cfg: GenerationConfig, distribution: List[Tuple[str, float]]
    ) -> Dict[str, str]:
        catalog = self._library.get_fragments(cfg.theme)
        keys = list(catalog.keys())
        selections: Dict[str, str] = {}

        for idx, (bitstring, _) in enumerate(distribution[: len(keys)]):
            category = keys[idx]
            pool = catalog[category]
            fragment_idx = self._bitstring_to_index(bitstring) % len(pool)
            selections[category] = pool[fragment_idx]
        return selections

    def _render_prompt(self, cfg: GenerationConfig, fragments: Dict[str, str]) -> str:
        keywords = cfg.keywords.strip()
        keyword_line = (
            f"Focus keywords: {keywords}."
            if keywords
            else "Highlight subtle sensory cues."
        )
        sections = [
            f"Theme: {cfg.theme} | Audience: {cfg.audience}",
            f"Tone goal: {cfg.tone}",
            fragments.get("opening", ""),
            fragments.get("imagery", ""),
            fragments.get("twist", ""),
            fragments.get("cta", ""),
            keyword_line,
            "Compose a concise piece (60-120 words).",
        ]
        return "\n".join([s for s in sections if s])

    # --------------------------------------------------------------------- #
    # Text generation
    # --------------------------------------------------------------------- #
    def _choose_strategy(self, cfg: GenerationConfig) -> str:
        strategy = (cfg.decoding_strategy or "auto").strip().lower()
        if strategy not in {"auto", "sampling", "beam"}:
            strategy = "auto"
        if strategy == "auto":
            return "beam" if cfg.creativity < 0.35 else "sampling"
        return strategy

    def _run_model(self, prompt: str, cfg: GenerationConfig) -> str:
        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=256
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        strategy = self._choose_strategy(cfg)
        generate_kwargs = {
            **inputs,
            "max_new_tokens": cfg.max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
        }

        if strategy == "beam":
            num_beams = max(2, int(cfg.num_beams))
            length_penalty = 0.95 + (1.0 - cfg.creativity) * 0.2
            generate_kwargs.update(
                do_sample=False,
                num_beams=num_beams,
                early_stopping=True,
                length_penalty=length_penalty,
                no_repeat_ngram_size=3,
            )
        else:
            temperature = 0.6 + cfg.creativity * 0.8
            top_p = 0.85 + cfg.creativity * 0.1
            generate_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=min(top_p, 0.98),
            )

        output_ids = self._model.generate(**generate_kwargs)
        text = self._tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Return only the completion part.
        completion = text[len(prompt) :].strip()
        return completion or text.strip()

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def generate_text(self, cfg: GenerationConfig) -> GenerationResult:
        base_params = self._encode_inputs(cfg)
        refined = self._spsa_refine(base_params, target=cfg.creativity)
        distribution, circuit = self._sample_distribution(refined, return_circuit=True)
        fragments = self._select_fragments(cfg, distribution)
        prompt = self._render_prompt(cfg, fragments)
        completion = self._run_model(prompt, cfg)
        return GenerationResult(
            prompt=prompt,
            completion=completion,
            measurements=distribution,
            fragments=fragments,
            circuit=circuit if circuit is not None else self._build_circuit(refined),
        )


__all__ = ["GenerationConfig", "GenerationResult", "HybridQuantumGenerator"]


