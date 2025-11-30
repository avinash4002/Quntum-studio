# Beam Search in Quantum-Infused GenAI Studio

This project uses beam search as one of the decoding strategies when generating text with Hugging Face’s `AutoModelForCausalLM`. The logic lives in `quantum_generator.py` and is wired into the Streamlit dashboard so you can switch between probabilistic sampling and deterministic beam decoding.

## When beam search activates

1. **Configuration options**
   - `GenerationConfig` defines two relevant fields: `decoding_strategy` and `num_beams`.
   - In the Streamlit sidebar the “Decoding strategy” select box defaults to `auto`. Choosing `beam` explicitly enables beam search and unlocks a “Beam width” slider to set `num_beams` (2–8).

2. **Automatic fallback**
   - `_choose_strategy()` maps `decoding_strategy` to the actual decoding path.
   - If the user leaves the control on `auto`, the function checks the creativity slider: creativity below 0.35 selects beam search, otherwise the generator uses nucleus sampling (`top_p`) with temperature scaling.

```38:77:quantum_generator.py
    def _choose_strategy(self, cfg: GenerationConfig) -> str:
        strategy = (cfg.decoding_strategy or "auto").strip().lower()
        if strategy not in {"auto", "sampling", "beam"}:
            strategy = "auto"
        if strategy == "auto":
            return "beam" if cfg.creativity < 0.35 else "sampling"
        return strategy
```

## How beam search is executed

When `_run_model()` sees that beam search is selected, it configures the generation call as follows:

```270:307:quantum_generator.py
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
```

- `do_sample=False` switches the model into deterministic beam scoring.
- `num_beams` matches the chosen beam width, ensuring at least two beams for meaningful search.
- `length_penalty` is tied to creativity so lower creativity slightly discourages overly long completions, while higher creativity relaxes the penalty.
- `no_repeat_ngram_size=3` prevents repetitive trigrams across beams.

All other arguments such as `max_new_tokens` and `pad_token_id` are shared with the sampling path.

## Runtime behavior

1. User inputs flow through the quantum pipeline to produce a prompt plus decoding parameters.
2. `_run_model()` dispatches to beam search or sampling.
3. Beam search explores `num_beams` parallel continuations, prunes them based on cumulative log-probability, and returns the highest- scoring sequence.
4. The final completion is trimmed to exclude the prompt and displayed in the Streamlit “Prompt & Output” tab.

## Why beam search is included

- **Determinism for low creativity:** Presentations often need repeatable results. Beam search ensures the same prompt yields consistent output when creativity is low.
- **Control over breadth:** By exposing the beam width slider, you can trade generation time for diversity without switching to stochastic sampling.
- **Compatibility:** Hugging Face transformers support beam decoding efficiently even on CPU, so this option adds little overhead while giving another creative dial.

Feel free to tweak the heuristics (creativity threshold, length penalty scaling, n-gram blocking) to match your domain or to integrate other decoding enhancements such as constrained beams or reranking.

