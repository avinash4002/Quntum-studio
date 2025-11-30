# Quantum-Infused GenAI Studio

A lightweight hybrid project that combines a parameterized quantum circuit with a pretrained language model to craft short-form creative text. The quantum circuit does **just enough** probabilistic work to remix prompt fragments, so the whole experience feels novel without requiring you to train large neural networks. A Streamlit dashboard ties everything together for interactive exploration.

## What you get

- **Minimal training:** The system relies on a handful of prompt fragments plus a pretrained `distilgpt2` model. The only optimization step is a few iterations of SPSA-style tweaks to the quantum angles, which completes in seconds.
- **Quantum guidance:** A 4-qubit circuit converts user-selected tone, theme, and creativity into measurement distributions that pick and weight prompt fragments.
- **GenAI output:** The curated prompt seeds a language model to produce poetry, sci‑fi plot hooks, marketing blurbs, etc., using beam search or nucleus sampling depending on creativity.
- **Streamlit dashboard:** All configuration, generation, and visualization happen in a single-page app—including a live rendering of the 4-qubit circuit used for sampling.

## Project layout

```
.
├── quantum_generator.py     # Quantum circuit + text generation logic
├── streamlit_app.py         # Streamlit UI
├── data/fragments.json      # Prompt fragment catalog
├── requirements.txt         # Python dependencies
└── README.md
```

## Quickstart

1. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   source .venv/bin/activate   # macOS/Linux
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Download model snapshot once**
   ```bash
   python download_model.py
   ```
   This stores `distilgpt2` under `models/distilgpt2`, so the app can load it offline without re-downloading.

4. **Launch the Streamlit dashboard**
   ```bash
   streamlit run streamlit_app.py
   ```

4. **Generate text**
   - Pick a theme, target audience, tone, and creativity level.
   - Provide optional keywords or starting phrases.
   - Click **“Generate quantum-guided text”** to view the prompt fragments, measurement stats, circuit diagram, and final output.

## How it works

1. **Feature encoding**
   - User inputs are normalized into `[0, π]` ranges.
   - A SHA-256 hash of the theme injects deterministic variety.

2. **Parameterized quantum circuit**
   - A 4-qubit circuit with RX/RY/RZ rotations and CZ couplings is instantiated with the encoded parameters.
   - Qiskit’s `AerSimulator` runs 256 shots; counts are normalized to probabilities.

3. **Prompt synthesis**
   - Bitstrings map onto curated fragment libraries (openers, imagery, twists, calls-to-action).
   - SPSA tweaks nudge the angles so that the measured distribution favors the requested tone.

4. **Text generation**
   - The final prompt seeds Hugging Face’s `distilgpt2`.
- Beam search width or nucleus sampling parameters adapt to the creativity slider.

## Quantum algorithm in depth

The project uses a compact variational circuit plus a short Simultaneous Perturbation Stochastic Approximation (SPSA) loop. The flow below expands the steps:

```mermaid
flowchart LR
    A[User inputs<br/>(theme, tone, creativity, keywords)] --> B[Feature encoding<br/>hash theme + normalize sliders<br/>→ 4 rotation angles]
    B --> C[Parameterized 4-qubit circuit<br/>RX → RY layers + CZ entanglers + RZ heads]
    C --> D[AerSimulator shots<br/>256 measurements → probability distribution]
    D --> E[SPSA refinement<br/>nudge angles until entropy ≈ creativity target]
    E --> F[Bitstring-to-fragment mapping<br/>opening / imagery / twist / CTA]
    F --> G[Prompt assembly + LLM decoding]
```

- **Circuit structure:** `_build_circuit` creates four qubits, applies RX and RY rotations seeded by the encoded angles, threads CZ gates in a 0-1-2-3 ladder to entangle amplitudes, then adds RZ rotations before measurement. This yields `2^4` bitstrings whose frequencies encode how much each fragment bucket should dominate.
- **Sampling backend:** `_sample_distribution` transpiles the circuit onto `AerSimulator` when available (or falls back to a noiseless statevector). Each run collects 256 shots, normalizes counts into probabilities, and sorts them from most to least likely.
- **SPSA alignment:** `_spsa_refine` perturbs the rotation angles in positive/negative directions, compares the Shannon entropy of the two sampled distributions, and adjusts the parameters so the entropy tracks the requested creativity slider. Low creativity nudges the circuit toward peaky distributions (favoring certain fragments), while high creativity seeks higher entropy (more diverse fragments).
- **Fragment selection:** `_select_fragments` walks through the sorted bitstrings, converts each to an index, and pulls the corresponding sentence fragment from the JSON catalog. Because the qubits are entangled, changing one slider can ripple through several fragment categories, giving the “quantum remix” feel.

Together, this forms a lightweight variational quantum algorithm whose probabilistic outputs steer the classical language model without requiring heavy training.

## Customization ideas

- Replace `distilgpt2` with any other lightweight model or an API call (OpenAI, Azure, etc.).
- Expand the fragment library by editing `data/fragments.json` with domain-specific copy (finance, climate, education).
- Persist generated pieces in a vector store for semantic search or iterative refinement.
- Deploy the Streamlit app on Streamlit Cloud, Hugging Face Spaces, or Azure App Service.
- Pre-download alternative Hugging Face models via `python download_model.py --repo <repo_id> --dest models/<name>` and point the app to them.

## Troubleshooting

- If you see `No module named 'qiskit_aer'`, run `pip install qiskit-aer`.
- CUDA/GPU is optional. CPU inference with `distilgpt2` is fast enough for short outputs.
- On first run, `transformers` downloads model weights (≈ 350 MB). Subsequent runs load from cache.

Enjoy experimenting with this quantum-guided GenAI playground!


