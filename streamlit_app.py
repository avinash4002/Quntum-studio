from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from quantum_generator import GenerationConfig, HybridQuantumGenerator


st.set_page_config(
    page_title="Quantum-Infused GenAI Studio",
    page_icon="🌀",
    layout="wide",
)
st.title("🌀 Quantum-Infused GenAI Studio")
st.caption(
    "A minimal hybrid playground where quantum circuits remix prompts for a pretrained language model. "
    "No finetuning required—just creativity."
)


def _get_generator() -> HybridQuantumGenerator:
    """Initialize the heavy generator once without triggering Streamlit hashing."""
    if "generator" not in st.session_state:
        with st.spinner("Loading quantum generator..."):
            st.session_state.generator = HybridQuantumGenerator()
    return st.session_state.generator


generator = _get_generator()


def circuit_to_image_buffer(circuit) -> BytesIO:
    fig = circuit.draw(output="mpl")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer

with st.sidebar:
    st.header("Generation controls")
    theme = st.selectbox(
        "Theme library",
        options=["default", "space", "eco"],
        index=0,
        help="Pick a curated fragment library. You can still describe custom themes below.",
    )
    custom_theme = st.text_input(
        "Custom theme (optional)",
        placeholder="e.g., biotech optimism",
    )
    tone = st.text_input("Tone", value="curious and uplifting")
    audience = st.text_input("Audience", value="community of innovators")
    creativity = st.slider(
        "Creativity (quantum entropy target)",
        min_value=0.0,
        max_value=1.0,
        value=0.55,
        help="Higher values encourage more stochastic prompts and sampling.",
    )
    keywords = st.text_area(
        "Anchor keywords",
        value="prototype, field test, shared ritual",
    )
    decoding_strategy = st.selectbox(
        "Decoding strategy",
        options=["auto", "sampling", "beam"],
        index=0,
        help="Auto selects beam search for low creativity and sampling otherwise.",
    )
    beam_width = 4
    if decoding_strategy == "beam":
        beam_width = st.slider(
            "Beam width",
            min_value=2,
            max_value=8,
            value=4,
            help="Higher beam counts explore more continuations at the cost of speed.",
        )
    max_tokens = st.slider(
        "Max new tokens",
        min_value=40,
        max_value=200,
        value=90,
        step=10,
    )
    generate = st.button("Generate quantum-guided text", type="primary")


if generate:
    running_theme = custom_theme.strip() or theme
    cfg = GenerationConfig(
        theme=running_theme,
        tone=tone or "balanced",
        audience=audience or "general",
        creativity=creativity,
        keywords=keywords,
        max_new_tokens=max_tokens,
        decoding_strategy=decoding_strategy,
        num_beams=beam_width,
    )
    with st.spinner("Sampling circuit, composing prompt, running language model..."):
        result = generator.generate_text(cfg)

    tab_prompt, tab_quantum, tab_fragments = st.tabs(
        ["Prompt & Output", "Quantum Metrics", "Fragments & Circuit"]
    )
    with tab_prompt:
        st.subheader("Final prompt")
        st.code(result.prompt)
        st.subheader("Generated text")
        st.write(result.completion)

    with tab_quantum:
        st.subheader("Measurement distribution")
        df = pd.DataFrame(result.measurements, columns=["bitstring", "probability"])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("bitstring"))

    with tab_fragments:
        st.subheader("Prompt fragments")
        st.json(result.fragments)
        st.subheader("Circuit preview")
        try:
            st.image(
                circuit_to_image_buffer(result.circuit),
                caption="Parameterized 4-qubit circuit",
                use_column_width=True,
            )
        except Exception as err:  # pragma: no cover - visualization fallback
            st.warning(f"Could not render circuit diagram: {err}")
else:
    st.info("Configure the controls on the left, then click the button to generate text.")


