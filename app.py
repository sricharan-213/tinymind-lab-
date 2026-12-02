"""Streamlit front-end: Prediction Lab, Attention, Training results.

Pages match the browser page (web/index.html). The model is cached
with st.cache_resource, so moving a slider does not reload it.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinymind_lab.inference import (  # noqa: E402
    generate_text,
    load_checkpoint,
    next_token_probs,
    sample_next_char,
    visible_context,
)
from tinymind_lab.tokenizer import readable_label  # noqa: E402

st.set_page_config(page_title="TinyMind Lab", layout="wide")
TRAIN_CMD = (
    ".venv/bin/python -m tinymind_lab.train --size small --out runs/small"
)


@st.cache_resource
def cached_model(path_str):
    """Load once per checkpoint; Streamlit reruns must not reload it."""
    return load_checkpoint(path_str)


def find_checkpoints():
    return sorted((ROOT / "runs").glob("*/checkpoint.pt"))


def top5_chart(ranked):
    import matplotlib.pyplot as plt

    top = ranked[:5]
    labels = [readable_label(ch) for ch, _ in top]
    probs = [p for _, p in top]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(labels[::-1], probs[::-1])
    ax.set_xlabel("probability")
    ax.set_xlim(0, max(probs) * 1.15 if probs else 1)
    # 4 decimals: with 3 decimals ranks 3-5 all read "0.000".
    for i, p in enumerate(probs[::-1]):
        ax.text(p + 0.01, i, f"{p:.4f}", va="center")
    fig.tight_layout()
    return fig


def attention_heatmap(weights, chars):
    import matplotlib.pyplot as plt

    masked = np.ma.masked_where(
        np.triu(np.ones_like(weights, dtype=bool), k=1), weights
    )
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#cccccc")
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(chars)))
    ax.set_yticks(range(len(chars)))
    ax.set_xticklabels([repr(c) for c in chars])
    ax.set_yticklabels([repr(c) for c in chars])
    ax.set_xlabel("Key (earlier characters)", fontsize=9)
    # No y-axis label: the rotated text kept clipping at the image edge;
    # the page text above already says the row is the character asking.
    fig.colorbar(im, ax=ax, label="weight", shrink=0.85)
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.16, top=0.96)
    return fig


def show_fig(fig):
    """Render a matplotlib figure as an image with a tight bounding box,
    so axis labels are never cropped by Streamlit's figure renderer."""
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    st.image(buf)
    import matplotlib.pyplot as plt

    plt.close(fig)


def prompt_state():
    if "prompt" not in st.session_state:
        st.session_state.prompt = "First Citizen:"
    if "gen" not in st.session_state:
        g = torch.Generator()
        g.manual_seed(42)
        st.session_state.gen = g
    if "passage" not in st.session_state:
        st.session_state.passage = ""
    return st.session_state.prompt


def check_prompt(tokenizer, prompt):
    if not prompt:
        st.warning("Type a prompt first - the model needs at least one character.")
        st.stop()
    ids, bad = tokenizer.try_encode(prompt)
    if bad:
        st.error(
            f"Unsupported character(s): {bad}. "
            f"The vocabulary has {tokenizer.vocab_size} characters. "
            "Remove them and try again."
        )
        st.stop()
    return ids


st.sidebar.title("TinyMind Lab")
page = st.sidebar.radio("Page", ["Prediction Lab", "Attention", "Training results"])
checkpoints = find_checkpoints()
if not checkpoints:
    st.title("TinyMind Lab")
    st.error("No trained checkpoint found.")
    st.write("Create one first with this exact command, from the repo folder:")
    st.code(TRAIN_CMD, language="bash")
    st.stop()

labels = [str(p.parent.name) + " - " + str(p) for p in checkpoints]
default_idx = 0
for i, p in enumerate(checkpoints):
    if p.parent.name == "final-s42":
        default_idx = i
        break
    elif p.parent.name == "phase2-ref":
        default_idx = i
choice = st.sidebar.selectbox("Checkpoint", labels, index=default_idx)
ckpt_path = checkpoints[labels.index(choice)]
model, tokenizer, config, ckpt = cached_model(str(ckpt_path))
run_dir = ckpt_path.parent

st.sidebar.markdown(
    f"**Checkpoint:** `{ckpt_path}`\n\n"
    f"Step: {ckpt.get('step')} | Val loss: {ckpt.get('val_loss'):.3f}\n\n"
    f"Config: dim {config.dim}, {config.n_layer} layers, "
    f"{config.n_head} heads, context {config.block_size}, "
    f"params {ckpt.get('params'):,}"
)
if (run_dir / "run.json").exists():
    run_info = json.loads((run_dir / "run.json").read_text())
    if run_info.get("is_smoke_test"):
        st.sidebar.warning(
            "Smoke-test checkpoint: trained for only "
            f"{run_info.get('steps')} steps. Not the full run."
        )

if page == "Prediction Lab":
    st.title("TinyMind Lab")
    st.write("How does a tiny language model decide what comes next?")
    prompt = prompt_state()
    col1, col2 = st.columns([3, 1])
    with col1:
        prompt = st.text_input("Prompt", value=prompt)
        st.session_state.prompt = prompt
    with col2:
        temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.05)
    check_prompt(tokenizer, prompt)
    top_k = st.number_input("Top-k (0 = off)", min_value=0, max_value=65, value=0)
    top_p = st.number_input("Top-p (0 = off)", min_value=0.0, max_value=1.0, value=0.0)
    top_k = int(top_k) if top_k else None
    top_p = float(top_p) if top_p else None
    visible = visible_context(prompt, config)
    if len(prompt) > config.block_size:
        st.info(
            f"Prompt is {len(prompt)} characters, longer than the "
            f"{config.block_size}-character context. The model sees only "
            f"the last {config.block_size} characters: {visible!r}"
        )
    ranked, _, _ = next_token_probs(model, tokenizer, prompt, temperature)
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Most likely next characters")
        st.pyplot(top5_chart(ranked))
    with c2:
        st.subheader("Add one character")
        if st.button("Generate one character", type="primary"):
            ch = sample_next_char(
                model, tokenizer, prompt, temperature,
                generator=st.session_state.gen, top_k=top_k, top_p=top_p,
            )
            st.session_state.prompt = prompt + ch
            st.rerun()
        st.write(f"Prompt so far: `{prompt}`")

    st.subheader("Generate a passage")
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        length = st.slider("Length (new characters)", 50, 500, 200, 50)
    with pcol2:
        use_seed = st.checkbox("Use a fixed seed", value=True)
    with pcol3:
        seed = st.number_input("Seed", value=123, step=1) if use_seed else None
    if st.button("Generate passage"):
        st.session_state.passage = generate_text(
            model, tokenizer, prompt, length, temperature,
            seed=int(seed) if use_seed else None, top_k=top_k, top_p=top_p,
        )
    if st.session_state.passage:
        st.code(st.session_state.passage)

elif page == "Attention":
    st.title("Attention")
    st.write(
        "Read one row left to right: the row is the character asking, "
        "the columns are the characters it can look at, and brighter "
        "means a bigger weight. Attention is a weight inside the model, "
        "not proof of why it chose a character."
    )
    prompt = prompt_state()
    prompt = st.text_input("Prompt", value=prompt)
    st.session_state.prompt = prompt
    check_prompt(tokenizer, prompt)
    ctx = visible_context(prompt, config)
    ids_t = torch.tensor([tokenizer.encode(ctx)], dtype=torch.long)
    acol1, acol2, acol3 = st.columns(3)
    with acol1:
        layer = st.selectbox("Layer", list(range(config.n_layer)), index=0)
    with acol2:
        head = st.selectbox("Head", list(range(config.n_head)), index=0)
    with acol3:
        pos_labels = [f"{ctx[i]!r} (pos {i})" for i in range(len(ctx))]
        pos = st.selectbox("Inspect position", list(range(len(ctx))),
                           format_func=lambda i: pos_labels[i])
    weights = model.attention_weights(ids_t, layer=layer)[0, head].numpy()
    show_fig(attention_heatmap(weights, list(ctx)))
    st.write(f"Position {pos} ({ctx[pos]!r}) attends to earlier positions:")
    row = weights[pos]
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 2.5))
    xs = list(range(pos + 1))
    ax.bar(xs, row[:pos + 1])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{ctx[i]!r} (pos {i})" for i in xs], rotation=45)
    ax.set_ylabel("attention weight")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Grey squares in the heatmap are future positions the mask hides.")

else:
    st.title("Training results")
    runs = sorted((ROOT / "runs").glob("*/history.json"))
    if not runs:
        st.write("No run artifacts yet. Train first:")
        st.code(TRAIN_CMD, language="bash")
        st.stop()
    run_labels = [str(p.parent.name) for p in runs]
    default_run = 0
    for cand in ("final-s42", "phase2-ref"):
        if cand in run_labels:
            default_run = run_labels.index(cand)
            break
    run_name = st.selectbox("Run", run_labels, index=default_run)
    run_dir = ROOT / "runs" / run_name
    if (run_dir / "run.json").exists():
        st.json(json.loads((run_dir / "run.json").read_text()))
    # Latest eval (timestamped files, latest.json pointer; never overwritten).
    # latest.json may point at the test eval; the main table shows the
    # latest VAL eval, and the test eval gets its own section.
    eval_files = sorted((run_dir).glob("eval-*.json"))
    val_evals = [f for f in eval_files
                 if json.loads(f.read_text()).get("split") == "val"]
    test_evals = [f for f in eval_files
                  if json.loads(f.read_text()).get("split") == "test"]
    if val_evals:
        st.subheader("Evaluation (shared target positions, val split)")
        st.json(json.loads(val_evals[-1].read_text()))
    if test_evals:
        st.subheader("Test (single frozen evaluation)")
        st.json(json.loads(test_evals[-1].read_text()))
    st.subheader("Loss")
    st.write(
        "Train and validation loss over training steps. Lower is better. "
        "If validation loss stays close to train loss, the model is "
        "learning patterns, not just memorising."
    )
    if (run_dir / "loss.png").exists():
        st.image(str(run_dir / "loss.png"))
    if (run_dir / "calibration.png").exists():
        st.subheader("Calibration")
        st.image(str(run_dir / "calibration.png"))
    st.subheader("Character embeddings (PCA)")
    st.write(
        "All 65 characters squeezed into 2 numbers. Characters that "
        "behave the same way sit close together."
    )
    if (run_dir / "pca.png").exists():
        st.image(str(run_dir / "pca.png"))
    if (run_dir / "samples.txt").exists():
        st.subheader("Samples from this checkpoint")
        st.code((run_dir / "samples.txt").read_text())
    st.subheader("Training scrubber — snapshots")
    snaps = sorted((run_dir / "snapshots").glob("step-*.pt")) if (run_dir / "snapshots").exists() else []
    if snaps:
        snap_labels = [p.name for p in snaps]
        snap = st.selectbox("Snapshot", snap_labels)
        snap_path = run_dir / "snapshots" / snap
        sm, stok, scfg, sckpt = cached_model(str(snap_path))
        st.write(f"Snapshot {snap}: step {sckpt.get('step')}, "
                 f"val loss {sckpt.get('val_loss')}")
        st.code(generate_text(sm, stok, "First Citizen:", 100,
                              temperature=0.8, seed=123))
    else:
        st.write("No snapshots saved for this run.")
    st.subheader("Full model")
    st.write(
        "Full model: **14,283,329 parameters (computed, not trained here)**. "
        "Dim 384, 8 layers, 6 heads, context 128. See `colab/README.md` "
        "for the Colab run."
    )
