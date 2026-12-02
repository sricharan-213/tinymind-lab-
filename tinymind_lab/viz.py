import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_loss(history, path):
    fig, ax = plt.subplots()
    ax.plot(history["step"], history["train_loss"], label="train")
    ax.plot(history["step"], history["val_loss"], label="val")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (cross-entropy, nats)")
    ax.set_title("TinyMind loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pca_points(embedding_weight):
    emb = embedding_weight.detach().cpu().numpy().astype(float)
    centered = emb - emb.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return centered @ vh[:2].T


def plot_pca(embedding_weight, chars, path):
    points = pca_points(embedding_weight)
    fig, ax = plt.subplots()
    ax.scatter(points[:, 0], points[:, 1])
    for i, ch in enumerate(chars):
        ax.annotate(repr(ch), (points[i, 0], points[i, 1]))
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Token embeddings - similar characters close together")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return points


def plot_calibration(calib_bins, path):
    """Reliability plot: mean predicted prob vs actual accuracy per bin.

    A perfectly calibrated model sits on the diagonal; points above it
    are under-confident, below it over-confident.
    """
    fig, ax = plt.subplots()
    xs = [b["mean_prob"] for b in calib_bins]
    ys = [b["accuracy"] for b in calib_bins]
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.plot(xs, ys, "o-", label="model")
    ax.set_xlabel("mean predicted probability of the true character")
    ax.set_ylabel("accuracy in bin")
    ax.set_title("Calibration (validation)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
