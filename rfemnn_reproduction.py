import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES = ("Healthy", "Unbalance", "Crack", "Unbalance+Crack")
TIME_FEATURE_NAMES = (
    "mean",
    "rms",
    "peak_to_peak",
    "skewness",
    "kurtosis",
    "shape_factor",
    "crest_factor",
    "impulse_factor",
    "margin_factor",
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def enable_ross_pickle_compat() -> None:
    import ross.bearing_seal_element as bearing_module
    import ross.disk_element as disk_module
    import ross.rotor_assembly as rotor_module
    import ross.shaft_element as shaft_module

    if not hasattr(shaft_module, "ShaftElement6DoF"):
        shaft_module.ShaftElement6DoF = shaft_module.ShaftElement
    if not hasattr(disk_module, "DiskElement6DoF"):
        disk_module.DiskElement6DoF = disk_module.DiskElement
    if not hasattr(bearing_module, "BearingElement6DoF"):
        bearing_module.BearingElement6DoF = bearing_module.BearingElement
    if not hasattr(rotor_module, "Rotor6DoF"):
        rotor_module.Rotor6DoF = rotor_module.Rotor


def _as_scalar(value: object) -> float:
    if isinstance(value, (float, int, np.floating, np.integer)):
        return float(value)
    arr = np.asarray(value, dtype=float)
    return float(arr.ravel()[0]) if arr.size else 0.0


def summarize_rotor(rotor: object) -> dict[str, float]:
    shaft_elements = getattr(rotor, "shaft_elements", [])
    disk_elements = getattr(rotor, "disk_elements", [])
    bearing_elements = getattr(rotor, "bearing_elements", [])
    return {
        "shaft_length": float(sum(getattr(elem, "L", 0.0) for elem in shaft_elements)),
        "shaft_elements": float(len(shaft_elements)),
        "disk_count": float(len(disk_elements)),
        "bearing_count": float(len(bearing_elements)),
        "disk_mass_total": float(sum(_as_scalar(getattr(disk, "m", 0.0)) for disk in disk_elements)),
        "bearing_kxx_mean": float(np.mean([_as_scalar(getattr(b, "kxx", 0.0)) for b in bearing_elements])) if bearing_elements else 0.0,
        "bearing_kyy_mean": float(np.mean([_as_scalar(getattr(b, "kyy", 0.0)) for b in bearing_elements])) if bearing_elements else 0.0,
        "bearing_cxx_mean": float(np.mean([_as_scalar(getattr(b, "cxx", 0.0)) for b in bearing_elements])) if bearing_elements else 0.0,
        "bearing_cyy_mean": float(np.mean([_as_scalar(getattr(b, "cyy", 0.0)) for b in bearing_elements])) if bearing_elements else 0.0,
    }


def time_features(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)
    mean = float(signal.mean())
    rms = float(np.sqrt(np.mean(np.square(signal))))
    peak = float(np.max(np.abs(signal)))
    abs_mean = float(np.mean(np.abs(signal))) + 1e-12
    sqrt_abs_mean = float(np.mean(np.sqrt(np.abs(signal)))) + 1e-12
    return np.asarray(
        [
            mean,
            rms,
            float(np.ptp(signal)),
            float(stats.skew(signal, bias=False)),
            float(stats.kurtosis(signal, fisher=True, bias=False)),
            rms / abs_mean,
            peak / (rms + 1e-12),
            peak / abs_mean,
            peak / (sqrt_abs_mean**2),
        ],
        dtype=np.float32,
    )


def wavelet_scalogram(signal: np.ndarray) -> np.ndarray:
    coeffs, _ = pywt.cwt(np.asarray(signal, dtype=float), np.arange(1, 33), "morl")
    image = np.abs(coeffs).astype(np.float32)
    image -= image.mean()
    image /= image.std() + 1e-6
    return image


@dataclass
class DatasetBundle:
    signals: np.ndarray
    wavelets: np.ndarray
    physics: np.ndarray
    classes: np.ndarray
    locations: np.ndarray
    features: np.ndarray
    metadata: pd.DataFrame
    physics_names: list[str]


def _load_numpy(data_dir: Path, name: str, *, trusted_pickle: bool = False) -> np.ndarray:
    return np.load(data_dir / name, allow_pickle=trusted_pickle)


def build_local_multitask_dataset(
    data_dir: Path,
    groups: tuple[int, ...] = (1, 3, 5),
    max_parent_samples_per_group: int = 240,
    windows_per_signal: int = 2,
    window_size: int = 256,
    seed: int = 42,
    trusted_pickle: bool = False,
) -> DatasetBundle:
    seed_everything(seed)
    enable_ross_pickle_compat()
    rng = np.random.default_rng(seed)
    records, windows, features, wavelets = [], [], [], []
    physics_names: list[str] | None = None

    for group in groups:
        arrays = {
            "signal": _load_numpy(data_dir, f"simulate_accelearation_crack{group}.npy"),
            "rotor": _load_numpy(data_dir, f"faulty_structure{group}.npy", trusted_pickle=trusted_pickle),
            "crack_depth": _load_numpy(data_dir, f"crack_depth{group}.npy"),
            "crack_position": _load_numpy(data_dir, f"crack_position{group}.npy"),
            "unbalance_mass": _load_numpy(data_dir, f"unbalance_mass{group}.npy"),
            "unbalance_position": _load_numpy(data_dir, f"unbalance_position{group}.npy"),
            "rotating_speed": _load_numpy(data_dir, f"rotating_speed{group}.npy"),
            "radius": _load_numpy(data_dir, f"radiusscope{group}.npy"),
        }
        available = min(len(arr) for arr in arrays.values())
        indices = np.arange(available)
        if available > max_parent_samples_per_group:
            indices = np.sort(rng.choice(indices, size=max_parent_samples_per_group, replace=False))

        for parent_idx in indices:
            signal = np.asarray(arrays["signal"][parent_idx], dtype=np.float32)
            if signal.size < window_size:
                continue
            rotor_summary = summarize_rotor(arrays["rotor"][parent_idx])
            physics_vector = {
                **rotor_summary,
                "rpm_hz": float(arrays["rotating_speed"][parent_idx]),
                "radius": float(arrays["radius"][parent_idx]),
                "unbalance_mass": float(arrays["unbalance_mass"][parent_idx]),
                "crack_depth": float(arrays["crack_depth"][parent_idx]),
            }
            physics_names = list(physics_vector.keys())
            starts = np.linspace(0, signal.size - window_size, num=windows_per_signal, dtype=int)
            for start in starts:
                segment = signal[start : start + window_size]
                windows.append(segment)
                features.append(time_features(segment))
                wavelets.append(wavelet_scalogram(segment))
                records.append(
                    {
                        "group": int(group),
                        "parent_index": int(parent_idx),
                        "window_start": int(start),
                        "crack_depth": float(arrays["crack_depth"][parent_idx]),
                        "crack_position": float(arrays["crack_position"][parent_idx]),
                        "unbalance_mass": float(arrays["unbalance_mass"][parent_idx]),
                        "unbalance_position": float(arrays["unbalance_position"][parent_idx]),
                        "rpm_hz": float(arrays["rotating_speed"][parent_idx]),
                        "radius": float(arrays["radius"][parent_idx]),
                        **physics_vector,
                    }
                )

    metadata = pd.DataFrame(records)
    mass_thr = float(metadata["unbalance_mass"].median())
    depth_thr = float(metadata["crack_depth"].median())

    def assign_fault_type(row: pd.Series) -> int:
        has_u = row["unbalance_mass"] >= mass_thr
        has_c = row["crack_depth"] >= depth_thr
        if has_u and has_c:
            return 3
        if has_u:
            return 1
        if has_c:
            return 2
        return 0

    metadata["fault_type"] = metadata.apply(assign_fault_type, axis=1)
    metadata["fault_name"] = metadata["fault_type"].map(dict(enumerate(CLASS_NAMES)))
    metadata["unbalance_loc_norm"] = np.where(metadata["fault_type"].isin([1, 3]), metadata["unbalance_position"] / 42.0, 0.0)
    metadata["crack_loc_norm"] = np.where(metadata["fault_type"].isin([2, 3]), metadata["crack_position"] / 42.0, 0.0)

    return DatasetBundle(
        signals=np.asarray(windows, dtype=np.float32),
        wavelets=np.asarray(wavelets, dtype=np.float32),
        physics=metadata[physics_names].to_numpy(dtype=np.float32),
        classes=metadata["fault_type"].to_numpy(dtype=np.int64),
        locations=metadata[["unbalance_loc_norm", "crack_loc_norm"]].to_numpy(dtype=np.float32),
        features=np.asarray(features, dtype=np.float32),
        metadata=metadata,
        physics_names=physics_names or [],
    )


@dataclass
class SplitBundle:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def stratified_split(labels: np.ndarray, seed: int = 42) -> SplitBundle:
    idx = np.arange(labels.shape[0])
    train_idx, temp_idx = train_test_split(idx, test_size=0.4, stratify=labels, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=labels[temp_idx], random_state=seed)
    return SplitBundle(train_idx=np.asarray(train_idx), val_idx=np.asarray(val_idx), test_idx=np.asarray(test_idx))


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | np.ndarray]:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(4))
    return {
        "accuracy": float(100.0 * np.trace(cm) / max(cm.sum(), 1)),
        "false_alarm": float(100.0 * cm[0, 1:].sum() / max(cm[0].sum(), 1)),
        "missing_rate": float(100.0 * cm[1:, 0].sum() / max(cm[1:].sum(), 1)),
        "confusion_matrix": cm,
    }


def localization_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    mask_u = np.isin(classes, [1, 3])
    mask_c = np.isin(classes, [2, 3])
    lu = 100.0 * float(np.mean(np.abs(y_true[mask_u, 0] - y_pred[mask_u, 0]))) if np.any(mask_u) else float("nan")
    lc = 100.0 * float(np.mean(np.abs(y_true[mask_c, 1] - y_pred[mask_c, 1]))) if np.any(mask_c) else float("nan")
    return {"lu": lu, "lc": lc, "p": 100.0 - float(np.nanmean([lu, lc]))}


def total_metric(classification: dict[str, float | np.ndarray], localization: dict[str, float]) -> float:
    return (float(classification["accuracy"]) / 100.0) * float(localization["p"])


class RFEMNN(nn.Module):
    def __init__(self, physics_dim: int, use_physics: bool = True) -> None:
        super().__init__()
        self.use_physics = use_physics
        self.signal_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(input_size=32, hidden_size=40, batch_first=True)
        self.physics_encoder = nn.Sequential(nn.Linear(physics_dim, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(64, 48), nn.ReLU())
        self.class_head = nn.Linear(48, 4)
        self.loc_head = nn.Sequential(nn.Linear(48, 2), nn.Sigmoid())
        self.feature_head = nn.Linear(48, len(TIME_FEATURE_NAMES))

    def forward(self, signal: torch.Tensor, physics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.signal_encoder(signal).transpose(1, 2)
        seq, _ = self.lstm(encoded)
        latent = seq[:, -1, :]
        physics_latent = self.physics_encoder(physics) if self.use_physics else torch.zeros(latent.shape[0], 24, device=latent.device)
        fused = self.fusion(torch.cat([latent, physics_latent], dim=1))
        return self.class_head(fused), self.loc_head(fused), self.feature_head(fused)


def _train_rfemnn(
    model: RFEMNN,
    x_signal_train: np.ndarray,
    x_phys_train: np.ndarray,
    y_class_train: np.ndarray,
    y_loc_train: np.ndarray,
    y_feat_train: np.ndarray,
    x_signal_val: np.ndarray,
    x_phys_val: np.ndarray,
    y_class_val: np.ndarray,
    y_loc_val: np.ndarray,
    y_feat_val: np.ndarray,
    epochs: int = 4,
) -> RFEMNN:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    class_loss = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    train_signal = torch.from_numpy(x_signal_train).float()
    train_phys = torch.from_numpy(x_phys_train).float()
    train_class = torch.from_numpy(y_class_train).long()
    train_loc = torch.from_numpy(y_loc_train).float()
    train_feat = torch.from_numpy(y_feat_train).float()
    val_signal = torch.from_numpy(x_signal_val).float()
    val_phys = torch.from_numpy(x_phys_val).float()
    val_class = torch.from_numpy(y_class_val).long()
    val_loc = torch.from_numpy(y_loc_val).float()
    val_feat = torch.from_numpy(y_feat_val).float()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_score = -1e9

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits, loc_pred, feat_pred = model(train_signal, train_phys)
        loss = 100.0 * class_loss(logits, train_class) + 100.0 * mse(loc_pred, train_loc) + mse(feat_pred, train_feat)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits_val, loc_val, feat_val = model(val_signal, val_phys)
            score = float((logits_val.argmax(1) == val_class).float().mean()) - float(mse(loc_val, val_loc)) - 0.01 * float(mse(feat_val, val_feat))
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def _predict_rfemnn(model: RFEMNN, signal: np.ndarray, physics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits, loc_pred, _ = model(torch.from_numpy(signal).float(), torch.from_numpy(physics).float())
    return logits.argmax(1).numpy(), loc_pred.numpy()


def run_smoke_benchmarks(dataset: DatasetBundle, split: SplitBundle, seed: int = 42) -> dict[str, dict[str, float | np.ndarray]]:
    seed_everything(seed)
    train_idx, val_idx, test_idx = split.train_idx, split.val_idx, split.test_idx
    raw_train, raw_val, raw_test = dataset.signals[train_idx], dataset.signals[val_idx], dataset.signals[test_idx]
    wav_train = dataset.wavelets[train_idx].reshape(len(train_idx), -1)
    wav_val = dataset.wavelets[val_idx].reshape(len(val_idx), -1)
    wav_test = dataset.wavelets[test_idx].reshape(len(test_idx), -1)
    time_train, time_val, time_test = dataset.features[train_idx], dataset.features[val_idx], dataset.features[test_idx]
    cls_train, cls_val, cls_test = dataset.classes[train_idx], dataset.classes[val_idx], dataset.classes[test_idx]
    loc_train, loc_val, loc_test = dataset.locations[train_idx], dataset.locations[val_idx], dataset.locations[test_idx]

    results: dict[str, dict[str, float | np.ndarray]] = {}
    results["CNN_raw"] = classification_metrics(cls_test, Pipeline([("scale", StandardScaler()), ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=80, random_state=seed))]).fit(raw_train, cls_train).predict(raw_test))
    results["CNN_wavelet"] = classification_metrics(cls_test, Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=min(64, len(train_idx), wav_train.shape[1]))), ("mlp", MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, random_state=seed))]).fit(wav_train, cls_train).predict(wav_test))
    results["DRSN_raw"] = classification_metrics(cls_test, Pipeline([("scale", StandardScaler()), ("svm", SVC(C=2.0, gamma="scale"))]).fit(raw_train, cls_train).predict(raw_test))
    results["DRSN_wavelet"] = classification_metrics(cls_test, Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=min(48, len(train_idx), wav_train.shape[1]))), ("svm", SVC(C=2.0, gamma="scale"))]).fit(wav_train, cls_train).predict(wav_test))
    stfnn_train = np.concatenate([wav_train[:, :512], time_train], axis=1)
    stfnn_test = np.concatenate([wav_test[:, :512], time_test], axis=1)
    results["STFNN_wavelet"] = classification_metrics(cls_test, Pipeline([("scale", StandardScaler()), ("mlp", MLPClassifier(hidden_layer_sizes=(96, 32), max_iter=80, random_state=seed))]).fit(stfnn_train, cls_train).predict(stfnn_test))
    results["Semi_DCNN_raw"] = classification_metrics(cls_test, Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=min(48, len(train_idx), raw_train.shape[1]))), ("svm", SVC(C=2.0, gamma="scale"))]).fit(raw_train, cls_train).predict(raw_test))
    results["ANN_wavelet"] = localization_metrics(loc_test, np.clip(Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=min(64, len(train_idx), wav_train.shape[1]))), ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=100, random_state=seed))]).fit(wav_train, loc_train).predict(wav_test), 0.0, 1.0), cls_test)
    results["LSTM_raw"] = localization_metrics(loc_test, np.clip(Pipeline([("scale", StandardScaler()), ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=100, random_state=seed))]).fit(raw_train, loc_train).predict(raw_test), 0.0, 1.0), cls_test)
    rng = np.random.default_rng(seed)
    random_proj = rng.normal(0.0, 0.4, size=(raw_train.shape[1], 128)).astype(np.float32)
    elm_train = np.maximum(0.0, raw_train @ random_proj)
    elm_test = np.maximum(0.0, raw_test @ random_proj)
    elm_pred = np.clip(Pipeline([("scale", StandardScaler()), ("reg", MultiOutputRegressor(MLPRegressor(hidden_layer_sizes=(48,), max_iter=100, random_state=seed)))]).fit(elm_train, loc_train).predict(elm_test), 0.0, 1.0)
    results["ELM_raw"] = localization_metrics(loc_test, elm_pred, cls_test)

    phys_scaler = StandardScaler().fit(dataset.physics[train_idx])
    phys_train, phys_val, phys_test = phys_scaler.transform(dataset.physics[train_idx]).astype(np.float32), phys_scaler.transform(dataset.physics[val_idx]).astype(np.float32), phys_scaler.transform(dataset.physics[test_idx]).astype(np.float32)
    raw_train_cnn, raw_val_cnn, raw_test_cnn = raw_train[:, None, :].astype(np.float32), raw_val[:, None, :].astype(np.float32), raw_test[:, None, :].astype(np.float32)
    no_rfem = _train_rfemnn(RFEMNN(phys_train.shape[1], use_physics=False), raw_train_cnn, phys_train, cls_train, loc_train, dataset.features[train_idx], raw_val_cnn, phys_val, cls_val, loc_val, dataset.features[val_idx])
    no_rfem_cls, no_rfem_loc = _predict_rfemnn(no_rfem, raw_test_cnn, phys_test)
    no_cls_metrics, no_loc_metrics = classification_metrics(cls_test, no_rfem_cls), localization_metrics(loc_test, no_rfem_loc, cls_test)
    results["NO_RFEM_NN"] = {**no_cls_metrics, **no_loc_metrics, "total_accuracy": total_metric(no_cls_metrics, no_loc_metrics)}
    rfem = _train_rfemnn(RFEMNN(phys_train.shape[1], use_physics=True), raw_train_cnn, phys_train, cls_train, loc_train, dataset.features[train_idx], raw_val_cnn, phys_val, cls_val, loc_val, dataset.features[val_idx])
    rfem_cls, rfem_loc = _predict_rfemnn(rfem, raw_test_cnn, phys_test)
    rfem_cls_metrics, rfem_loc_metrics = classification_metrics(cls_test, rfem_cls), localization_metrics(loc_test, rfem_loc, cls_test)
    results["RFEMNN"] = {**rfem_cls_metrics, **rfem_loc_metrics, "total_accuracy": total_metric(rfem_cls_metrics, rfem_loc_metrics)}
    return results


def smoke_results_frame(results: dict[str, dict[str, float | np.ndarray]]) -> pd.DataFrame:
    return pd.DataFrame([{ "model": name, "accuracy": m.get("accuracy"), "false_alarm": m.get("false_alarm"), "missing_rate": m.get("missing_rate"), "lu": m.get("lu"), "lc": m.get("lc"), "p": m.get("p"), "total_accuracy": m.get("total_accuracy")} for name, m in results.items()])


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    return path


def save_figure(fig: plt.Figure, path: Path) -> Path:
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def summarize_local_dataset(dataset: DatasetBundle) -> pd.DataFrame:
    return dataset.metadata.groupby(["group", "fault_name"]).agg(samples=("fault_name", "size"), mean_rpm_hz=("rpm_hz", "mean"), mean_radius=("radius", "mean"), mean_unbalance_mass=("unbalance_mass", "mean"), mean_crack_depth=("crack_depth", "mean")).reset_index()


def plot_dataset_overview(dataset: DatasetBundle, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    counts = pd.Series(dataset.classes).map(dict(enumerate(CLASS_NAMES))).value_counts().reindex(CLASS_NAMES)
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], palette="crest")
    axes[0].set_title("Local pseudo-label counts")
    axes[0].tick_params(axis="x", rotation=30)
    sns.histplot(dataset.metadata["rpm_hz"], bins=20, ax=axes[1], color="#1f77b4")
    axes[1].set_title("Rotating speed (Hz)")
    sns.histplot(dataset.metadata["radius"], bins=20, ax=axes[2], color="#ff7f0e")
    axes[2].set_title("Radius scope (m)")
    return save_figure(fig, output_dir / "local_dataset_overview.png")


def plot_signal_example(dataset: DatasetBundle, output_dir: Path, sample_index: int = 0) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].plot(dataset.signals[sample_index], color="#0f766e")
    axes[0].set_title(f"Raw signal window ({CLASS_NAMES[int(dataset.classes[sample_index])]})")
    axes[1].imshow(dataset.wavelets[sample_index], aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Wavelet scalogram")
    return save_figure(fig, output_dir / "local_signal_and_wavelet.png")


def plot_rfemnn_schematic(output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")
    boxes = [((0.02, 0.35), 0.14, 0.28, "Raw vibration\nwindow"), ((0.22, 0.35), 0.14, 0.28, "CNN encoder"), ((0.42, 0.35), 0.14, 0.28, "LSTM + fusion"), ((0.62, 0.62), 0.14, 0.18, "Fault type"), ((0.62, 0.38), 0.14, 0.18, "Location"), ((0.62, 0.14), 0.14, 0.18, "Features"), ((0.22, 0.05), 0.18, 0.18, "ROSS physics"), ((0.42, 0.05), 0.14, 0.18, "Mimetic\nvariation") ]
    for (x, y), w, h, label in boxes:
        ax.add_patch(Rectangle((x, y), w, h, linewidth=2, edgecolor="#0f172a", facecolor="#e2e8f0"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12)
    for start, end in [((0.16, 0.49), (0.22, 0.49)), ((0.36, 0.49), (0.42, 0.49)), ((0.31, 0.23), (0.42, 0.14)), ((0.49, 0.23), (0.49, 0.35)), ((0.56, 0.49), (0.62, 0.71)), ((0.56, 0.49), (0.62, 0.47)), ((0.56, 0.49), (0.62, 0.23))]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, linewidth=2, color="#1d4ed8"))
    ax.set_title("Programmatic RFEMNN schematic")
    return save_figure(fig, output_dir / "rfemnn_schematic.png")


def plot_smoke_benchmarks(results_df: pd.DataFrame, output_dir: Path) -> Path:
    plot_df = results_df.melt(id_vars=["model"], value_vars=[c for c in ["accuracy", "false_alarm", "missing_rate", "p", "total_accuracy"] if c in results_df], var_name="metric", value_name="value").dropna()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=plot_df, x="model", y="value", hue="metric", ax=ax)
    ax.set_title("Local ROSS-derived smoke benchmark results")
    ax.tick_params(axis="x", rotation=35)
    return save_figure(fig, output_dir / "local_smoke_benchmarks.png")


def plot_smoke_confusions(results: dict[str, dict[str, float | np.ndarray]], output_dir: Path) -> list[Path]:
    paths = []
    for name in ["CNN_raw", "DRSN_raw", "NO_RFEM_NN", "RFEMNN"]:
        cm = results.get(name, {}).get("confusion_matrix")
        if cm is None:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(f"{name} confusion matrix")
        paths.append(save_figure(fig, output_dir / f"{name.lower()}_confusion.png"))
    return paths


def generate_all_reproduction_artifacts(output_dir: Path, dataset: DatasetBundle, smoke_results: dict[str, dict[str, float | np.ndarray]]) -> dict[str, Path | list[Path]]:
    figure_dir = ensure_dir(output_dir)
    artifacts: dict[str, Path | list[Path]] = {}
    artifacts["dataset_overview"] = plot_dataset_overview(dataset, figure_dir)
    artifacts["signal_wavelet"] = plot_signal_example(dataset, figure_dir)
    artifacts["rfemnn_schematic"] = plot_rfemnn_schematic(figure_dir)
    smoke_df = smoke_results_frame(smoke_results)
    artifacts["smoke_csv"] = save_dataframe(smoke_df, figure_dir / "local_smoke_benchmark_results.csv")
    artifacts["smoke_plot"] = plot_smoke_benchmarks(smoke_df, figure_dir)
    artifacts["smoke_confusions"] = plot_smoke_confusions(smoke_results, figure_dir)
    return artifacts


def artifact_manifest(artifact_paths: dict[str, Path | list[Path]]) -> pd.DataFrame:
    rows = []
    for key, value in artifact_paths.items():
        if isinstance(value, list):
            for path in value:
                rows.append({"artifact": key, "path": str(path)})
        else:
            rows.append({"artifact": key, "path": str(value)})
    return pd.DataFrame(rows)


REAL_TARGET_NAMES = ("crack_depth", "crack_position", "unbalance_mass", "unbalance_position")
REAL_TARGET_SCALES = np.asarray([1.0e-3, 42.0, 6.0, 42.0], dtype=np.float32)


@dataclass
class RealMatrixDatasetBundle:
    signals: np.ndarray
    matrices_m: np.ndarray
    matrices_c: np.ndarray
    matrices_k: np.ndarray
    base_lengths: np.ndarray
    rho_area: np.ndarray
    axial_stiffness: np.ndarray
    alpha_beta: np.ndarray
    disk_node_mass: np.ndarray
    support_node_k: np.ndarray
    support_node_c: np.ndarray
    total_length: np.ndarray
    targets_norm: np.ndarray
    targets_raw: np.ndarray
    feature_targets: np.ndarray
    metadata: pd.DataFrame
    target_names: list[str]


def _rotor_node_count(rotor: object) -> int:
    max_node = 0
    for elem in getattr(rotor, "shaft_elements", []):
        max_node = max(max_node, int(getattr(elem, "n", 0)) + 1)
    for elem in getattr(rotor, "disk_elements", []):
        max_node = max(max_node, int(getattr(elem, "n", 0)))
    for elem in getattr(rotor, "bearing_elements", []):
        max_node = max(max_node, int(getattr(elem, "n", 0)))
    return max_node + 1


def assemble_rotor_matrices(rotor: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    node_count = _rotor_node_count(rotor)
    mass = np.zeros((node_count, node_count), dtype=np.float32)
    damping = np.zeros((node_count, node_count), dtype=np.float32)
    stiffness = np.zeros((node_count, node_count), dtype=np.float32)

    for elem in getattr(rotor, "shaft_elements", []):
        n = int(getattr(elem, "n", 0))
        L = max(float(getattr(elem, "L", 0.0)), 1e-9)
        od = 0.5 * (_as_scalar(getattr(elem, "odl", 0.0)) + _as_scalar(getattr(elem, "odr", 0.0)))
        id_ = 0.5 * (_as_scalar(getattr(elem, "idl", 0.0)) + _as_scalar(getattr(elem, "idr", 0.0)))
        area = max(np.pi * (od**2 - id_**2) / 4.0, 1e-12)
        material = getattr(elem, "material", None)
        rho = _as_scalar(getattr(material, "rho", 0.0))
        young = _as_scalar(getattr(material, "E", 0.0))
        alpha = float(getattr(elem, "alpha", 0.0))
        beta = float(getattr(elem, "beta", 0.0))
        elem_mass = rho * area * L
        elem_stiffness = young * area / L
        local_m = (elem_mass / 6.0) * np.asarray([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32)
        local_k = elem_stiffness * np.asarray([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float32)
        local_c = alpha * local_m + beta * local_k
        idx = np.asarray([n, n + 1], dtype=int)
        mass[np.ix_(idx, idx)] += local_m
        stiffness[np.ix_(idx, idx)] += local_k
        damping[np.ix_(idx, idx)] += local_c

    for disk in getattr(rotor, "disk_elements", []):
        node = int(getattr(disk, "n", 0))
        mass[node, node] += _as_scalar(getattr(disk, "m", 0.0))

    for bearing in getattr(rotor, "bearing_elements", []):
        node = int(getattr(bearing, "n", 0))
        stiffness[node, node] += 0.5 * (_as_scalar(getattr(bearing, "kxx", 0.0)) + _as_scalar(getattr(bearing, "kyy", 0.0)))
        damping[node, node] += 0.5 * (_as_scalar(getattr(bearing, "cxx", 0.0)) + _as_scalar(getattr(bearing, "cyy", 0.0)))

    return mass, damping, stiffness


def extract_rotor_priors(rotor: object) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    node_count = _rotor_node_count(rotor)
    element_count = node_count - 1
    base_lengths = np.zeros(element_count, dtype=np.float32)
    rho_area = np.zeros(element_count, dtype=np.float32)
    axial_stiffness = np.zeros(element_count, dtype=np.float32)
    alpha_beta = np.zeros((element_count, 2), dtype=np.float32)
    disk_node_mass = np.zeros(node_count, dtype=np.float32)
    support_node_k = np.zeros(node_count, dtype=np.float32)
    support_node_c = np.zeros(node_count, dtype=np.float32)

    for elem in getattr(rotor, "shaft_elements", []):
        n = int(getattr(elem, "n", 0))
        L = max(float(getattr(elem, "L", 0.0)), 1e-9)
        od = 0.5 * (_as_scalar(getattr(elem, "odl", 0.0)) + _as_scalar(getattr(elem, "odr", 0.0)))
        id_ = 0.5 * (_as_scalar(getattr(elem, "idl", 0.0)) + _as_scalar(getattr(elem, "idr", 0.0)))
        area = max(np.pi * (od**2 - id_**2) / 4.0, 1e-12)
        material = getattr(elem, "material", None)
        rho = _as_scalar(getattr(material, "rho", 0.0))
        young = _as_scalar(getattr(material, "E", 0.0))
        base_lengths[n] = L
        rho_area[n] = rho * area
        axial_stiffness[n] = young * area
        alpha_beta[n, 0] = float(getattr(elem, "alpha", 0.0))
        alpha_beta[n, 1] = float(getattr(elem, "beta", 0.0))

    for disk in getattr(rotor, "disk_elements", []):
        node = int(getattr(disk, "n", 0))
        disk_node_mass[node] += _as_scalar(getattr(disk, "m", 0.0))

    for bearing in getattr(rotor, "bearing_elements", []):
        node = int(getattr(bearing, "n", 0))
        support_node_k[node] += 0.5 * (_as_scalar(getattr(bearing, "kxx", 0.0)) + _as_scalar(getattr(bearing, "kyy", 0.0)))
        support_node_c[node] += 0.5 * (_as_scalar(getattr(bearing, "cxx", 0.0)) + _as_scalar(getattr(bearing, "cyy", 0.0)))

    total_length = float(base_lengths.sum())
    return base_lengths, rho_area, axial_stiffness, alpha_beta, disk_node_mass, support_node_k, support_node_c, total_length


def position_index_to_axial_length(position_index: float, base_lengths: np.ndarray) -> float:
    node_positions = np.concatenate([[0.0], np.cumsum(np.asarray(base_lengths, dtype=np.float32))])
    clipped = float(np.clip(position_index, 0.0, len(node_positions) - 1.0))
    lower = int(np.floor(clipped))
    upper = int(np.ceil(clipped))
    frac = clipped - lower
    return float((1.0 - frac) * node_positions[lower] + frac * node_positions[upper])


def infer_fault_regimes(targets_raw: np.ndarray, crack_tol: float = 1.0e-8, unbalance_tol: float = 1.0e-8) -> np.ndarray:
    crack_active = targets_raw[:, 0] > crack_tol
    unbalance_active = targets_raw[:, 2] > unbalance_tol
    regimes = np.full(targets_raw.shape[0], "Healthy", dtype=object)
    regimes[np.logical_and(~crack_active, unbalance_active)] = "Unbalance"
    regimes[np.logical_and(crack_active, ~unbalance_active)] = "Crack"
    regimes[np.logical_and(crack_active, unbalance_active)] = "Unbalance+Crack"
    return regimes


def build_real_matrix_dataset(
    data_dir: Path,
    groups: tuple[int, ...] = (1, 2, 3, 5),
    max_parent_samples_per_group: int = 64,
    windows_per_signal: int = 1,
    window_size: int = 256,
    seed: int = 42,
    trusted_pickle: bool = False,
) -> RealMatrixDatasetBundle:
    seed_everything(seed)
    enable_ross_pickle_compat()
    rng = np.random.default_rng(seed)

    records: list[dict[str, float | int | str]] = []
    signals, mats_m, mats_c, mats_k, targets_raw, feature_targets = [], [], [], [], [], []
    base_lengths_list, rho_area_list, axial_stiffness_list, alpha_beta_list = [], [], [], []
    disk_mass_list, support_k_list, support_c_list, total_length_list = [], [], [], []

    for group in groups:
        arrays = {
            "signal": _load_numpy(data_dir, f"simulate_accelearation_crack{group}.npy"),
            "rotor": _load_numpy(data_dir, f"faulty_structure{group}.npy", trusted_pickle=trusted_pickle),
            "crack_depth": _load_numpy(data_dir, f"crack_depth{group}.npy"),
            "crack_position": _load_numpy(data_dir, f"crack_position{group}.npy"),
            "unbalance_mass": _load_numpy(data_dir, f"unbalance_mass{group}.npy"),
            "unbalance_position": _load_numpy(data_dir, f"unbalance_position{group}.npy"),
            "rotating_speed": _load_numpy(data_dir, f"rotating_speed{group}.npy"),
            "radius": _load_numpy(data_dir, f"radiusscope{group}.npy"),
        }
        available = min(len(arr) for arr in arrays.values())
        indices = np.arange(available)
        if available > max_parent_samples_per_group:
            indices = np.sort(rng.choice(indices, size=max_parent_samples_per_group, replace=False))

        for parent_idx in indices:
            signal_full = np.asarray(arrays["signal"][parent_idx], dtype=np.float32)
            if signal_full.size < window_size:
                continue
            rotor = arrays["rotor"][parent_idx]
            matrix_m, matrix_c, matrix_k = assemble_rotor_matrices(rotor)
            base_lengths, rho_area, axial_stiffness, alpha_beta, disk_node_mass, support_node_k, support_node_c, total_length = extract_rotor_priors(rotor)
            starts = np.linspace(0, signal_full.size - window_size, num=windows_per_signal, dtype=int)
            for start in starts:
                segment = signal_full[start : start + window_size]
                signals.append(segment)
                mats_m.append(matrix_m)
                mats_c.append(matrix_c)
                mats_k.append(matrix_k)
                base_lengths_list.append(base_lengths)
                rho_area_list.append(rho_area)
                axial_stiffness_list.append(axial_stiffness)
                alpha_beta_list.append(alpha_beta)
                disk_mass_list.append(disk_node_mass)
                support_k_list.append(support_node_k)
                support_c_list.append(support_node_c)
                total_length_list.append(total_length)
                feature_targets.append(time_features(segment))
                target_vec = np.asarray(
                    [
                        float(arrays["crack_depth"][parent_idx]),
                        float(arrays["crack_position"][parent_idx]),
                        float(arrays["unbalance_mass"][parent_idx]),
                        float(arrays["unbalance_position"][parent_idx]),
                    ],
                    dtype=np.float32,
                )
                targets_raw.append(target_vec)
                records.append(
                    {
                        "group": int(group),
                        "parent_index": int(parent_idx),
                        "window_start": int(start),
                        "rpm_hz": float(arrays["rotating_speed"][parent_idx]),
                        "radius": float(arrays["radius"][parent_idx]),
                        "crack_depth": float(target_vec[0]),
                        "crack_position": float(target_vec[1]),
                        "unbalance_mass": float(target_vec[2]),
                        "unbalance_position": float(target_vec[3]),
                    }
                )

    targets_raw_np = np.asarray(targets_raw, dtype=np.float32)
    targets_norm_np = targets_raw_np / REAL_TARGET_SCALES
    metadata = pd.DataFrame(records)
    return RealMatrixDatasetBundle(
        signals=np.asarray(signals, dtype=np.float32),
        matrices_m=np.asarray(mats_m, dtype=np.float32),
        matrices_c=np.asarray(mats_c, dtype=np.float32),
        matrices_k=np.asarray(mats_k, dtype=np.float32),
        base_lengths=np.asarray(base_lengths_list, dtype=np.float32),
        rho_area=np.asarray(rho_area_list, dtype=np.float32),
        axial_stiffness=np.asarray(axial_stiffness_list, dtype=np.float32),
        alpha_beta=np.asarray(alpha_beta_list, dtype=np.float32),
        disk_node_mass=np.asarray(disk_mass_list, dtype=np.float32),
        support_node_k=np.asarray(support_k_list, dtype=np.float32),
        support_node_c=np.asarray(support_c_list, dtype=np.float32),
        total_length=np.asarray(total_length_list, dtype=np.float32),
        targets_norm=targets_norm_np.astype(np.float32),
        targets_raw=targets_raw_np.astype(np.float32),
        feature_targets=np.asarray(feature_targets, dtype=np.float32),
        metadata=metadata,
        target_names=list(REAL_TARGET_NAMES),
    )


class MatrixEmbeddedRotorPINN(nn.Module):
    def __init__(self, node_dim: int, target_dim: int = 4, feature_dim: int = len(TIME_FEATURE_NAMES)) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.pool = nn.AdaptiveAvgPool1d(node_dim)
        self.signal_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(node_dim),
        )
        self.state_delta = nn.Sequential(nn.Linear(node_dim * 4, node_dim * 3), nn.Tanh())
        self.force_head = nn.Linear(node_dim * 2, node_dim)
        self.feature_head = nn.Linear(node_dim * 2, feature_dim)
        self.regressor = nn.Sequential(
            nn.Linear(node_dim * 6 + feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, target_dim),
            nn.Sigmoid(),
        )

    def forward(self, signal: torch.Tensor, matrix_m: torch.Tensor, matrix_c: torch.Tensor, matrix_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        accel_obs = self.pool(signal).squeeze(1)
        velocity_obs = torch.cumsum(accel_obs, dim=1) / float(self.node_dim)
        displacement_obs = torch.cumsum(velocity_obs, dim=1) / float(self.node_dim)
        encoded = self.signal_encoder(signal).mean(dim=1)
        delta = self.state_delta(torch.cat([accel_obs, velocity_obs, displacement_obs, encoded], dim=1))
        dx, dv, da = torch.chunk(delta, 3, dim=1)
        displacement = displacement_obs + 0.05 * dx
        velocity = velocity_obs + 0.05 * dv
        acceleration = accel_obs + 0.05 * da

        m_term = torch.bmm(matrix_m, acceleration.unsqueeze(-1)).squeeze(-1)
        c_term = torch.bmm(matrix_c, velocity.unsqueeze(-1)).squeeze(-1)
        k_term = torch.bmm(matrix_k, displacement.unsqueeze(-1)).squeeze(-1)
        force_hat = self.force_head(torch.cat([encoded, accel_obs], dim=1))
        residual = m_term + c_term + k_term - force_hat
        feature_pred = self.feature_head(torch.cat([encoded, residual], dim=1))
        diag_bundle = torch.cat([torch.diagonal(matrix_m, dim1=1, dim2=2), torch.diagonal(matrix_c, dim1=1, dim2=2), torch.diagonal(matrix_k, dim1=1, dim2=2)], dim=1)
        target_pred = self.regressor(torch.cat([encoded, accel_obs, residual, diag_bundle, feature_pred], dim=1))
        return target_pred, feature_pred, residual


@dataclass
class MatrixPinnResult:
    model: MatrixEmbeddedRotorPINN
    history: pd.DataFrame
    metrics: pd.DataFrame
    prediction_frame: pd.DataFrame
    split: SplitBundle


def train_matrix_embedded_pinn(
    dataset: RealMatrixDatasetBundle,
    split: SplitBundle | None = None,
    seed: int = 42,
    epochs: int = 20,
    lr: float = 1e-3,
) -> MatrixPinnResult:
    seed_everything(seed)
    split = split or stratified_split(pd.qcut(dataset.targets_raw[:, 2], q=4, labels=False, duplicates="drop").astype(int), seed=seed)

    train_idx, val_idx, test_idx = split.train_idx, split.val_idx, split.test_idx
    signal_scale = float(np.std(dataset.signals[train_idx]) + 1e-6)
    feature_mean = dataset.feature_targets[train_idx].mean(axis=0, keepdims=True)
    feature_std = dataset.feature_targets[train_idx].std(axis=0, keepdims=True) + 1e-6
    matrix_scale = max(
        float(np.max(np.abs(dataset.matrices_m[train_idx]))),
        float(np.max(np.abs(dataset.matrices_c[train_idx]))),
        float(np.max(np.abs(dataset.matrices_k[train_idx]))),
        1.0,
    )

    def _pack(indices: np.ndarray) -> tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy((dataset.signals[indices] / signal_scale)[:, None, :]).float(),
            torch.from_numpy((dataset.matrices_m[indices] / matrix_scale)).float(),
            torch.from_numpy((dataset.matrices_c[indices] / matrix_scale)).float(),
            torch.from_numpy((dataset.matrices_k[indices] / matrix_scale)).float(),
            torch.from_numpy(dataset.targets_norm[indices]).float(),
            torch.from_numpy(((dataset.feature_targets[indices] - feature_mean) / feature_std).astype(np.float32)).float(),
        )

    train_tensors = _pack(train_idx)
    val_tensors = _pack(val_idx)
    test_tensors = _pack(test_idx)
    model = MatrixEmbeddedRotorPINN(node_dim=dataset.matrices_m.shape[1], target_dim=dataset.targets_norm.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    history_rows: list[dict[str, float]] = []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        target_pred, feat_pred, residual = model(train_tensors[0], train_tensors[1], train_tensors[2], train_tensors[3])
        loss_target = mse(target_pred, train_tensors[4])
        loss_feature = mse(feat_pred, train_tensors[5])
        loss_physics = torch.mean(residual**2)
        loss = loss_target + 0.2 * loss_feature + 0.05 * loss_physics
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_target, val_feat, val_residual = model(val_tensors[0], val_tensors[1], val_tensors[2], val_tensors[3])
            val_loss_target = float(mse(val_target, val_tensors[4]))
            val_loss_feature = float(mse(val_feat, val_tensors[5]))
            val_loss_physics = float(torch.mean(val_residual**2))
            val_loss = val_loss_target + 0.2 * val_loss_feature + 0.05 * val_loss_physics
        history_rows.append(
            {
                "epoch": epoch + 1,
                "train_target_loss": float(loss_target.detach().item()),
                "train_feature_loss": float(loss_feature.detach().item()),
                "train_physics_loss": float(loss_physics.detach().item()),
                "val_target_loss": val_loss_target,
                "val_feature_loss": val_loss_feature,
                "val_physics_loss": val_loss_physics,
                "val_total_loss": val_loss,
            }
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_target, test_feat, test_residual = model(test_tensors[0], test_tensors[1], test_tensors[2], test_tensors[3])

    pred_norm = test_target.numpy()
    pred_raw = pred_norm * REAL_TARGET_SCALES
    true_raw = dataset.targets_raw[test_idx]
    feature_pred_raw = test_feat.numpy() * feature_std + feature_mean
    feature_true_raw = dataset.feature_targets[test_idx]
    residual_np = test_residual.numpy()

    metrics_rows = []
    for i, target_name in enumerate(dataset.target_names):
        mae = float(np.mean(np.abs(pred_raw[:, i] - true_raw[:, i])))
        rmse = float(np.sqrt(np.mean((pred_raw[:, i] - true_raw[:, i]) ** 2)))
        metrics_rows.append({"target": target_name, "mae": mae, "rmse": rmse})
    metrics_rows.append({"target": "physics_residual_l2", "mae": float(np.mean(np.sqrt(np.mean(residual_np**2, axis=1)))), "rmse": float(np.sqrt(np.mean(residual_np**2)))})
    metrics_rows.append({"target": "feature_reconstruction_mae", "mae": float(np.mean(np.abs(feature_pred_raw - feature_true_raw))), "rmse": float(np.sqrt(np.mean((feature_pred_raw - feature_true_raw) ** 2)))})

    prediction_frame = pd.DataFrame(
        {
            "sample_index": test_idx,
            "true_crack_depth": true_raw[:, 0],
            "pred_crack_depth": pred_raw[:, 0],
            "true_crack_position": true_raw[:, 1],
            "pred_crack_position": pred_raw[:, 1],
            "true_unbalance_mass": true_raw[:, 2],
            "pred_unbalance_mass": pred_raw[:, 2],
            "true_unbalance_position": true_raw[:, 3],
            "pred_unbalance_position": pred_raw[:, 3],
            "physics_residual_norm": np.sqrt(np.mean(residual_np**2, axis=1)),
        }
    )
    return MatrixPinnResult(
        model=model,
        history=pd.DataFrame(history_rows),
        metrics=pd.DataFrame(metrics_rows),
        prediction_frame=prediction_frame,
        split=split,
    )


def plot_rotor_matrix_triplet(dataset: RealMatrixDatasetBundle, output_dir: Path, sample_index: int = 0) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, matrix, title in zip(
        axes,
        [dataset.matrices_m[sample_index], dataset.matrices_c[sample_index], dataset.matrices_k[sample_index]],
        ["Mass matrix M", "Damping matrix C", "Stiffness matrix K"],
    ):
        im = ax.imshow(matrix, cmap="viridis", aspect="auto")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return save_figure(fig, output_dir / "actual_rotor_matrices.png")


def plot_matrix_pinn_history(result: MatrixPinnResult, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    history = result.history
    ax.plot(history["epoch"], history["train_target_loss"], label="train target")
    ax.plot(history["epoch"], history["val_target_loss"], label="val target")
    ax.plot(history["epoch"], history["train_physics_loss"], label="train physics")
    ax.plot(history["epoch"], history["val_physics_loss"], label="val physics")
    ax.set_title("Matrix-embedded PINN training history")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    return save_figure(fig, output_dir / "matrix_pinn_history.png")


def plot_matrix_pinn_predictions(result: MatrixPinnResult, output_dir: Path) -> Path:
    df = result.prediction_frame
    pairs = [
        ("true_crack_depth", "pred_crack_depth", "Crack depth"),
        ("true_crack_position", "pred_crack_position", "Crack position"),
        ("true_unbalance_mass", "pred_unbalance_mass", "Unbalance mass"),
        ("true_unbalance_position", "pred_unbalance_position", "Unbalance position"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (x_col, y_col, title) in zip(axes.flatten(), pairs):
        ax.scatter(df[x_col], df[y_col], alpha=0.7, color="#0f766e")
        low = min(df[x_col].min(), df[y_col].min())
        high = max(df[x_col].max(), df[y_col].max())
        ax.plot([low, high], [low, high], linestyle="--", color="black")
        ax.set_title(title)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
    return save_figure(fig, output_dir / "matrix_pinn_prediction_scatter.png")


def plot_matrix_pinn_residuals(result: MatrixPinnResult, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(result.prediction_frame["physics_residual_norm"], bins=20, ax=ax, color="#b91c1c")
    ax.set_title("Physics residual norm distribution")
    ax.set_xlabel("Residual L2 norm")
    return save_figure(fig, output_dir / "matrix_pinn_residual_hist.png")


def generate_actual_pinn_artifacts(output_dir: Path, dataset: RealMatrixDatasetBundle, result: MatrixPinnResult) -> dict[str, Path]:
    figure_dir = ensure_dir(output_dir)
    artifacts = {
        "matrix_heatmaps": plot_rotor_matrix_triplet(dataset, figure_dir),
        "pinn_history": plot_matrix_pinn_history(result, figure_dir),
        "pinn_predictions": plot_matrix_pinn_predictions(result, figure_dir),
        "pinn_residuals": plot_matrix_pinn_residuals(result, figure_dir),
        "pinn_metrics_csv": save_dataframe(result.metrics, figure_dir / "matrix_pinn_metrics.csv"),
        "pinn_predictions_csv": save_dataframe(result.prediction_frame, figure_dir / "matrix_pinn_predictions.csv"),
    }
    return artifacts


def assemble_mass_from_elements_torch(element_mass_coeff: torch.Tensor, disk_node_mass: torch.Tensor) -> torch.Tensor:
    batch, elem_count = element_mass_coeff.shape
    node_count = elem_count + 1
    out = torch.zeros(batch, node_count, node_count, device=element_mass_coeff.device, dtype=element_mass_coeff.dtype)
    for i in range(elem_count):
        c = element_mass_coeff[:, i]
        out[:, i, i] += 2.0 * c
        out[:, i, i + 1] += c
        out[:, i + 1, i] += c
        out[:, i + 1, i + 1] += 2.0 * c
    out = out + torch.diag_embed(disk_node_mass)
    return out


def assemble_stiffness_from_elements_torch(element_stiffness_coeff: torch.Tensor, support_node_k: torch.Tensor) -> torch.Tensor:
    batch, elem_count = element_stiffness_coeff.shape
    node_count = elem_count + 1
    out = torch.zeros(batch, node_count, node_count, device=element_stiffness_coeff.device, dtype=element_stiffness_coeff.dtype)
    for i in range(elem_count):
        c = element_stiffness_coeff[:, i]
        out[:, i, i] += c
        out[:, i, i + 1] -= c
        out[:, i + 1, i] -= c
        out[:, i + 1, i + 1] += c
    out = out + torch.diag_embed(support_node_k)
    return out


def assemble_damping_from_elements_torch(element_damping_coeff: torch.Tensor, support_node_c: torch.Tensor) -> torch.Tensor:
    batch, elem_count = element_damping_coeff.shape
    node_count = elem_count + 1
    out = torch.zeros(batch, node_count, node_count, device=element_damping_coeff.device, dtype=element_damping_coeff.dtype)
    for i in range(elem_count):
        c = element_damping_coeff[:, i]
        out[:, i, i] += 2.0 * c
        out[:, i, i + 1] += c
        out[:, i + 1, i] += c
        out[:, i + 1, i + 1] += 2.0 * c
    out = out + torch.diag_embed(support_node_c)
    return out


def build_psd_variation_matrix(factors: torch.Tensor) -> torch.Tensor:
    node_count = factors.shape[1]
    eye = torch.eye(node_count, device=factors.device, dtype=factors.dtype).unsqueeze(0)
    return eye + torch.bmm(factors, factors.transpose(1, 2)) / float(max(factors.shape[2], 1))


@dataclass
class StructuredRFEMNNResult:
    model: nn.Module
    history: pd.DataFrame
    metrics: pd.DataFrame
    prediction_frame: pd.DataFrame
    selection_pool: pd.DataFrame
    split: SplitBundle
    signal_scale: float
    feature_mean: np.ndarray
    feature_std: np.ndarray


class StructuredRFEMNN(nn.Module):
    def __init__(self, element_count: int, node_count: int, feature_dim: int = len(TIME_FEATURE_NAMES), rank: int = 6) -> None:
        super().__init__()
        self.element_count = element_count
        self.node_count = node_count
        self.rank = rank
        self.m_scale = 1.0
        self.c_scale = 1.0
        self.k_scale = 1.0
        self.signal_backbone = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.cnn_layers1 = nn.Sequential(nn.Linear(48, 96), nn.ReLU(), nn.Linear(96, element_count))
        self.parameter_hidden1 = nn.Sequential(nn.Linear(48 + 7, 96), nn.ReLU())
        self.parameter_hidden2 = nn.Sequential(nn.Linear(96, 48), nn.ReLU())
        self.mass_equation = nn.Linear(48, 1)
        self.stiffness_equation = nn.Linear(48, 1)
        self.damping_equation = nn.Linear(48, 1)
        self.node_parameter_layer = nn.Sequential(nn.Linear(48 + 6, 96), nn.ReLU(), nn.Linear(96, 3 * node_count))
        self.cnn_layers2 = nn.Sequential(nn.Linear(48 + 6, 128), nn.ReLU(), nn.Linear(128, 3 * node_count * rank))
        self.cnn_layers3 = nn.Sequential(nn.Linear(48 + 6 * node_count, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.force_head = nn.Linear(48 + 6, node_count)
        self.structure_proj = nn.Sequential(nn.Linear(3 * node_count, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU())
        self.solver_lstm = nn.LSTM(input_size=5, hidden_size=48, num_layers=2, batch_first=True)
        self.out3_features = nn.Linear(48, feature_dim)
        self.out2_positions = nn.Sequential(nn.Linear(64 + 48 + feature_dim, 64), nn.ReLU(), nn.Linear(64, 2), nn.Sigmoid())
        self.out1_severity = nn.Sequential(nn.Linear(64 + 48 + feature_dim + 2, 64), nn.ReLU(), nn.Linear(64, 2), nn.Sigmoid())
        self.out1_types = nn.Sequential(nn.Linear(2 + 2 + feature_dim, 32), nn.ReLU(), nn.Linear(32, 2))
        self.direct_position = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 2), nn.Sigmoid())
        self.direct_severity = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 2), nn.Sigmoid())

    def forward(
        self,
        signal: torch.Tensor,
        base_lengths: torch.Tensor,
        rho_area: torch.Tensor,
        axial_stiffness: torch.Tensor,
        alpha_beta: torch.Tensor,
        disk_node_mass: torch.Tensor,
        support_node_k: torch.Tensor,
        support_node_c: torch.Tensor,
        total_length: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        seq = self.signal_backbone(signal)
        global_latent = self.global_pool(seq).squeeze(-1)

        division_logits = self.cnn_layers1(global_latent)
        prior_logits = torch.log(base_lengths + 1e-6)
        division_scheme = torch.softmax(prior_logits + division_logits, dim=1)
        est_lengths = total_length.unsqueeze(1) * division_scheme

        base_m = rho_area * est_lengths / 6.0
        base_k = axial_stiffness / (est_lengths + 1e-6)
        base_d = alpha_beta[:, :, 0] * base_m + alpha_beta[:, :, 1] * base_k

        element_inputs = torch.cat(
            [
                global_latent.unsqueeze(1).expand(-1, self.element_count, -1),
                division_scheme.unsqueeze(-1),
                (est_lengths / (total_length.unsqueeze(1) + 1e-6)).unsqueeze(-1),
                torch.log1p(base_m).unsqueeze(-1),
                torch.log1p(base_k).unsqueeze(-1),
                torch.log1p(base_d).unsqueeze(-1),
                alpha_beta,
            ],
            dim=-1,
        )
        elem_hidden1 = self.parameter_hidden1(element_inputs)
        elem_hidden2 = self.parameter_hidden2(elem_hidden1)
        mass_gain = 1.0 + 0.35 * torch.tanh(self.mass_equation(elem_hidden2).squeeze(-1))
        stiffness_gain = 1.0 + 0.35 * torch.tanh(self.stiffness_equation(elem_hidden2).squeeze(-1))
        damping_gain = 1.0 + 0.35 * torch.tanh(self.damping_equation(elem_hidden2).squeeze(-1))
        est_m = torch.clamp(base_m * mass_gain, min=1e-8)
        est_k = torch.clamp(base_k * stiffness_gain, min=1e-8)
        est_d = torch.clamp(base_d * damping_gain, min=1e-8)

        parameter_summary = torch.stack(
            [
                torch.mean(est_m, dim=1),
                torch.mean(est_k, dim=1),
                torch.mean(est_d, dim=1),
                torch.std(est_m, dim=1),
                torch.std(est_k, dim=1),
                torch.std(est_d, dim=1),
            ],
            dim=1,
        )
        summary_scale = torch.tensor(
            [1.0, self.k_scale, self.c_scale, 1.0, self.k_scale, self.c_scale],
            device=signal.device,
            dtype=signal.dtype,
        ).unsqueeze(0)
        parameter_summary = parameter_summary / (summary_scale + 1e-6)

        node_delta = self.node_parameter_layer(torch.cat([global_latent, parameter_summary], dim=1)).view(signal.shape[0], 3, self.node_count)
        est_disk_mass = torch.clamp(disk_node_mass * (1.0 + 0.20 * torch.tanh(node_delta[:, 0])), min=0.0)
        est_support_k = torch.clamp(support_node_k * (1.0 + 0.20 * torch.tanh(node_delta[:, 1])), min=0.0)
        est_support_c = torch.clamp(support_node_c * (1.0 + 0.20 * torch.tanh(node_delta[:, 2])), min=0.0)

        raw_m = assemble_mass_from_elements_torch(est_m, est_disk_mass)
        raw_c = assemble_damping_from_elements_torch(est_d, est_support_c)
        raw_k = assemble_stiffness_from_elements_torch(est_k, est_support_k)

        variation_factors = self.cnn_layers2(torch.cat([global_latent, parameter_summary], dim=1)).view(signal.shape[0], 3, self.node_count, self.rank)
        var_m = build_psd_variation_matrix(variation_factors[:, 0])
        var_c = build_psd_variation_matrix(variation_factors[:, 1])
        var_k = build_psd_variation_matrix(variation_factors[:, 2])

        general_m = raw_m * var_m
        general_c = raw_c * var_c
        general_k = raw_k * var_k
        general_m = 0.5 * (general_m + general_m.transpose(1, 2))
        general_c = 0.5 * (general_c + general_c.transpose(1, 2))
        general_k = 0.5 * (general_k + general_k.transpose(1, 2))

        change_m = general_m - raw_m
        change_c = general_c - raw_c
        change_k = general_k - raw_k
        diag_change = torch.cat(
            [
                torch.diagonal(change_m, dim1=1, dim2=2),
                torch.diagonal(change_c, dim1=1, dim2=2),
                torch.diagonal(change_k, dim1=1, dim2=2),
            ],
            dim=1,
        )
        structure_embed = self.structure_proj(diag_change)

        accel_nodes = nn.functional.adaptive_avg_pool1d(signal, self.node_count).squeeze(1)
        velocity_nodes = torch.cumsum(accel_nodes, dim=1) / float(self.node_count)
        displacement_nodes = torch.cumsum(velocity_nodes, dim=1) / float(self.node_count)
        force_eq = self.force_head(torch.cat([global_latent, parameter_summary], dim=1))
        general_m_scaled = general_m / float(self.m_scale)
        general_c_scaled = general_c / float(self.c_scale)
        general_k_scaled = general_k / float(self.k_scale)
        physics_residual = (
            torch.bmm(general_m_scaled, accel_nodes.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(general_c_scaled, velocity_nodes.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(general_k_scaled, displacement_nodes.unsqueeze(-1)).squeeze(-1)
            - force_eq
        )
        denom = torch.diagonal(general_c_scaled, dim1=1, dim2=2) + torch.diagonal(general_k_scaled, dim1=1, dim2=2) + 1e-6
        qeq = torch.bmm(general_m_scaled, accel_nodes.unsqueeze(-1)).squeeze(-1) / denom

        solver_seq = torch.stack(
            [
                accel_nodes,
                velocity_nodes,
                displacement_nodes,
                qeq,
                torch.diagonal(change_k, dim1=1, dim2=2),
            ],
            dim=-1,
        )
        solver_out, _ = self.solver_lstm(solver_seq)
        vibration_features = self.out3_features(solver_out[:, -1, :])

        cnn3_in = torch.cat(
            [
                global_latent,
                torch.diagonal(raw_m, dim1=1, dim2=2),
                torch.diagonal(raw_c, dim1=1, dim2=2),
                torch.diagonal(raw_k, dim1=1, dim2=2),
                torch.diagonal(general_m, dim1=1, dim2=2),
                torch.diagonal(general_c, dim1=1, dim2=2),
                torch.diagonal(general_k, dim1=1, dim2=2),
            ],
            dim=1,
        )
        cnn3_latent = self.cnn_layers3(cnn3_in)
        position_struct = self.out2_positions(torch.cat([cnn3_latent, structure_embed, vibration_features], dim=1))
        position_direct = self.direct_position(global_latent)
        position_pred = 0.5 * position_struct + 0.5 * position_direct
        severity_struct = self.out1_severity(torch.cat([cnn3_latent, structure_embed, vibration_features, position_pred], dim=1))
        severity_direct = self.direct_severity(global_latent)
        severity_pred = 0.5 * severity_struct + 0.5 * severity_direct
        type_logits = self.out1_types(torch.cat([severity_pred, position_pred, vibration_features], dim=1))

        return {
            "division_scheme": division_scheme,
            "estimated_lengths": est_lengths,
            "base_m": base_m,
            "base_d": base_d,
            "base_k": base_k,
            "estimated_m": est_m,
            "estimated_d": est_d,
            "estimated_k": est_k,
            "estimated_s": est_k,
            "estimated_disk_mass": est_disk_mass,
            "estimated_support_k": est_support_k,
            "estimated_support_c": est_support_c,
            "raw_m": raw_m,
            "raw_c": raw_c,
            "raw_k": raw_k,
            "raw_s": raw_k,
            "variation_m": var_m,
            "variation_c": var_c,
            "variation_k": var_k,
            "variation_s": var_k,
            "general_m": general_m,
            "general_c": general_c,
            "general_k": general_k,
            "general_s": general_k,
            "structure_changes": diag_change,
            "physics_residual": physics_residual,
            "vibration_features": vibration_features,
            "position_pred": position_pred,
            "severity_pred": severity_pred,
            "type_logits": type_logits,
        }


def train_structured_rfemnn(
    dataset: RealMatrixDatasetBundle,
    split: SplitBundle | None = None,
    seed: int = 42,
    epochs: int = 20,
    lr: float = 1e-3,
    checkpoint_every: int = 3,
    patience: int = 50,
) -> StructuredRFEMNNResult:
    seed_everything(seed)
    split = split or stratified_split(pd.qcut(dataset.targets_raw[:, 2], q=4, labels=False, duplicates="drop").astype(int), seed=seed)
    train_idx, val_idx, test_idx = split.train_idx, split.val_idx, split.test_idx
    signal_scale = float(np.std(dataset.signals[train_idx]) + 1e-6)
    feature_mean = dataset.feature_targets[train_idx].mean(axis=0, keepdims=True)
    feature_std = dataset.feature_targets[train_idx].std(axis=0, keepdims=True) + 1e-6
    median_depth = float(np.median(dataset.targets_norm[train_idx, 0]))
    median_mass = float(np.median(dataset.targets_norm[train_idx, 2]))

    def _pack(indices: np.ndarray) -> dict[str, torch.Tensor]:
        signal = torch.from_numpy((dataset.signals[indices] / signal_scale)[:, None, :]).float()
        feature_target = torch.from_numpy(((dataset.feature_targets[indices] - feature_mean) / feature_std).astype(np.float32)).float()
        severity_target = torch.from_numpy(dataset.targets_norm[indices][:, [0, 2]]).float()
        position_target = torch.from_numpy(dataset.targets_norm[indices][:, [1, 3]]).float()
        type_proxy = torch.from_numpy(
            np.stack(
                [
                    (dataset.targets_norm[indices][:, 0] >= median_depth).astype(np.float32),
                    (dataset.targets_norm[indices][:, 2] >= median_mass).astype(np.float32),
                ],
                axis=1,
            )
        ).float()
        return {
            "signal": signal,
            "base_lengths": torch.from_numpy(dataset.base_lengths[indices]).float(),
            "rho_area": torch.from_numpy(dataset.rho_area[indices]).float(),
            "axial_stiffness": torch.from_numpy(dataset.axial_stiffness[indices]).float(),
            "alpha_beta": torch.from_numpy(dataset.alpha_beta[indices]).float(),
            "disk_node_mass": torch.from_numpy(dataset.disk_node_mass[indices]).float(),
            "support_node_k": torch.from_numpy(dataset.support_node_k[indices]).float(),
            "support_node_c": torch.from_numpy(dataset.support_node_c[indices]).float(),
            "total_length": torch.from_numpy(dataset.total_length[indices]).float(),
            "raw_m_true": torch.from_numpy(dataset.matrices_m[indices]).float(),
            "raw_c_true": torch.from_numpy(dataset.matrices_c[indices]).float(),
            "raw_k_true": torch.from_numpy(dataset.matrices_k[indices]).float(),
            "feature_target": feature_target,
            "severity_target": severity_target,
            "position_target": position_target,
            "type_proxy": type_proxy,
        }

    train_pack = _pack(train_idx)
    val_pack = _pack(val_idx)
    test_pack = _pack(test_idx)
    model = StructuredRFEMNN(element_count=dataset.base_lengths.shape[1], node_count=dataset.matrices_m.shape[1])
    model.m_scale = float(np.max(np.abs(dataset.matrices_m[train_idx])) + 1e-6)
    model.c_scale = float(np.max(np.abs(dataset.matrices_c[train_idx])) + 1e-6)
    model.k_scale = float(np.max(np.abs(dataset.matrices_k[train_idx])) + 1e-6)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()
    history_rows: list[dict[str, float]] = []
    candidate_pool_rows: list[dict[str, float | int]] = []
    candidate_pool_states: list[dict[str, torch.Tensor]] = []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    epochs_without_improve = 0

    true_m_elem = train_pack["rho_area"] * train_pack["base_lengths"] / 6.0
    true_k_elem = train_pack["axial_stiffness"] / (train_pack["base_lengths"] + 1e-6)
    true_d_elem = train_pack["alpha_beta"][:, :, 0] * true_m_elem + train_pack["alpha_beta"][:, :, 1] * true_k_elem
    val_true_m_elem = val_pack["rho_area"] * val_pack["base_lengths"] / 6.0
    val_true_k_elem = val_pack["axial_stiffness"] / (val_pack["base_lengths"] + 1e-6)
    val_true_d_elem = val_pack["alpha_beta"][:, :, 0] * val_true_m_elem + val_pack["alpha_beta"][:, :, 1] * val_true_k_elem
    m_elem_scale = float(torch.max(true_m_elem).item() + 1e-6)
    k_elem_scale = float(torch.max(true_k_elem).item() + 1e-6)
    d_elem_scale = float(torch.max(true_d_elem).item() + 1e-6)
    disk_scale = float(torch.max(train_pack["disk_node_mass"]).item() + 1e-6)
    support_k_scale = float(torch.max(train_pack["support_node_k"]).item() + 1e-6)
    support_c_scale = float(torch.max(train_pack["support_node_c"]).item() + 1e-6)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(
            train_pack["signal"],
            train_pack["base_lengths"],
            train_pack["rho_area"],
            train_pack["axial_stiffness"],
            train_pack["alpha_beta"],
            train_pack["disk_node_mass"],
            train_pack["support_node_k"],
            train_pack["support_node_c"],
            train_pack["total_length"],
        )
        loss_division = mse(out["estimated_lengths"], train_pack["base_lengths"])
        loss_param = (
            mse(out["estimated_m"] / m_elem_scale, true_m_elem / m_elem_scale)
            + mse(out["estimated_d"] / d_elem_scale, true_d_elem / d_elem_scale)
            + mse(out["estimated_k"] / k_elem_scale, true_k_elem / k_elem_scale)
        )
        loss_node = (
            mse(out["estimated_disk_mass"] / disk_scale, train_pack["disk_node_mass"] / disk_scale)
            + mse(out["estimated_support_k"] / support_k_scale, train_pack["support_node_k"] / support_k_scale)
            + mse(out["estimated_support_c"] / support_c_scale, train_pack["support_node_c"] / support_c_scale)
        )
        loss_raw = (
            mse(out["raw_m"] / model.m_scale, train_pack["raw_m_true"] / model.m_scale)
            + mse(out["raw_c"] / model.c_scale, train_pack["raw_c_true"] / model.c_scale)
            + mse(out["raw_k"] / model.k_scale, train_pack["raw_k_true"] / model.k_scale)
        )
        loss_physics = torch.mean(out["physics_residual"] ** 2)
        loss_feature = mse(out["vibration_features"], train_pack["feature_target"])
        loss_position = mse(out["position_pred"], train_pack["position_target"])
        loss_severity = mse(out["severity_pred"], train_pack["severity_target"])
        loss_type = bce(out["type_logits"], train_pack["type_proxy"])
        loss = 0.4 * loss_division + 0.6 * loss_param + 0.3 * loss_node + 0.5 * loss_raw + 0.1 * loss_physics + 0.3 * loss_feature + loss_position + loss_severity + 0.2 * loss_type
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(
                val_pack["signal"],
                val_pack["base_lengths"],
                val_pack["rho_area"],
                val_pack["axial_stiffness"],
                val_pack["alpha_beta"],
                val_pack["disk_node_mass"],
                val_pack["support_node_k"],
                val_pack["support_node_c"],
                val_pack["total_length"],
            )
            val_division_loss = mse(val_out["estimated_lengths"], val_pack["base_lengths"])
            val_param_loss = (
                mse(val_out["estimated_m"] / m_elem_scale, val_true_m_elem / m_elem_scale)
                + mse(val_out["estimated_d"] / d_elem_scale, val_true_d_elem / d_elem_scale)
                + mse(val_out["estimated_k"] / k_elem_scale, val_true_k_elem / k_elem_scale)
            )
            val_node_loss = (
                mse(val_out["estimated_disk_mass"] / disk_scale, val_pack["disk_node_mass"] / disk_scale)
                + mse(val_out["estimated_support_k"] / support_k_scale, val_pack["support_node_k"] / support_k_scale)
                + mse(val_out["estimated_support_c"] / support_c_scale, val_pack["support_node_c"] / support_c_scale)
            )
            val_raw_loss = (
                mse(val_out["raw_m"] / model.m_scale, val_pack["raw_m_true"] / model.m_scale)
                + mse(val_out["raw_c"] / model.c_scale, val_pack["raw_c_true"] / model.c_scale)
                + mse(val_out["raw_k"] / model.k_scale, val_pack["raw_k_true"] / model.k_scale)
            )
            val_physics_loss = torch.mean(val_out["physics_residual"] ** 2)
            val_feature_loss = mse(val_out["vibration_features"], val_pack["feature_target"])
            val_position_loss = mse(val_out["position_pred"], val_pack["position_target"])
            val_severity_loss = mse(val_out["severity_pred"], val_pack["severity_target"])
            val_type_loss = bce(val_out["type_logits"], val_pack["type_proxy"])
            val_loss = (
                0.4 * val_division_loss
                + 0.6 * val_param_loss
                + 0.3 * val_node_loss
                + 0.5 * val_raw_loss
                + 0.1 * val_physics_loss
                + 0.3 * val_feature_loss
                + val_position_loss
                + val_severity_loss
                + 0.2 * val_type_loss
            )
        history_rows.append(
            {
                "epoch": epoch + 1,
                "train_total_loss": float(loss.detach().item()),
                "train_division_loss": float(loss_division.detach().item()),
                "train_param_loss": float(loss_param.detach().item()),
                "train_node_loss": float(loss_node.detach().item()),
                "train_raw_matrix_loss": float(loss_raw.detach().item()),
                "train_physics_loss": float(loss_physics.detach().item()),
                "val_total_loss": float(val_loss.detach().item()),
                "val_position_loss": float(val_position_loss.detach().item()),
                "val_severity_loss": float(val_severity_loss.detach().item()),
                "val_type_loss": float(val_type_loss.detach().item()),
                "val_feature_loss": float(val_feature_loss.detach().item()),
            }
        )
        if (epoch + 1) % checkpoint_every == 0 or epoch == epochs - 1:
            selection_score = float((100.0 * val_type_loss + 100.0 * (val_position_loss + val_severity_loss) + val_feature_loss).detach().item())
            candidate_pool_rows.append(
                {
                    "epoch": epoch + 1,
                    "val_total_loss": float(val_loss.detach().item()),
                    "val_position_loss": float(val_position_loss.detach().item()),
                    "val_severity_loss": float(val_severity_loss.detach().item()),
                    "val_type_loss": float(val_type_loss.detach().item()),
                    "val_feature_loss": float(val_feature_loss.detach().item()),
                    "selection_score": selection_score,
                }
            )
            candidate_pool_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        if float(val_loss) < best_val:
            best_val = float(val_loss)
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
        if epochs_without_improve >= patience:
            break
    if not candidate_pool_states:
        candidate_pool_rows.append(
            {
                "epoch": len(history_rows),
                "val_total_loss": float(best_val),
                "val_position_loss": float("nan"),
                "val_severity_loss": float("nan"),
                "val_type_loss": float("nan"),
                "val_feature_loss": float("nan"),
                "selection_score": float(best_val),
            }
        )
        candidate_pool_states.append(best_state)
    selection_pool = pd.DataFrame(candidate_pool_rows)
    selected_idx = int(selection_pool["selection_score"].astype(float).idxmin())
    selection_pool["selected"] = 0
    selection_pool.loc[selected_idx, "selected"] = 1
    model.load_state_dict(candidate_pool_states[selected_idx])
    model.eval()
    with torch.no_grad():
        test_out = model(
            test_pack["signal"],
            test_pack["base_lengths"],
            test_pack["rho_area"],
            test_pack["axial_stiffness"],
            test_pack["alpha_beta"],
            test_pack["disk_node_mass"],
            test_pack["support_node_k"],
            test_pack["support_node_c"],
            test_pack["total_length"],
        )

    pred_severity_norm = test_out["severity_pred"].numpy()
    pred_severity_raw = pred_severity_norm * REAL_TARGET_SCALES[[0, 2]]
    true_severity_raw = dataset.targets_raw[test_idx][:, [0, 2]]
    pred_positions_norm = test_out["position_pred"].numpy()
    pred_positions_raw = pred_positions_norm * REAL_TARGET_SCALES[[1, 3]]
    true_positions_raw = dataset.targets_raw[test_idx][:, [1, 3]]
    pred_types = (torch.sigmoid(test_out["type_logits"]).numpy() >= 0.5).astype(int)
    true_types = test_pack["type_proxy"].numpy().astype(int)
    pred_features_raw = test_out["vibration_features"].numpy() * feature_std + feature_mean
    true_features_raw = dataset.feature_targets[test_idx]
    predicted_lengths = test_out["estimated_lengths"].numpy()
    true_lengths = dataset.base_lengths[test_idx]
    predicted_m = test_out["estimated_m"].numpy()
    predicted_d = test_out["estimated_d"].numpy()
    predicted_k = test_out["estimated_k"].numpy()
    true_m_test = (test_pack["rho_area"] * test_pack["base_lengths"] / 6.0).numpy()
    true_k_test = (test_pack["axial_stiffness"] / (test_pack["base_lengths"] + 1e-6)).numpy()
    true_d_test = (
        test_pack["alpha_beta"][:, :, 0] * (test_pack["rho_area"] * test_pack["base_lengths"] / 6.0)
        + test_pack["alpha_beta"][:, :, 1] * (test_pack["axial_stiffness"] / (test_pack["base_lengths"] + 1e-6))
    ).numpy()
    variation_m_eigs = np.linalg.eigvalsh(test_out["variation_m"].numpy())
    variation_c_eigs = np.linalg.eigvalsh(test_out["variation_c"].numpy())
    variation_k_eigs = np.linalg.eigvalsh(test_out["variation_k"].numpy())
    rel_m = np.abs(predicted_m - true_m_test) / (np.abs(true_m_test) + 1e-6)
    rel_d = np.abs(predicted_d - true_d_test) / (np.abs(true_d_test) + 1e-6)
    rel_k = np.abs(predicted_k - true_k_test) / (np.abs(true_k_test) + 1e-6)
    eye = np.eye(test_out["variation_m"].shape[-1], dtype=np.float32)[None, :, :]
    variation_m_shift = np.linalg.norm(test_out["variation_m"].numpy() - eye, axis=(1, 2))
    variation_c_shift = np.linalg.norm(test_out["variation_c"].numpy() - eye, axis=(1, 2))
    variation_k_shift = np.linalg.norm(test_out["variation_k"].numpy() - eye, axis=(1, 2))
    crack_loc_percent_err = []
    unbalance_loc_percent_err = []
    for local_row, sample_index in enumerate(test_idx):
        base_len = dataset.base_lengths[sample_index]
        total_len = float(dataset.total_length[sample_index]) + 1e-6
        true_crack_len = position_index_to_axial_length(float(true_positions_raw[local_row, 0]), base_len)
        pred_crack_len = position_index_to_axial_length(float(pred_positions_raw[local_row, 0]), base_len)
        true_unbalance_len = position_index_to_axial_length(float(true_positions_raw[local_row, 1]), base_len)
        pred_unbalance_len = position_index_to_axial_length(float(pred_positions_raw[local_row, 1]), base_len)
        crack_loc_percent_err.append(abs(pred_crack_len - true_crack_len) / total_len * 100.0)
        unbalance_loc_percent_err.append(abs(pred_unbalance_len - true_unbalance_len) / total_len * 100.0)
    crack_loc_percent_err = np.asarray(crack_loc_percent_err, dtype=np.float32)
    unbalance_loc_percent_err = np.asarray(unbalance_loc_percent_err, dtype=np.float32)
    raw_symmetry = max(
        float(np.max(np.abs(test_out["raw_m"].numpy() - np.swapaxes(test_out["raw_m"].numpy(), 1, 2)))),
        float(np.max(np.abs(test_out["raw_c"].numpy() - np.swapaxes(test_out["raw_c"].numpy(), 1, 2)))),
        float(np.max(np.abs(test_out["raw_k"].numpy() - np.swapaxes(test_out["raw_k"].numpy(), 1, 2)))),
    )
    general_symmetry = max(
        float(np.max(np.abs(test_out["general_m"].numpy() - np.swapaxes(test_out["general_m"].numpy(), 1, 2)))),
        float(np.max(np.abs(test_out["general_c"].numpy() - np.swapaxes(test_out["general_c"].numpy(), 1, 2)))),
        float(np.max(np.abs(test_out["general_k"].numpy() - np.swapaxes(test_out["general_k"].numpy(), 1, 2)))),
    )
    inferred_regimes = infer_fault_regimes(dataset.targets_raw)
    unique_regimes, regime_counts = np.unique(inferred_regimes, return_counts=True)

    metrics_rows = [
        {"target": "crack_depth", "mae": float(np.mean(np.abs(pred_severity_raw[:, 0] - true_severity_raw[:, 0]))), "rmse": float(np.sqrt(np.mean((pred_severity_raw[:, 0] - true_severity_raw[:, 0]) ** 2)))},
        {"target": "unbalance_mass", "mae": float(np.mean(np.abs(pred_severity_raw[:, 1] - true_severity_raw[:, 1]))), "rmse": float(np.sqrt(np.mean((pred_severity_raw[:, 1] - true_severity_raw[:, 1]) ** 2)))},
        {"target": "crack_position", "mae": float(np.mean(np.abs(pred_positions_raw[:, 0] - true_positions_raw[:, 0]))), "rmse": float(np.sqrt(np.mean((pred_positions_raw[:, 0] - true_positions_raw[:, 0]) ** 2)))},
        {"target": "unbalance_position", "mae": float(np.mean(np.abs(pred_positions_raw[:, 1] - true_positions_raw[:, 1]))), "rmse": float(np.sqrt(np.mean((pred_positions_raw[:, 1] - true_positions_raw[:, 1]) ** 2)))},
        {"target": "severity_bin_proxy_accuracy", "mae": float(np.mean(pred_types == true_types)), "rmse": float(np.sqrt(np.mean((pred_types - true_types) ** 2)))},
        {"target": "feature_reconstruction_mae", "mae": float(np.mean(np.abs(pred_features_raw - true_features_raw))), "rmse": float(np.sqrt(np.mean((pred_features_raw - true_features_raw) ** 2)))},
        {"target": "physics_residual_l2", "mae": float(np.mean(np.sqrt(np.mean(test_out["physics_residual"].numpy() ** 2, axis=1)))), "rmse": float(np.sqrt(np.mean(test_out["physics_residual"].numpy() ** 2)))},
        {"target": "division_scheme_mae", "mae": float(np.mean(np.abs(predicted_lengths - true_lengths))), "rmse": float(np.sqrt(np.mean((predicted_lengths - true_lengths) ** 2)))},
        {"target": "element_m_mae", "mae": float(np.mean(np.abs(predicted_m - true_m_test))), "rmse": float(np.sqrt(np.mean((predicted_m - true_m_test) ** 2)))},
        {"target": "element_d_mae", "mae": float(np.mean(np.abs(predicted_d - true_d_test))), "rmse": float(np.sqrt(np.mean((predicted_d - true_d_test) ** 2)))},
        {"target": "element_s_mae", "mae": float(np.mean(np.abs(predicted_k - true_k_test))), "rmse": float(np.sqrt(np.mean((predicted_k - true_k_test) ** 2)))},
        {"target": "element_m_rel_mae", "mae": float(np.mean(rel_m)), "rmse": float(np.sqrt(np.mean(rel_m**2)))},
        {"target": "element_d_rel_mae", "mae": float(np.mean(rel_d)), "rmse": float(np.sqrt(np.mean(rel_d**2)))},
        {"target": "element_s_rel_mae", "mae": float(np.mean(rel_k)), "rmse": float(np.sqrt(np.mean(rel_k**2)))},
        {"target": "variation_m_min_eig", "mae": float(np.min(variation_m_eigs)), "rmse": float(np.mean(np.min(variation_m_eigs, axis=1)))},
        {"target": "variation_d_min_eig", "mae": float(np.min(variation_c_eigs)), "rmse": float(np.mean(np.min(variation_c_eigs, axis=1)))},
        {"target": "variation_s_min_eig", "mae": float(np.min(variation_k_eigs)), "rmse": float(np.mean(np.min(variation_k_eigs, axis=1)))},
        {"target": "variation_m_shift_norm", "mae": float(np.mean(variation_m_shift)), "rmse": float(np.sqrt(np.mean(variation_m_shift**2)))},
        {"target": "variation_d_shift_norm", "mae": float(np.mean(variation_c_shift)), "rmse": float(np.sqrt(np.mean(variation_c_shift**2)))},
        {"target": "variation_s_shift_norm", "mae": float(np.mean(variation_k_shift)), "rmse": float(np.sqrt(np.mean(variation_k_shift**2)))},
        {"target": "crack_location_percent_mae", "mae": float(np.mean(crack_loc_percent_err)), "rmse": float(np.sqrt(np.mean(crack_loc_percent_err**2)))},
        {"target": "unbalance_location_percent_mae", "mae": float(np.mean(unbalance_loc_percent_err)), "rmse": float(np.sqrt(np.mean(unbalance_loc_percent_err**2)))},
        {"target": "mean_location_percent_mae", "mae": float(np.mean(np.concatenate([crack_loc_percent_err, unbalance_loc_percent_err]))), "rmse": float(np.sqrt(np.mean(np.concatenate([crack_loc_percent_err, unbalance_loc_percent_err]) ** 2)))},
        {"target": "raw_matrix_symmetry_maxabs", "mae": raw_symmetry, "rmse": raw_symmetry},
        {"target": "general_matrix_symmetry_maxabs", "mae": general_symmetry, "rmse": general_symmetry},
        {"target": "fault_regime_class_count", "mae": float(len(unique_regimes)), "rmse": float(np.max(regime_counts))},
    ]
    prediction_frame = pd.DataFrame(
        {
            "sample_index": test_idx,
            "true_crack_depth": true_severity_raw[:, 0],
            "pred_crack_depth": pred_severity_raw[:, 0],
            "true_unbalance_mass": true_severity_raw[:, 1],
            "pred_unbalance_mass": pred_severity_raw[:, 1],
            "true_crack_position": true_positions_raw[:, 0],
            "pred_crack_position": pred_positions_raw[:, 0],
            "true_unbalance_position": true_positions_raw[:, 1],
            "pred_unbalance_position": pred_positions_raw[:, 1],
            "type_proxy_crack_true": true_types[:, 0],
            "type_proxy_crack_pred": pred_types[:, 0],
            "type_proxy_unbalance_true": true_types[:, 1],
            "type_proxy_unbalance_pred": pred_types[:, 1],
            "physics_residual_norm": np.sqrt(np.mean(test_out["physics_residual"].numpy() ** 2, axis=1)),
            "crack_location_percent_error": crack_loc_percent_err,
            "unbalance_location_percent_error": unbalance_loc_percent_err,
        }
    )
    return StructuredRFEMNNResult(
        model=model,
        history=pd.DataFrame(history_rows),
        metrics=pd.DataFrame(metrics_rows),
        prediction_frame=prediction_frame,
        selection_pool=selection_pool,
        split=split,
        signal_scale=signal_scale,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )


def plot_fe_division_estimation(dataset: RealMatrixDatasetBundle, result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    idx = result.split.test_idx[:1]
    sample = {
        "signal": torch.from_numpy((dataset.signals[idx] / result.signal_scale)[:, None, :]).float(),
        "base_lengths": torch.from_numpy(dataset.base_lengths[idx]).float(),
        "rho_area": torch.from_numpy(dataset.rho_area[idx]).float(),
        "axial_stiffness": torch.from_numpy(dataset.axial_stiffness[idx]).float(),
        "alpha_beta": torch.from_numpy(dataset.alpha_beta[idx]).float(),
        "disk_node_mass": torch.from_numpy(dataset.disk_node_mass[idx]).float(),
        "support_node_k": torch.from_numpy(dataset.support_node_k[idx]).float(),
        "support_node_c": torch.from_numpy(dataset.support_node_c[idx]).float(),
        "total_length": torch.from_numpy(dataset.total_length[idx]).float(),
    }
    result.model.eval()
    with torch.no_grad():
        out = result.model(**sample)
    true_len = dataset.base_lengths[idx[0]]
    pred_len = out["estimated_lengths"].numpy()[0]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(true_len, label="True FE division", linewidth=2)
    ax.plot(pred_len, label="Estimated FE division", linewidth=2)
    ax.set_title("CNN layers 1 -> finite element division scheme")
    ax.set_xlabel("Element index")
    ax.set_ylabel("Estimated element length")
    ax.legend()
    return save_figure(fig, output_dir / "structured_fe_division_scheme.png")


def plot_element_dynamic_parameters(dataset: RealMatrixDatasetBundle, result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    idx = result.split.test_idx[:1]
    sample = {
        "signal": torch.from_numpy((dataset.signals[idx] / result.signal_scale)[:, None, :]).float(),
        "base_lengths": torch.from_numpy(dataset.base_lengths[idx]).float(),
        "rho_area": torch.from_numpy(dataset.rho_area[idx]).float(),
        "axial_stiffness": torch.from_numpy(dataset.axial_stiffness[idx]).float(),
        "alpha_beta": torch.from_numpy(dataset.alpha_beta[idx]).float(),
        "disk_node_mass": torch.from_numpy(dataset.disk_node_mass[idx]).float(),
        "support_node_k": torch.from_numpy(dataset.support_node_k[idx]).float(),
        "support_node_c": torch.from_numpy(dataset.support_node_c[idx]).float(),
        "total_length": torch.from_numpy(dataset.total_length[idx]).float(),
    }
    result.model.eval()
    with torch.no_grad():
        out = result.model(**sample)
    true_m = dataset.rho_area[idx[0]] * dataset.base_lengths[idx[0]] / 6.0
    true_s = dataset.axial_stiffness[idx[0]] / (dataset.base_lengths[idx[0]] + 1e-6)
    true_d = dataset.alpha_beta[idx[0], :, 0] * true_m + dataset.alpha_beta[idx[0], :, 1] * true_s
    pred_m = out["estimated_m"].numpy()[0]
    pred_s = out["estimated_s"].numpy()[0]
    pred_d = out["estimated_d"].numpy()[0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, truth, pred, title in zip(
        axes,
        [true_m, true_s, true_d],
        [pred_m, pred_s, pred_d],
        ["Estimated element mass coefficients", "Estimated element stiffness coefficients", "Estimated element damping coefficients"],
    ):
        ax.plot(truth, label="True", linewidth=2)
        ax.plot(pred, label="Estimated", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Element index")
        ax.legend()
    return save_figure(fig, output_dir / "structured_element_parameters.png")


def plot_variation_and_general_matrices(dataset: RealMatrixDatasetBundle, result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    idx = result.split.test_idx[:1]
    sample = {
        "signal": torch.from_numpy((dataset.signals[idx] / result.signal_scale)[:, None, :]).float(),
        "base_lengths": torch.from_numpy(dataset.base_lengths[idx]).float(),
        "rho_area": torch.from_numpy(dataset.rho_area[idx]).float(),
        "axial_stiffness": torch.from_numpy(dataset.axial_stiffness[idx]).float(),
        "alpha_beta": torch.from_numpy(dataset.alpha_beta[idx]).float(),
        "disk_node_mass": torch.from_numpy(dataset.disk_node_mass[idx]).float(),
        "support_node_k": torch.from_numpy(dataset.support_node_k[idx]).float(),
        "support_node_c": torch.from_numpy(dataset.support_node_c[idx]).float(),
        "total_length": torch.from_numpy(dataset.total_length[idx]).float(),
    }
    result.model.eval()
    with torch.no_grad():
        out = result.model(**sample)
    mats = [
        out["raw_m"].numpy()[0],
        out["variation_m"].numpy()[0],
        out["general_m"].numpy()[0],
        out["raw_c"].numpy()[0],
        out["variation_c"].numpy()[0],
        out["general_c"].numpy()[0],
        out["raw_k"].numpy()[0],
        out["variation_k"].numpy()[0],
        out["general_k"].numpy()[0],
    ]
    titles = [
        "Raw mimic M",
        "PSD variation M",
        "General mimic M",
        "Raw mimic D",
        "PSD variation D",
        "General mimic D",
        "Raw mimic S",
        "PSD variation S",
        "General mimic S",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for ax, mat, title in zip(axes.flatten(), mats, titles):
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return save_figure(fig, output_dir / "structured_variation_general_matrices.png")


def plot_psd_variation_spectra(dataset: RealMatrixDatasetBundle, result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    idx = result.split.test_idx[:1]
    sample = {
        "signal": torch.from_numpy((dataset.signals[idx] / result.signal_scale)[:, None, :]).float(),
        "base_lengths": torch.from_numpy(dataset.base_lengths[idx]).float(),
        "rho_area": torch.from_numpy(dataset.rho_area[idx]).float(),
        "axial_stiffness": torch.from_numpy(dataset.axial_stiffness[idx]).float(),
        "alpha_beta": torch.from_numpy(dataset.alpha_beta[idx]).float(),
        "disk_node_mass": torch.from_numpy(dataset.disk_node_mass[idx]).float(),
        "support_node_k": torch.from_numpy(dataset.support_node_k[idx]).float(),
        "support_node_c": torch.from_numpy(dataset.support_node_c[idx]).float(),
        "total_length": torch.from_numpy(dataset.total_length[idx]).float(),
    }
    result.model.eval()
    with torch.no_grad():
        out = result.model(**sample)
    eig_sets = [
        np.sort(np.linalg.eigvalsh(out["variation_m"].numpy()[0])),
        np.sort(np.linalg.eigvalsh(out["variation_c"].numpy()[0])),
        np.sort(np.linalg.eigvalsh(out["variation_k"].numpy()[0])),
    ]
    labels = ["Variation M", "Variation D", "Variation S"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for eigs, label in zip(eig_sets, labels):
        ax.plot(eigs, marker="o", linewidth=1.5, markersize=3, label=f"{label} min eig={eigs.min():.3e}")
    ax.axhline(0.0, linestyle="--", color="black")
    ax.set_title("Symmetric PSD variation matrices eigenvalue spectra")
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel("Eigenvalue")
    ax.legend()
    return save_figure(fig, output_dir / "structured_psd_variation_spectra.png")


def plot_structured_rfemnn_history(result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    hist = result.history
    ax.plot(hist["epoch"], hist["train_total_loss"], label="train total")
    ax.plot(hist["epoch"], hist["val_total_loss"], label="val total")
    ax.plot(hist["epoch"], hist["train_physics_loss"], label="train physics")
    ax.plot(hist["epoch"], hist["train_raw_matrix_loss"], label="train raw matrix")
    ax.plot(hist["epoch"], hist["train_node_loss"], label="train node priors")
    ax.set_title("Structured RFEMNN training history")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    return save_figure(fig, output_dir / "structured_rfemnn_history.png")


def plot_model_pool_selection(result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(10, 5))
    pool = result.selection_pool.copy()
    ax1.plot(pool["epoch"], pool["val_total_loss"], marker="o", label="val total loss", color="#0f766e")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation total loss", color="#0f766e")
    ax1.tick_params(axis="y", labelcolor="#0f766e")
    ax2 = ax1.twinx()
    ax2.plot(pool["epoch"], pool["selection_score"], marker="s", label="selection score", color="#b45309")
    ax2.set_ylabel("Selection score", color="#b45309")
    ax2.tick_params(axis="y", labelcolor="#b45309")
    selected = pool[pool["selected"] == 1]
    if not selected.empty:
        ax1.scatter(selected["epoch"], selected["val_total_loss"], s=120, color="#dc2626", label="selected checkpoint", zorder=5)
    ax1.set_title("Model-pool checkpoint selection (every 3 epochs)")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
    return save_figure(fig, output_dir / "structured_model_pool_selection.png")


def plot_structured_predictions(result: StructuredRFEMNNResult, output_dir: Path) -> Path:
    df = result.prediction_frame
    pairs = [
        ("true_crack_depth", "pred_crack_depth", "Crack depth"),
        ("true_unbalance_mass", "pred_unbalance_mass", "Unbalance mass"),
        ("true_crack_position", "pred_crack_position", "Crack position"),
        ("true_unbalance_position", "pred_unbalance_position", "Unbalance position"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (x_col, y_col, title) in zip(axes.flatten(), pairs):
        ax.scatter(df[x_col], df[y_col], alpha=0.75, color="#0f766e")
        lo, hi = min(df[x_col].min(), df[y_col].min()), max(df[x_col].max(), df[y_col].max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black")
        ax.set_title(title)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
    return save_figure(fig, output_dir / "structured_rfemnn_predictions.png")


def build_fault_regime_summary(dataset: RealMatrixDatasetBundle) -> pd.DataFrame:
    regimes = infer_fault_regimes(dataset.targets_raw)
    values, counts = np.unique(regimes, return_counts=True)
    summary = pd.DataFrame({"fault_regime": values, "count": counts})
    summary["fraction"] = summary["count"] / float(summary["count"].sum())
    return summary.sort_values("fault_regime").reset_index(drop=True)


def generate_structured_rfemnn_artifacts(output_dir: Path, dataset: RealMatrixDatasetBundle, result: StructuredRFEMNNResult) -> dict[str, Path]:
    figure_dir = ensure_dir(output_dir)
    artifacts = {
        "fe_division": plot_fe_division_estimation(dataset, result, figure_dir),
        "element_parameters": plot_element_dynamic_parameters(dataset, result, figure_dir),
        "variation_general_matrices": plot_variation_and_general_matrices(dataset, result, figure_dir),
        "psd_spectra": plot_psd_variation_spectra(dataset, result, figure_dir),
        "training_history": plot_structured_rfemnn_history(result, figure_dir),
        "model_pool_selection": plot_model_pool_selection(result, figure_dir),
        "prediction_scatter": plot_structured_predictions(result, figure_dir),
        "metrics_csv": save_dataframe(result.metrics, figure_dir / "structured_rfemnn_metrics.csv"),
        "predictions_csv": save_dataframe(result.prediction_frame, figure_dir / "structured_rfemnn_predictions.csv"),
    }
    return artifacts
