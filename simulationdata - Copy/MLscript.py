import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
DATA_DIR     = r"C:\Users\maxxa\Downloads\simulationdata"
DATASET_PATH = os.path.join(DATA_DIR, "shaper_dataset_9pt.npz")
PLOT_DIR     = os.path.join(DATA_DIR, "ml_report_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

ADC_BITS     = 12       # Simulated ADC resolution (10 or 12 bit)
ADC_MARGIN   = 1.05     # Full-scale V_ref = 1.05 * max amplitude
RANDOM_SEED  = 42
EPOCHS       = 160
BATCH_SIZE   = 128
LR           = 3e-3
SHOW_PLOTS   = True     # Set False to save PNGs silently without popups

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
})

# ==============================================================================
# 2. DATA LOADING & EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
raw = np.load(DATASET_PATH)
X_raw = raw["waveforms"]       # Shape: (N, 9) in mV
y_raw = raw["energies_kev"]    # Shape: (N,) in keV
t_ns  = raw["time_ns"]         # Shape: (9,) in ns

feat_cols = [f"S{i}_{t_ns[i]:.0f}ns" for i in range(X_raw.shape[1])]
df_raw = pd.DataFrame(X_raw, columns=feat_cols)
df_raw["energy_keV"] = y_raw

print("=" * 80)
print("SECTION 1: EXPLORATORY DATA ANALYSIS (RAW DATASET)")
print("=" * 80)
print(f"Raw dataset shape       : {df_raw.shape[0]} events x {df_raw.shape[1]} columns")
print(f"Sampling instants (ns)  : {np.round(t_ns, 2)}")

# --- Missing, Infinite & Anomalous Value Audit ---
nan_per_col = df_raw.isna().sum()
inf_per_col = np.isinf(df_raw.to_numpy(dtype=np.float64)).sum(axis=0)
flatline_rows = (np.nanstd(X_raw, axis=1) == 0).sum()

audit_df = pd.DataFrame({
    "NaN_Count": nan_per_col.values,
    "NaN_Pct": (nan_per_col.values / len(df_raw)) * 100.0,
    "Inf_Count": inf_per_col,
}, index=df_raw.columns)

print("\n--- Missing & Infinite Value Audit ---")
print(audit_df.to_string())
print(f"Zero-variance (flatline) waveforms detected: {flatline_rows}")

# --- Summary Statistics ---
desc = df_raw.describe().T
desc["skewness"] = df_raw.skew(numeric_only=True)
desc["kurtosis"] = df_raw.kurtosis(numeric_only=True)
print("\n--- Summary Statistics (mV for S0-S8, keV for target) ---")
print(desc[["count", "mean", "std", "min", "50%", "max", "skewness", "kurtosis"]].round(4).to_string())
desc.to_csv(os.path.join(PLOT_DIR, "summary_statistics.csv"))

# ==============================================================================
# 3. DATA PREPROCESSING
# ==============================================================================
print("\n" + "=" * 80)
print("SECTION 2: DATA PREPROCESSING")
print("=" * 80)

# 3.1 Handle missing / infinite values
finite_mask = np.isfinite(df_raw.to_numpy(dtype=np.float64)).all(axis=1)
n_dropped = int((~finite_mask).sum())
df_clean = df_raw.loc[finite_mask].reset_index(drop=True)
print(f"1. Missing/Inf Handling : Dropped {n_dropped} invalid rows -> {len(df_clean)} clean events retained.")

X_mv = df_clean[feat_cols].to_numpy(dtype=np.float32)
y_kev = df_clean["energy_keV"].to_numpy(dtype=np.float32)

# 3.2 Encode categorical target variable (discrete fluorescence gamma lines)
y_rounded = np.round(y_kev, 4)
label_enc = LabelEncoder()
y_class = label_enc.fit_transform(y_rounded)
class_energies = label_enc.classes_.astype(np.float32)
n_classes = len(class_energies)

class_counts = pd.Series(y_class).value_counts().sort_index()
print(f"2. Categorical Encoding : {n_classes} discrete energy classes encoded via LabelEncoder:")
for cid, e_val in enumerate(class_energies):
    cnt = class_counts[cid]
    print(f"   Class {cid} -> {e_val:.4f} keV | Count = {cnt} ({cnt / len(y_class) * 100:.2f}%)")

# 3.3 Stratified Train / Validation / Test Split (70% / 15% / 15%)
# Split BEFORE computing scaling/ADC reference to prevent any data leakage
idx_all = np.arange(len(X_mv))
idx_tr, idx_tmp, y_c_tr, y_c_tmp = train_test_split(
    idx_all, y_class, test_size=0.30, random_state=RANDOM_SEED, stratify=y_class
)
idx_va, idx_te, y_c_va, y_c_te = train_test_split(
    idx_tmp, y_c_tmp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_c_tmp
)

# 3.4 Realistic Readout Modeling: Unipolar ADC Bit Quantization & [0, 1] Scaling
adc_max_code = (1 << ADC_BITS) - 1
adc_vref_mv = float(np.max(X_mv[idx_tr])) * ADC_MARGIN
lsb_mv = adc_vref_mv / adc_max_code

def adc_digitize(X_volts):
    codes = np.clip(np.round((X_volts / adc_vref_mv) * adc_max_code), 0, adc_max_code).astype(np.int32)
    norm = codes.astype(np.float32) / float(adc_max_code)
    return codes, norm

X_code_tr, X_tr = adc_digitize(X_mv[idx_tr])
X_code_va, X_va = adc_digitize(X_mv[idx_va])
X_code_te, X_te = adc_digitize(X_mv[idx_te])

print(f"3. ADC Quantization     : {ADC_BITS}-bit unipolar (V_ref={adc_vref_mv:.2f} mV, LSB={lsb_mv:.4f} mV)")
print(f"4. Stratified Split     : Train={len(idx_tr)} | Val={len(idx_va)} | Test={len(idx_te)}")

# ==============================================================================
# 4. FIGURE 1: EDA VISUALIZATIONS (4 PANELS)
# ==============================================================================
fig1, axes = plt.subplots(2, 2, figsize=(14, 9.5))
fig1.suptitle("Figure 1: Exploratory Data Analysis — 9-Point Shaper Waveforms", fontsize=13, fontweight="bold")

# 1A: Mean +/- 1 Std Waveforms by Energy Class
colors_cls = plt.cm.tab10(np.linspace(0, 0.8, n_classes))
for cid, e_val in enumerate(class_energies):
    sub = X_mv[y_class == cid]
    mu, sd = sub.mean(axis=0), sub.std(axis=0)
    axes[0, 0].plot(t_ns, mu, marker="o", lw=2, color=colors_cls[cid], label=f"{e_val:.3f} keV (mean)")
    axes[0, 0].fill_between(t_ns, mu - sd, mu + sd, color=colors_cls[cid], alpha=0.20)
axes[0, 0].set_title("A. Mean +/- 1 Std Shaper Pulse by Gamma Energy Line")
axes[0, 0].set_xlabel("Sampling Time (ns)")
axes[0, 0].set_ylabel("Pulse Amplitude (mV)")
axes[0, 0].legend()

# 1B: Feature Distributions Across All 9 Samples (Boxplots)
axes[0, 1].boxplot([X_mv[:, j] for j in range(9)], tick_labels=[f"S{j}" for j in range(9)],
                   patch_artist=True, boxprops=dict(facecolor="#4C78A8", alpha=0.55))
axes[0, 1].set_title("B. Feature Distributions Across 9 Voltage Samples")
axes[0, 1].set_xlabel("ADC Sample Index (S0 - S8)")
axes[0, 1].set_ylabel("Amplitude (mV)")

# 1C: Peak ADC Code Overlap & Class Balance
for cid, e_val in enumerate(class_energies):
    mask = (y_c_te == cid)
    axes[1, 0].hist(np.max(X_code_te[mask], axis=1), bins=40, alpha=0.55,
                    color=colors_cls[cid], label=f"{e_val:.3f} keV (n={class_counts[cid]})")
axes[1, 0].set_title(f"C. {ADC_BITS}-Bit ADC Peak Distribution (Class Balance & Overlap)")
axes[1, 0].set_xlabel(f"Peak ADC Code (0 - {adc_max_code})")
axes[1, 0].set_ylabel("Event Count (Test Set)")
axes[1, 0].legend()

# 1D: Pearson Correlation Heatmap
corr = df_clean.corr()
im = axes[1, 1].imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
short_labels = [f"S{i}" for i in range(9)] + ["Energy"]
axes[1, 1].set_xticks(range(len(short_labels)), short_labels, rotation=45, ha="right")
axes[1, 1].set_yticks(range(len(short_labels)), short_labels)
axes[1, 1].set_title("D. Feature & Target Pearson Correlation Matrix")
for i in range(len(short_labels)):
    for j in range(len(short_labels)):
        val = corr.iloc[i, j]
        axes[1, 1].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(val) > 0.6 else "black")
fig1.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

fig1.tight_layout(rect=[0, 0, 1, 0.96])
fig1.savefig(os.path.join(PLOT_DIR, "Fig1_EDA_Overview.png"))

# ==============================================================================
# 5. HARDWARE-AWARE MLP (CLASSIFICATION ONLY, FLOAT32 & W8/A12 QAT)
# ==============================================================================
def quantize_weights_int8(W):
    scale = np.max(np.abs(W)) / 127.0 + 1e-12
    W_int8 = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return W_int8.astype(np.float32) * scale, W_int8, scale

def quantize_act_uint12(A, act_max=4.0, act_bits=12):
    levels = float((1 << act_bits) - 1)
    A_clip = np.clip(A, 0.0, act_max)
    scale = act_max / levels
    return np.round(A_clip / scale) * scale

class HardwareMLPClassifier:
    """
    NumPy Classification MLP (Softmax + Cross-Entropy) supporting
    Float32 or Quantization-Aware Training (W8 weights / A12 activations).
    """
    def __init__(self, layer_sizes, w_bits=32, a_bits=32, act_max=4.0, seed=42):
        self.layer_sizes = layer_sizes
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.act_max = act_max
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            std = np.sqrt(2.0 / fan_in)
            self.W.append(rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float32))
            self.b.append(np.zeros(fan_out, dtype=np.float32))

    def _forward(self, X):
        acts, pre_acts, q_weights = [X], [], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            W_eff = quantize_weights_int8(W)[0] if self.w_bits == 8 else W
            q_weights.append(W_eff)
            z = acts[-1] @ W_eff + b
            pre_acts.append(z)
            if i < len(self.W) - 1:
                if self.a_bits == 12:
                    a = quantize_act_uint12(z, act_max=self.act_max, act_bits=12)
                else:
                    a = np.maximum(0.0, z)
                acts.append(a)
            else:
                acts.append(z)
        return acts, pre_acts, q_weights

    def _softmax(self, logits):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(shifted)
        return ex / np.sum(ex, axis=1, keepdims=True)

    def fit(self, X_train, y_train, X_val, y_val, epochs=160, batch_size=128, lr=3e-3, seed=42):
        n = len(X_train)
        out_dim = self.layer_sizes[-1]
        Y_tr = np.eye(out_dim, dtype=np.float32)[y_train]
        Y_va = np.eye(out_dim, dtype=np.float32)[y_val]

        mW = [np.zeros_like(w) for w in self.W]
        vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(b) for b in self.b]
        vb = [np.zeros_like(b) for b in self.b]
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        rng = np.random.default_rng(seed)

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = X_train[idx], Y_tr[idx]
                acts, pre_acts, q_weights = self._forward(xb)
                probs = self._softmax(acts[-1])
                dz = (probs - yb) / len(xb)

                step += 1
                for l in reversed(range(len(self.W))):
                    dW = acts[l].T @ dz
                    db = np.sum(dz, axis=0)
                    if l > 0:
                        da = dz @ q_weights[l].T
                        zp = pre_acts[l - 1]
                        mask = ((zp > 0.0) & (zp < self.act_max)) if self.a_bits == 12 else (zp > 0.0)
                        dz = da * mask

                    mW[l] = b1 * mW[l] + (1 - b1) * dW
                    vW[l] = b2 * vW[l] + (1 - b2) * (dW ** 2)
                    mb[l] = b1 * mb[l] + (1 - b1) * db
                    vb[l] = b2 * vb[l] + (1 - b2) * (db ** 2)

                    self.W[l] -= lr * (mW[l] / (1 - b1 ** step)) / (np.sqrt(vW[l] / (1 - b2 ** step)) + eps)
                    self.b[l] -= lr * (mb[l] / (1 - b1 ** step)) / (np.sqrt(vb[l] / (1 - b2 ** step)) + eps)

            # Track learning curves at end of each epoch
            tr_p = np.clip(self._softmax(self._forward(X_train)[0][-1]), 1e-9, 1.0)
            va_p = np.clip(self._softmax(self._forward(X_val)[0][-1]), 1e-9, 1.0)
            self.history["train_loss"].append(float(-np.mean(np.sum(Y_tr * np.log(tr_p), axis=1))))
            self.history["val_loss"].append(float(-np.mean(np.sum(Y_va * np.log(va_p), axis=1))))
            self.history["train_acc"].append(float(accuracy_score(y_train, np.argmax(tr_p, axis=1)) * 100.0))
            self.history["val_acc"].append(float(accuracy_score(y_val, np.argmax(va_p, axis=1)) * 100.0))

    def predict_proba(self, X):
        return self._softmax(self._forward(X)[0][-1])

    def param_count(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    def get_quantized_weights(self):
        return [quantize_weights_int8(w)[1] for w in self.W]

# ==============================================================================
# 6. NODE-SHRINKING CLASSIFICATION SWEEP + BASELINES
# ==============================================================================
print("\n" + "=" * 80)
print("SECTION 3: TRAINING NODE-SHRINKING MLP CLASSIFICATION SWEEP & BASELINES")
print("=" * 80)

# Architectures ordered from largest to smallest
mlp_sweep_specs = [
    ("MLP 9-64-32",        [64, 32], 32, 32),
    ("MLP 9-32-16",        [32, 16], 32, 32),
    ("MLP 9-32",           [32],     32, 32),
    ("MLP 9-16 (FP32)",    [16],     32, 32),
    ("MLP 9-16 (W8/A12)",  [16],      8, 12),
    ("MLP 9-8",            [8],      32, 32),
    ("MLP 9-4",            [4],      32, 32),
    ("MLP 9-2",            [2],      32, 32),
]

cls_rows = []
cls_models, cls_preds, cls_probs = {}, {}, {}

def eval_classification(name, y_pred, probs, params, fmt, hidden_nodes):
    acc = accuracy_score(y_c_te, y_pred) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(y_c_te, y_pred, average="weighted", zero_division=0)
    if n_classes == 2:
        roc_auc = auc(*roc_curve(y_c_te, probs[:, 1])[:2])
        pr_auc = average_precision_score(y_c_te, probs[:, 1])
    else:
        roc_auc = roc_auc_score(y_c_te, probs, multi_class="ovr", average="macro")
        pr_auc = np.nan

    cls_preds[name] = y_pred
    cls_probs[name] = probs
    cls_rows.append({
        "Model": name, "Hidden_Nodes": hidden_nodes, "Params": params, "Format": fmt,
        "Accuracy_%": acc, "Precision": prec, "Recall": rec, "F1": f1,
        "ROC_AUC": roc_auc, "PR_AUC": pr_auc,
    })

# --- A. Lightweight Hardware Baselines ---
peak_tr = np.max(X_tr, axis=1, keepdims=True)
peak_te = np.max(X_te, axis=1, keepdims=True)

pk_c = LogisticRegression().fit(peak_tr, y_c_tr)
pk_params = int(pk_c.coef_.size + pk_c.intercept_.size)
eval_classification("Peak-Only Baseline", pk_c.predict(peak_te), pk_c.predict_proba(peak_te),
                    pk_params, f"FP32/A{ADC_BITS}", 0)

lin_c = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X_tr, y_c_tr)
lr_step = lin_c.named_steps["logisticregression"]
lin_params = int(lr_step.coef_.size + lr_step.intercept_.size)
eval_classification("Logistic Reg (9-pt)", lin_c.predict(X_te), lin_c.predict_proba(X_te),
                    lin_params, f"FP32/A{ADC_BITS}", 0)

dt_c = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_SEED).fit(X_tr, y_c_tr)
eval_classification("Decision Tree (d=5)", dt_c.predict(X_te), dt_c.predict_proba(X_te),
                    int(dt_c.tree_.node_count), "Tree", 0)

# --- B. Node-Shrinking MLP Classification Sweep ---
for name, hidden, wb, ab in mlp_sweep_specs:
    tot_hidden = sum(hidden)
    fmt = f"W{wb}/A{ab}"
    print(f"Training {name:20s} | Classification ([9 -> {hidden} -> {n_classes}]) ...")

    c_mlp = HardwareMLPClassifier([9] + hidden + [n_classes], w_bits=wb, a_bits=ab, seed=RANDOM_SEED)
    c_mlp.fit(X_tr, y_c_tr, X_va, y_c_va, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, seed=RANDOM_SEED)
    probs_te = c_mlp.predict_proba(X_te)
    cls_models[name] = c_mlp
    eval_classification(name, np.argmax(probs_te, axis=1), probs_te, c_mlp.param_count(), fmt, tot_hidden)

df_cls = pd.DataFrame(cls_rows)

print("\n--- CLASSIFICATION PERFORMANCE SUMMARY (TEST SET) ---")
print(df_cls.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
df_cls.to_csv(os.path.join(PLOT_DIR, "classification_results.csv"), index=False)

# ==============================================================================
# 7. DETAILED CLASSIFICATION REPORT & STATISTICAL SIGNIFICANCE TESTS
# ==============================================================================
print("\n" + "=" * 80)
print("SECTION 4: DETAILED TESTS — TARGET 9-16 (W8/A12) VS. BIG & TINY MLPs")
print("=" * 80)

target_name = "MLP 9-16 (W8/A12)"
big_name    = "MLP 9-64-32"
tiny_name   = "MLP 9-2"

print(f"\n--- Full Classification Report: {target_name} ---")
target_labels = [f"{e:.3f} keV" for e in class_energies]
print(classification_report(y_c_te, cls_preds[target_name], target_names=target_labels, digits=4))

def mcnemar_exact(y_true, pred_a, pred_b):
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    n01 = int(np.sum((~corr_a) & corr_b))
    n10 = int(np.sum(corr_a & (~corr_b)))
    n_disc = n01 + n10
    p_val = 1.0 if n_disc == 0 else stats.binomtest(min(n01, n10), n_disc, 0.5).pvalue
    return n10, n01, p_val

print("--- Statistical Significance Tests (Exact McNemar's Test on Test Set) ---")
for comp in [big_name, "MLP 9-16 (FP32)", tiny_name, "Logistic Reg (9-pt)", "Peak-Only Baseline"]:
    n10, n01, p_mc = mcnemar_exact(y_c_te, cls_preds[target_name], cls_preds[comp])
    print(f"{target_name} vs. {comp:20s} | McNemar (n10={n10:3d}, n01={n01:3d}, p={p_mc:.4e})")

# ==============================================================================
# 8. FIGURE 2: NODE-SHRINKING SCALING LAWS & LEARNING CURVES (4 PANELS)
# ==============================================================================
mlp_cls_only = df_cls[df_cls["Hidden_Nodes"] > 0]
fp_c = mlp_cls_only[mlp_cls_only["Format"] == "W32/A32"].sort_values("Params")
q_c  = mlp_cls_only[mlp_cls_only["Format"] == "W8/A12"]

fig2, axes = plt.subplots(2, 2, figsize=(14, 9.5))
fig2.suptitle("Figure 2: Effect of Shrinking MLP Nodes on Classification Performance & Convergence",
              fontsize=13, fontweight="bold")

# 2A: Classification Accuracy vs Parameter Count
axes[0, 0].plot(fp_c["Params"], fp_c["Accuracy_%"], "-o", lw=2, color="steelblue", label="Float32 MLPs (Accuracy)")
axes[0, 0].scatter(q_c["Params"], q_c["Accuracy_%"], s=140, color="crimson", zorder=5,
                   marker="*", label=f"9-16-{n_classes} (W8/A12 QAT)")
for _, row in mlp_cls_only.iterrows():
    axes[0, 0].annotate(row["Model"].replace("MLP ", ""), (row["Params"], row["Accuracy_%"]),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
axes[0, 0].axhline(df_cls.loc[df_cls["Model"] == "Peak-Only Baseline", "Accuracy_%"].values[0],
                   ls="--", color="gray", label="Peak-Only Baseline")
axes[0, 0].set_xscale("log")
axes[0, 0].set_title("A. Node Shrinking: Test Accuracy vs. Parameters")
axes[0, 0].set_xlabel("Total Parameters (Log Scale)")
axes[0, 0].set_ylabel("Test Accuracy (%)")
axes[0, 0].legend(loc="lower right")

# 2B: Weighted F1 & ROC-AUC vs Parameter Count
axes[0, 1].plot(fp_c["Params"], fp_c["ROC_AUC"], "-o", lw=2, color="seagreen", label="Float32 MLPs (ROC-AUC)")
axes[0, 1].plot(fp_c["Params"], fp_c["F1"], "--s", lw=1.6, color="darkorange", label="Float32 MLPs (Weighted F1)")
axes[0, 1].scatter(q_c["Params"], q_c["ROC_AUC"], s=140, color="crimson", zorder=5,
                   marker="*", label="9-16 (W8/A12 ROC-AUC)")
for _, row in mlp_cls_only.iterrows():
    axes[0, 1].annotate(row["Model"].replace("MLP ", ""), (row["Params"], row["ROC_AUC"]),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
axes[0, 1].axhline(df_cls.loc[df_cls["Model"] == "Peak-Only Baseline", "ROC_AUC"].values[0],
                   ls=":", color="gray", label="Peak-Only ROC-AUC")
axes[0, 1].set_xscale("log")
axes[0, 1].set_title("B. Node Shrinking: ROC-AUC & F1-Score vs. Parameters")
axes[0, 1].set_xlabel("Total Parameters (Log Scale)")
axes[0, 1].set_ylabel("Score (Higher is Better)")
axes[0, 1].legend(loc="lower right")

# 2C: Classification Learning Curves — Cross-Entropy Loss
epochs_x = np.arange(1, EPOCHS + 1)
for m_name, col in [(big_name, "navy"), (target_name, "crimson"), (tiny_name, "darkorange")]:
    hist = cls_models[m_name].history
    axes[1, 0].plot(epochs_x, hist["train_loss"], ls="--", alpha=0.65, color=col, label=f"{m_name} Train")
    axes[1, 0].plot(epochs_x, hist["val_loss"], lw=2.0, color=col, label=f"{m_name} Val")
axes[1, 0].set_title("C. Classification Learning Curves (Cross-Entropy Loss)")
axes[1, 0].set_xlabel("Epoch")
axes[1, 0].set_ylabel("Cross-Entropy Loss")
axes[1, 0].legend(ncol=2, fontsize=7.5)

# 2D: Classification Learning Curves — Accuracy (%)
for m_name, col in [(big_name, "navy"), (target_name, "crimson"), (tiny_name, "darkorange")]:
    hist = cls_models[m_name].history
    axes[1, 1].plot(epochs_x, hist["train_acc"], ls="--", alpha=0.65, color=col, label=f"{m_name} Train")
    axes[1, 1].plot(epochs_x, hist["val_acc"], lw=2.0, color=col, label=f"{m_name} Val")
axes[1, 1].set_title("D. Classification Learning Curves (Accuracy %)")
axes[1, 1].set_xlabel("Epoch")
axes[1, 1].set_ylabel("Accuracy (%)")
axes[1, 1].legend(ncol=2, fontsize=7.5)

fig2.tight_layout(rect=[0, 0, 1, 0.96])
fig2.savefig(os.path.join(PLOT_DIR, "Fig2_Node_Shrinking_and_Learning_Curves.png"))

# ==============================================================================
# 9. FIGURE 3: CLASSIFICATION DIAGNOSTICS (CONFUSION MATRICES, ROC, PR)
# ==============================================================================
fig3, axes = plt.subplots(2, 2, figsize=(14, 9.5))
fig3.suptitle("Figure 3: Classification Diagnostics — Confusion Matrices, ROC & Precision-Recall",
              fontsize=13, fontweight="bold")

def plot_cm(ax, y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12) * 100.0
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_title(title)
    ax.set_xticks(range(n_classes), target_labels)
    ax.set_yticks(range(n_classes), target_labels)
    ax.set_xlabel("Predicted Gamma Line")
    ax.set_ylabel("True Gamma Line")
    for i in range(n_classes):
        for j in range(n_classes):
            txt = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if cm_norm[i, j] > 50 else "black", fontweight="bold")
    return im

plot_cm(axes[0, 0], y_c_te, cls_preds[target_name], f"A. Confusion Matrix: {target_name}")
plot_cm(axes[0, 1], y_c_te, cls_preds[tiny_name], f"B. Confusion Matrix: {tiny_name} (Extreme Shrink)")

# 3C & 3D: ROC and Precision-Recall Curves
curve_models = ["Peak-Only Baseline", "Logistic Reg (9-pt)", tiny_name, target_name, big_name]
if n_classes == 2:
    for m_name in curve_models:
        p1 = cls_probs[m_name][:, 1]
        fpr, tpr, _ = roc_curve(y_c_te, p1)
        roc_val = auc(fpr, tpr)
        lw = 2.8 if m_name == target_name else 1.6
        axes[1, 0].plot(fpr, tpr, lw=lw, label=f"{m_name} (AUC={roc_val:.4f})")

        prec_c, rec_c, _ = precision_recall_curve(y_c_te, p1)
        ap_val = average_precision_score(y_c_te, p1)
        axes[1, 1].plot(rec_c, prec_c, lw=lw, label=f"{m_name} (AP={ap_val:.4f})")

    axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    axes[1, 0].set_title("C. ROC Curves Across Architectures")
    axes[1, 0].set_xlabel("False Positive Rate")
    axes[1, 0].set_ylabel("True Positive Rate")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].set_title("D. Precision-Recall Curves Across Architectures")
    axes[1, 1].set_xlabel("Recall")
    axes[1, 1].set_ylabel("Precision")
    axes[1, 1].legend(fontsize=8)
else:
    for cid, e_val in enumerate(class_energies):
        y_bin = (y_c_te == cid).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, cls_probs[target_name][:, cid])
        axes[1, 0].plot(fpr, tpr, lw=2, label=f"{e_val:.3f} keV (AUC={auc(fpr, tpr):.4f})")
    axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1, 0].set_title(f"C. One-vs-Rest ROC Curves ({target_name})")
    axes[1, 0].set_xlabel("False Positive Rate")
    axes[1, 0].set_ylabel("True Positive Rate")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].barh(df_cls["Model"], df_cls["F1"], color="steelblue")
    axes[1, 1].set_title("D. Weighted F1-Score Comparison")
    axes[1, 1].set_xlabel("Weighted F1-Score")

fig3.tight_layout(rect=[0, 0, 1, 0.96])
fig3.savefig(os.path.join(PLOT_DIR, "Fig3_Classification_Diagnostics.png"))

# ==============================================================================
# 10. FIGURE 4: PROBABILITY SEPARATION & 9-16 (W8/A12) HARDWARE INSPECTION
# ==============================================================================
fig4, axes = plt.subplots(2, 2, figsize=(14, 9.5))
fig4.suptitle("Figure 4: Decision Margin & 9-16 (W8/A12) Quantized Hardware Inspection",
              fontsize=13, fontweight="bold")

# 4A: Predicted Class Probability Separation (Target W8/A12 Model)
probs_target = cls_probs[target_name]
if n_classes == 2:
    for cid, e_val in enumerate(class_energies):
        mask = (y_c_te == cid)
        axes[0, 0].hist(probs_target[mask, 1], bins=35, alpha=0.55,
                        color=colors_cls[cid], label=f"True {e_val:.3f} keV")
    axes[0, 0].axvline(0.5, color="black", ls="--", lw=1.2, label="Decision Threshold (0.5)")
    axes[0, 0].set_title(f"A. Predicted P({class_energies[1]:.3f} keV) Separation ({target_name})")
    axes[0, 0].set_xlabel(f"Predicted Probability of {class_energies[1]:.3f} keV")
else:
    max_conf = np.max(probs_target, axis=1)
    corr_mask = (cls_preds[target_name] == y_c_te)
    axes[0, 0].hist(max_conf[corr_mask], bins=30, alpha=0.6, color="seagreen", label="Correct")
    axes[0, 0].hist(max_conf[~corr_mask], bins=30, alpha=0.6, color="crimson", label="Misclassified")
    axes[0, 0].set_title(f"A. Prediction Confidence Distribution ({target_name})")
    axes[0, 0].set_xlabel("Max Predicted Class Probability")
axes[0, 0].set_ylabel("Test Event Count")
axes[0, 0].legend(fontsize=8)

# 4B: Quantized Int8 Weight Distribution (W1 & W2)
W1_int8, W2_int8 = cls_models[target_name].get_quantized_weights()
axes[0, 1].hist(W1_int8.ravel(), bins=32, alpha=0.65, color="steelblue", label=f"W1 int8 ({W1_int8.size} weights)")
axes[0, 1].hist(W2_int8.ravel(), bins=20, alpha=0.70, color="crimson", label=f"W2 int8 ({W2_int8.size} weights)")
axes[0, 1].axvline(0, color="black", ls="--", lw=1)
axes[0, 1].set_title(f"B. Quantized Int8 Weight Histogram ({target_name})")
axes[0, 1].set_xlabel("Quantized Integer Weight Value (-127 to +127)")
axes[0, 1].set_ylabel("Weight Count")
axes[0, 1].legend(fontsize=8)

# 4C: Misclassified Test Waveforms vs. True Class Mean Waveforms
X_mv_te = X_mv[idx_te]
mis_mask = (cls_preds[target_name] != y_c_te)
n_mis = int(np.sum(mis_mask))
for cid, e_val in enumerate(class_energies):
    mu = X_mv_te[y_c_te == cid].mean(axis=0)
    axes[1, 0].plot(t_ns, mu, marker="o", lw=2.2, color=colors_cls[cid], label=f"Mean {e_val:.3f} keV")
if n_mis > 0:
    mis_waveforms = X_mv_te[mis_mask]
    for k in range(min(n_mis, 40)):
        axes[1, 0].plot(t_ns, mis_waveforms[k], color="crimson", alpha=0.25, lw=1.0,
                        label=f"Misclassified (showing {min(n_mis, 40)}/{n_mis})" if k == 0 else None)
else:
    axes[1, 0].text(0.5, 0.5, "0 Misclassified Test Events", transform=axes[1, 0].transAxes,
                    ha="center", va="center", fontsize=11, fontweight="bold", color="seagreen")
axes[1, 0].set_title(f"C. Misclassified Pulses vs. Class Means ({target_name}, Errors={n_mis})")
axes[1, 0].set_xlabel("Sampling Time (ns)")
axes[1, 0].set_ylabel("Pulse Amplitude (mV)")
axes[1, 0].legend(fontsize=8)

# 4D: Hardware Inspection — Input Sample Sensitivity (L1 Norm of Int8 W1)
sample_importance = np.mean(np.abs(W1_int8), axis=1)
bar_x = np.arange(9)
axes[1, 1].bar(bar_x, sample_importance, color="teal", alpha=0.75, label="Mean |int8 W1| per Sample")
axes[1, 1].set_xticks(bar_x, [f"S{i}\n({t_ns[i]:.0f}ns)" for i in range(9)], fontsize=7.5)
axes[1, 1].set_title(f"D. Input Sample Sensitivity in Quantized W1 ({target_name})")
axes[1, 1].set_xlabel("ADC Sample Index (Time)")
axes[1, 1].set_ylabel("Mean |int8 Weight|")
axes[1, 1].legend(fontsize=8)

fig4.tight_layout(rect=[0, 0, 1, 0.96])
fig4.savefig(os.path.join(PLOT_DIR, "Fig4_Classification_Hardware_Inspection.png"))

print("\n" + "=" * 80)
print(f"All classification plots and CSV reports saved to:\n  {PLOT_DIR}")
print("=" * 80)

if SHOW_PLOTS:
    plt.show()
else:
    plt.close("all")