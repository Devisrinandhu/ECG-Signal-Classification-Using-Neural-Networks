"""
ECG Signal Classification Using Neural Networks
- Regression : Heart Rate (BPM)
- Classification : ECG Status (Normal vs Abnormal)
Run: streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import skew, kurtosis
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

st.set_page_config(page_title="ECG Classifier", page_icon="🫀", layout="wide")

FEATURES = ["dom_freq_bpm", "sdnn", "rmssd", "cv_rr",
            "r_amp_mean", "r_amp_std", "sig_std", "skew", "kurtosis"]


# ---------------------------------------------------------------- signal utils
def bandpass(sig, fs, low=0.5, high=40.0):
    if fs <= 2 * high + 5:
        high = fs / 2 - 2
    b, a = butter(3, [low / (fs / 2), high / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def detect_r_peaks(sig, fs):
    z = (sig - np.mean(sig)) / (np.std(sig) + 1e-9)
    peaks, _ = find_peaks(z, distance=max(1, int(0.3 * fs)), height=0.6 * np.max(z))
    return peaks


def extract_features(w, fs):
    """Returns (feature_vector, bpm_from_peaks) or None if window unusable."""
    w = w - np.mean(w)
    if np.std(w) < 1e-9:
        return None
    peaks = detect_r_peaks(w, fs)
    if len(peaks) < 3:
        return None
    rr = np.diff(peaks) / fs
    bpm = 60.0 / np.mean(rr)
    freqs = np.fft.rfftfreq(len(w), 1 / fs)
    spec = np.abs(np.fft.rfft(w))
    mask = (freqs >= 0.7) & (freqs <= 3.5)
    dom = freqs[mask][np.argmax(spec[mask])] * 60 if mask.any() else bpm
    amps = w[peaks]
    feats = [dom, np.std(rr), np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else 0,
             np.std(rr) / np.mean(rr), np.mean(amps), np.std(amps),
             np.std(w), skew(w), kurtosis(w)]
    return np.array(feats, dtype=float), bpm


def make_windows(sig, fs, win_s, step_s):
    win, step = int(win_s * fs), int(step_s * fs)
    if len(sig) <= win:
        return [(0, sig)]
    return [(i, sig[i:i + win]) for i in range(0, len(sig) - win + 1, step)]


# ------------------------------------------------------------- synthetic data
def synth_ecg(fs, dur, hr, jitter=0.03, rng=None):
    rng = rng or np.random.default_rng()
    t = np.arange(0, dur, 1 / fs)
    sig = np.zeros_like(t)
    rr0, tb = 60.0 / hr, 0.3
    g = lambda c, a, wd: a * np.exp(-((t - c) ** 2) / (2 * wd ** 2))
    while tb < dur:
        sig += g(tb - 0.2, 0.12, 0.04) + g(tb - 0.03, -0.12, 0.010) + g(tb, 1.0, 0.012) \
               + g(tb + 0.03, -0.20, 0.012) + g(tb + 0.25, 0.30, 0.05)
        tb += max(0.25, rng.normal(rr0, jitter * rr0))
    sig += 0.03 * rng.standard_normal(len(t)) + 0.05 * np.sin(2 * np.pi * 0.25 * t)
    return sig


@st.cache_data(show_spinner=False)
def build_synthetic_dataset(fs, win_s, n=500, seed=42):
    rng = np.random.default_rng(seed)
    X, yc, yb = [], [], []
    for i in range(n):
        abnormal = i % 2
        if not abnormal:
            hr, jit = rng.uniform(60, 100), 0.03
        else:
            kind = rng.integers(0, 3)
            hr, jit = [(rng.uniform(110, 160), 0.04), (rng.uniform(35, 50), 0.04),
                       (rng.uniform(60, 110), 0.22)][kind]
        out = extract_features(synth_ecg(fs, win_s, hr, jit, rng), fs)
        if out:
            X.append(out[0]); yb.append(out[1]); yc.append(abnormal)
    return np.array(X), np.array(yc), np.array(yb)


# --------------------------------------------------------------------- models
def train_models(X, y_cls, y_bpm):
    Xtr, Xte, ctr, cte, btr, bte = train_test_split(X, y_cls, y_bpm, test_size=0.2, random_state=42)
    clf = make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=800, random_state=42))
    reg = make_pipeline(StandardScaler(), MLPRegressor((64, 32), max_iter=1000, random_state=42))
    clf.fit(Xtr, ctr)
    reg.fit(Xtr, btr)
    metrics = {"Accuracy": accuracy_score(cte, clf.predict(Xte)),
               "MAE (BPM)": mean_absolute_error(bte, reg.predict(Xte))}
    return clf, reg, metrics


def dataset_from_csv(df, col, label_col, fs, win_s):
    sig = df[col].astype(float).values
    sig = bandpass(sig, fs)
    lab = None
    if label_col != "None":
        s = df[label_col]
        lab = (s.astype(str).str.lower().isin(["abnormal", "1", "a"])).astype(int).values \
            if s.dtype == object else (s.values != 0).astype(int)
    X, yc, yb = [], [], []
    for start, w in make_windows(sig, fs, win_s, win_s / 2):
        out = extract_features(w, fs)
        if out is None:
            continue
        X.append(out[0]); yb.append(out[1])
        if lab is not None:
            yc.append(int(np.mean(lab[start:start + len(w)]) > 0.5))
    return np.array(X), np.array(yc), np.array(yb)


# ------------------------------------------------------------------------- UI
st.title("🫀 ECG Signal Classification Using Neural Networks")
st.caption("Heart Rate (BPM) – Regression  |  ECG Status (Normal / Abnormal) – Classification")

with st.sidebar:
    st.header("⚙️ Settings")
    fs = st.number_input("Sampling rate (Hz)", 50, 2000, 250, step=10)
    win_s = st.slider("Window length (sec)", 4, 15, 8)
    st.divider()
    st.header("🧠 Model")
    source = st.radio("Train using", ["Demo (synthetic ECG)", "My labeled CSV"])

    if source == "My labeled CSV":
        train_file = st.file_uploader("Training CSV", type="csv", key="train")
        if train_file:
            tdf = pd.read_csv(train_file)
            tcol = st.selectbox("ECG signal column", tdf.columns)
            lcol = st.selectbox("Label column (0/1 or Normal/Abnormal)", ["None"] + list(tdf.columns))
    if st.button("Train model", type="primary"):
        with st.spinner("Training neural networks..."):
            if source == "My labeled CSV":
                if not train_file or lcol == "None":
                    st.error("Training CSV and label column venum.")
                    st.stop()
                X, yc, yb = dataset_from_csv(tdf, tcol, lcol, fs, win_s)
            else:
                X, yc, yb = build_synthetic_dataset(fs, win_s)
            if len(X) < 20 or len(set(yc)) < 2:
                st.error("Training data kammiya iruku (2 classes venum, 20+ windows).")
                st.stop()
            clf, reg, metrics = train_models(X, yc, yb)
            st.session_state.update(clf=clf, reg=reg, metrics=metrics)

    if "metrics" in st.session_state:
        st.success("Model ready ✅")
        for k, v in st.session_state["metrics"].items():
            st.metric(k, f"{v:.3f}")

st.subheader("📤 Upload ECG CSV for prediction")

# sample file for testing
sample = pd.DataFrame({"ecg": synth_ecg(250, 20, 75)})
st.download_button("Download sample ECG CSV", sample.to_csv(index=False), "sample_ecg.csv", "text/csv")

up = st.file_uploader("ECG signal CSV", type="csv", key="predict")

if up:
    df = pd.read_csv(up)
    num_cols = df.select_dtypes("number").columns.tolist()
    if not num_cols:
        st.error("CSV-la numeric column illa.")
        st.stop()
    col = st.selectbox("ECG column", num_cols)
    sig = bandpass(df[col].astype(float).values, fs)

    if "clf" not in st.session_state:
        st.warning("Munnadi sidebar-la 'Train model' click pannunga.")
        st.stop()

    rows = []
    for start, w in make_windows(sig, fs, win_s, win_s / 2):
        out = extract_features(w, fs)
        if out:
            rows.append((start / fs, out[0], out[1]))
    if not rows:
        st.error("R-peaks detect aagala. Sampling rate / column check pannunga.")
        st.stop()

    Xp = np.array([r[1] for r in rows])
    bpm_pred = st.session_state["reg"].predict(Xp)
    abn_prob = st.session_state["clf"].predict_proba(Xp)[:, 1]
    is_abn = abn_prob > 0.5

    final_bpm = float(np.median(bpm_pred))
    final_abn = is_abn.mean() > 0.5

    c1, c2, c3 = st.columns(3)
    c1.metric("Heart Rate", f"{final_bpm:.0f} BPM")
    c2.metric("ECG Status", "Abnormal ⚠️" if final_abn else "Normal ✅")
    c3.metric("Abnormal windows", f"{is_abn.sum()} / {len(is_abn)}")

    # waveform plot with R-peaks
    seg = sig[: int(10 * fs)]
    pk = detect_r_peaks(seg, fs)
    t = np.arange(len(seg)) / fs
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(t, seg, lw=0.9)
    ax.plot(t[pk], seg[pk], "rx", label="R-peaks")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude"); ax.legend()
    ax.set_title("ECG waveform (first 10 s, filtered)")
    st.pyplot(fig)

    st.write("**Window-wise results**")
    st.dataframe(pd.DataFrame({
        "start_time_s": [round(r[0], 1) for r in rows],
        "predicted_BPM": bpm_pred.round(1),
        "peak_based_BPM": [round(r[2], 1) for r in rows],
        "abnormal_prob": abn_prob.round(3),
        "status": np.where(is_abn, "Abnormal", "Normal"),
    }), use_container_width=True)

st.caption("⚠️ Educational project only – not for medical diagnosis.")
