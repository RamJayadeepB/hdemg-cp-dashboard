"""NeuroResilience-CP dashboard. Every number and plot is read/computed from saved experiment outputs.
Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "results/metrics"
FIG = ROOT / "results/figures"
COL = {"TD": "#2b6cb0", "CP": "#c05621"}

st.set_page_config(page_title="NeuroResilience-CP", layout="wide")


@st.cache_data
def csv(rel):
    p = ROOT / rel
    return pd.read_csv(p) if p.exists() else None


def need(df, what):
    if df is None:
        st.warning(f"{what} not found - run the pipeline (python scripts/run_all.py).")
        st.stop()


def img(rel, caption=None):
    p = FIG / rel
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure not generated: {rel}")


PAGES = ["Overview", "Dataset & quality", "Signals & preprocessing", "Features", "Classification",
         "Explainability (SHAP / LIME)", "Biomarkers", "Functional resilience", "Torque analysis", "Limitations"]
page = st.sidebar.radio("Section", PAGES)
st.sidebar.caption("All values are loaded from results/ produced by the executed pipeline. Research prototype - not a clinical tool.")

if page == "Overview":
    st.title("HD-EMG and torque-based neuromuscular assessment: spastic CP vs typically developing children")
    ppt = csv("results/metrics/participants.csv")
    met = csv("results/metrics/classification/lopo_metrics.csv")
    need(ppt, "participants table")
    need(met, "classification metrics")
    c = st.columns(4)
    c[0].metric("Participants", len(ppt))
    c[1].metric("CP / TD", f"{(ppt.group == 'CP').sum()} / {(ppt.group == 'TD').sum()}")
    inv = csv("results/metrics/dataset_inventory.csv")
    c[2].metric("Trials analysed", len(inv) if inv is not None else "n/a")
    prim = met[(met.dataset == "fused_low") & (met.model == "Logistic Regression")].iloc[0]
    c[3].metric("Primary model LOPO balanced accuracy", f"{prim.balanced_accuracy:.3f}",
                help="Pre-specified: L2 logistic regression on fused low-ramp features")
    st.subheader("Participant distribution")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    for g in ["TD", "CP"]:
        ax[0].hist(ppt[ppt.group == g].age, bins=10, alpha=.6, color=COL[g], label=g)
    ax[0].set_xlabel("age (years)")
    ax[0].legend()
    pd.crosstab(ppt.group, ppt.gender).plot.bar(ax=ax[1])
    ax[1].set_title("sex by group")
    st.pyplot(fig)
    st.dataframe(ppt.drop(columns=["_merge"], errors="ignore"), width="stretch")

elif page == "Dataset & quality":
    st.header("Dataset verification")
    inv = csv("results/metrics/dataset_inventory.csv")
    need(inv, "inventory")
    st.write("Verified from the original .mat files: sampling frequency, channel counts, trial structure, NaNs.")
    st.dataframe(inv.groupby(["group", "trial_type"]).agg(trials=("var", "count"), fs=("fs", "first"),
                 biceps_ch=("bic_ch", "first"), triceps_ch=("tri_ch", "first"),
                 median_duration_s=("duration_s", "median")).reset_index())
    img("dataset/trial_matrix.png")
    st.subheader("Signal quality")
    img("dataset/signal_quality.png")
    q = csv("results/metrics/qc_noise_vs_signal_low_ramp.csv")
    if q is not None:
        st.write("Estimated absolute mains-interference power and EMG RMS (low ramp, medians per participant):")
        st.dataframe(q.groupby(["group", "muscle"]).median(numeric_only=True))

elif page == "Signals & preprocessing":
    st.header("Processed signals")
    pids = sorted(p.name for p in (ROOT / "data/processed").iterdir() if p.is_dir())
    pid = st.selectbox("Participant", pids)
    trials = sorted(p.stem for p in (ROOT / "data/processed" / pid).glob("*.npz"))
    tr = st.selectbox("Trial", trials)
    z = np.load(ROOT / "data/processed" / pid / f"{tr}.npz")
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    gb = z["good_biceps"].astype(bool)
    gt = z["good_triceps"].astype(bool)
    ax[0].imshow(z["env_biceps"], aspect="auto", extent=[z["t"][0], z["t"][-1], z["env_biceps"].shape[0], 0], cmap="magma")
    ax[0].set_ylabel("biceps channel")
    ax[0].set_title("Channel-wise 250-ms RMS envelopes (HD-EMG activation map over time)")
    ax[1].plot(z["t"], z["env_biceps"][gb].mean(0), label="biceps grid mean", color="#c05621")
    ax[1].plot(z["t"], z["env_triceps"][gt].mean(0), label="triceps grid mean", color="#2b6cb0")
    ax[1].legend()
    ax[1].set_ylabel("RMS (ADC counts)")
    ax[2].plot(z["t"], z["torque_pct"], color="k")
    ax[2].set_ylabel("torque (% peak)")
    ax[2].set_xlabel("time (s)")
    for a in ax[1:]:
        for s, e in [(14, 21)]:
            a.axvspan(s, e, color="grey", alpha=.15)
    st.pyplot(fig)
    st.caption(f"good channels: biceps {gb.sum()}/64, triceps {gt.sum()}/56; median pre-notch line-noise ratio "
               f"biceps {np.median(z['lnr_biceps']):.2f}. Grey band = hold window used for features.")
    fig, ax = plt.subplots(1, 1, figsize=(12, 3))
    tt = np.arange(z["snip_raw"].size) / float(z["fs"])
    ax.plot(tt, z["snip_raw"], color="grey", lw=.6, label="raw (DC removed)")
    ax.plot(tt, z["snip_filt"], color="k", lw=.6, label="band-pass + notch")
    ax.legend()
    ax.set_title(f"Raw vs filtered, biceps channel {int(z['snip_ch'])} (2-s mid-trial snippet)")
    st.pyplot(fig)
    st.subheader("Representative pipeline figures")
    for p in sorted((FIG / "preprocessing").glob("*.png")):
        img(f"preprocessing/{p.name}")

elif page == "Features":
    st.header("Feature distributions")
    pl = csv("data/features/participant_level_features.csv")
    need(pl, "features")
    num = [c for c in pl.columns if pl[c].dtype != object and c not in ("y", "n_reps")]
    f = st.selectbox("Feature", num, index=num.index("tq_cv_hold") if "tq_cv_hold" in num else 0)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, lv in enumerate(["low", "medium", "high"]):
        for j, g in enumerate(["TD", "CP"]):
            d = pl[(pl.level == lv) & (pl.group == g)][f].dropna()
            ax.boxplot([d], positions=[i * 3 + j], widths=.7, showfliers=False)
            ax.scatter(np.full(len(d), i * 3 + j), d, color=COL[g], s=14)
    ax.set_xticks([0.5, 3.5, 6.5])
    ax.set_xticklabels(["low", "medium", "high"])
    ax.set_title(f"{f} (blue TD, orange CP)")
    st.pyplot(fig)
    st.dataframe(pl.groupby(["level", "group"])[f].describe())
    fs_ = csv("results/metrics/classification/feature_selection_frequency.csv")
    if fs_ is not None:
        st.subheader("How often each feature was selected inside the LOPO training folds")
        d = st.selectbox("Dataset", sorted(fs_.dataset.unique()))
        st.dataframe(fs_[(fs_.dataset == d) & (fs_.model == "Logistic Regression")].sort_values("selection_frequency", ascending=False))

elif page == "Classification":
    st.header("CP vs TD classification (leave-one-participant-out)")
    met = csv("results/metrics/classification/lopo_metrics.csv")
    pr = csv("results/metrics/classification/lopo_predictions.csv")
    need(met, "metrics")
    st.dataframe(met.round(3), width="stretch")
    perm = csv("results/metrics/classification/permutation_tests.csv")
    qcr = csv("results/metrics/classification/qc_residualized_metrics.csv")
    if perm is not None:
        st.subheader("Permutation tests")
        st.dataframe(perm.round(4))
    if qcr is not None:
        st.subheader("Signal-quality confound check: EMG features residualised on noise covariates")
        st.dataframe(qcr.round(3))
    d = st.selectbox("Dataset", sorted(met.dataset.unique()), index=sorted(met.dataset.unique()).index("fused_low"))
    m = st.selectbox("Model", sorted(met.model.unique()), index=sorted(met.model.unique()).index("Logistic Regression"))
    p = pr[(pr.dataset == d) & (pr.model == m)]
    c1, c2 = st.columns(2)
    cm = confusion_matrix(p.y_true, p.y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=16)
    ax.set_xticks([0, 1], ["pred TD", "pred CP"])
    ax.set_yticks([0, 1], ["TD", "CP"])
    c1.pyplot(fig)
    fpr, tpr, _ = roc_curve(p.y_true, p.score)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title(f"ROC (pooled LOPO), AUC={met[(met.dataset == d) & (met.model == m)].roc_auc.iloc[0]:.3f}")
    c2.pyplot(fig)
    st.dataframe(p, width="stretch")
    img("evaluation/model_comparison_balanced_accuracy.png")
    img("evaluation/permutation_tests.png")

elif page == "Explainability (SHAP / LIME)":
    st.header("Out-of-fold explanations of the actual LOPO models")
    opts = sorted(p.name.replace("global_importance__", "").replace(".csv", "") for p in (M / "xai").glob("global_importance__*.csv"))
    if not opts:
        st.warning("Run scripts/08_explainability.py")
        st.stop()
    tag = st.selectbox("Model", opts)
    gi = csv(f"results/metrics/xai/global_importance__{tag}.csv")
    st.dataframe(gi.round(4))
    img(f"xai/shap_summary__{tag}.png")
    img(f"xai/shap_vs_lime__{tag}.png")
    s = csv(f"results/metrics/xai/shap_oof__{tag}.csv")
    l_ = csv(f"results/metrics/xai/lime_oof__{tag}.csv")
    pid = st.selectbox("Participant (local explanation)", s.participant.tolist())
    feats = [c for c in s.columns if c not in ("participant", "y_true", "base_value")]
    c1, c2 = st.columns(2)
    sv = s.set_index("participant").loc[pid, feats].astype(float)
    sv = sv[sv != 0].sort_values(key=np.abs).tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(sv.index, sv.values, color=[COL["CP"] if v > 0 else COL["TD"] for v in sv.values])
    ax.set_title("SHAP (positive = towards CP)")
    c1.pyplot(fig)
    lv = l_.set_index("participant").loc[pid, feats].astype(float)
    lv = lv[lv != 0].sort_values(key=np.abs).tail(8)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(lv.index, lv.values, color=[COL["CP"] if v > 0 else COL["TD"] for v in lv.values])
    ax.set_title("LIME local weights")
    c2.pyplot(fig)
    st.caption("Feature importance describes what the model uses; it is not causal or clinical evidence.")
    st.dataframe(csv("results/metrics/xai/shap_lime_agreement.csv"))

elif page == "Biomarkers":
    st.header("Proposed neuromuscular biomarkers (engineering measures, not clinically validated)")
    st.markdown("""
| Index | Definition (hold phase, per protocol level) |
|---|---|
| NAI | biceps grid-mean RMS, % of participant's peak |
| FAEI | achieved torque (% peak) / NAI |
| ASI | 1 / (1 + CV of detrended biceps envelope) |
| TCI | 1 / (1 + CV of detrended torque) - force steadiness |
| NVI | mean between-repetition CV of NAI and torque |
| FRI | mean TD-referenced z of output scaling, control retention, activation-output coupling |
| COACT | triceps nRMS / biceps nRMS (established co-activation ratio) |""")
    st.dataframe(csv("results/metrics/biomarkers/group_comparisons.csv").round(4), width="stretch")
    img("biomarkers/biomarkers_by_level.png")
    st.subheader("Exploratory association with Box and Block Test (CP only, n<=10)")
    st.dataframe(csv("results/metrics/biomarkers/clinical_association_cp.csv").round(3))

elif page == "Functional resilience":
    st.header("Neuromuscular behaviour across contraction demand (low ~15%, medium ~30%, high ~70% of peak torque)")
    img("biomarkers/level_trajectories.png")
    img("biomarkers/functional_resilience.png")
    st.dataframe(csv("results/metrics/biomarkers/functional_resilience.csv").round(3), width="stretch")

elif page == "Torque analysis":
    st.header("EMG-to-torque estimation")
    st.dataframe(csv("results/metrics/torque_regression/torque_regression_summary.csv").round(3))
    img("torque_regression/torque_regression_r2.png")
    img("torque_regression/torque_estimation_examples.png")
    st.dataframe(csv("results/metrics/torque_regression/torque_regression_per_participant.csv").round(3))

elif page == "Limitations":
    st.header("Limitations")
    p = ROOT / "docs/LIMITATIONS.md"
    st.markdown(p.read_text(encoding="utf-8") if p.exists() else "See the research report.")
