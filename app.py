"""Computer Vision Pipeline — standalone Streamlit application."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import CLASSES, VisionConfig, generate_vision_dataset
from src.evaluation import (
    class_recall_comparison,
    classification_metrics,
    confusion_frame,
    filter_results,
    result_records,
    results_to_csv,
    settings_to_json,
)
from src.model import (
    class_weight_summary,
    majority_predictions,
    predict_labels,
    train_linear_classifier,
)
from src.preprocessing import (
    FEATURE_WIDTH,
    extract_gradient_features,
    gradient_maps,
    occlude_test_images,
    quality_report,
    split_dataset,
)
from src.visualization import confusion_figure, feature_vector_figure, recall_figure

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "dataset_scale": "Default · 1,200 images / 400 sources",
    "occlusion_fraction": 0.20,
    "classes": CLASSES,
    "gallery_condition": "Occluded",
    "matrix_condition": "Occluded",
    "selected_image": "",
}
SCALES = {
    "Small · 480 images / 160 sources": 480,
    "Default · 1,200 images / 400 sources": 1200,
    "Large · 2,400 images / 800 sources": 2400,
}
CORRUPTION_SEED = 2025


@st.cache_data(show_spinner=False)
def cached_generation(seed: int, n_images: int) -> Any:
    return generate_vision_dataset(VisionConfig(n_images=n_images, seed=seed))


@st.cache_data(show_spinner=False)
def cached_features(images: np.ndarray) -> np.ndarray:
    return extract_gradient_features(images)


@st.cache_data(show_spinner=False)
def cached_occlusion(images: np.ndarray, fraction: float) -> np.ndarray:
    return occlude_test_images(images, occlusion_fraction=fraction, corruption_seed=CORRUPTION_SEED)


@st.cache_resource(show_spinner=False)
def cached_training_and_clean(
    train_features: np.ndarray,
    train_metadata: pd.DataFrame,
    validation_features: np.ndarray,
    validation_metadata: pd.DataFrame,
    test_features: np.ndarray,
    seed: int,
) -> tuple[Any, np.ndarray]:
    model = train_linear_classifier(
        train_features,
        train_metadata,
        validation_features,
        validation_metadata,
        seed=seed,
    )
    return model, predict_labels(model, test_features)


def reset_defaults() -> None:
    st.session_state.clear()
    st.session_state.update(DEFAULTS)


def ensure_state() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def select_image(image_id: str) -> None:
    st.session_state["selected_image"] = image_id


def display_map(image: np.ndarray) -> np.ndarray:
    span = float(np.ptp(image))
    return (image - image.min()) / max(span, 1e-12)


def settings_payload(
    seed: int,
    scale: str,
    fraction: float,
    classes: list[str],
    selected_alpha: float,
) -> dict[str, Any]:
    return {
        "project": "Computer Vision Pipeline",
        "synthetic_demonstration": True,
        "seed": seed,
        "n_images": SCALES[scale],
        "image_shape": [64, 64],
        "grayscale_range": [0.0, 1.0],
        "variants_per_source": 3,
        "source_split_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "feature_type": "8x8 cells, 9 unsigned gradient-orientation bins",
        "feature_width": FEATURE_WIDTH,
        "selected_sgd_alpha": selected_alpha,
        "test_occlusion_area_fraction": fraction,
        "corruption_seed": CORRUPTION_SEED,
        "gallery_and_export_classes": classes,
        "test_set_used_for_training_or_tuning": False,
    }


def scenario_changes(seed: int, scale: str, fraction: float, classes: list[str]) -> pd.DataFrame:
    rows = [
        ("Seed", DEFAULTS["seed"], seed),
        ("Dataset scale", DEFAULTS["dataset_scale"], scale),
        ("Occlusion area fraction", DEFAULTS["occlusion_fraction"], fraction),
        ("Gallery/export classes", ", ".join(DEFAULTS["classes"]), ", ".join(classes)),
    ]
    return pd.DataFrame(
        [
            {
                "Setting": name,
                "Default": str(default),
                "Current": str(current),
                "Changed": default != current,
            }
            for name, default, current in rows
        ]
    )


@st.dialog("Project case study", width="large")
def show_case_study(context: dict[str, Any]) -> None:
    clean = context["clean"]
    occluded = context["occluded"]
    baseline = context["baseline"]
    recalls = context["recalls"]
    poor = recalls.loc[recalls["clean_recall"].idxmin()]
    example = context["example"]
    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown(
        f"""
### Executive summary
This synthetic vision pipeline asks how much a linear gradient classifier degrades when the same
clean test images are partially occluded. Clean macro F1 is **{clean.macro_f1:.3f}**; at
**{context["fraction"]:.0%} occlusion area**, macro F1 is **{occluded.macro_f1:.3f}**, a change of
**{occluded.macro_f1 - clean.macro_f1:+.3f}**. The majority baseline macro F1 is **{baseline.macro_f1:.3f}**.

### Problem
A viewer must decide whether clean-image performance remains useful when visual evidence is hidden.
The experiment keeps image identities, labels and the trained model fixed, then changes only a
deterministic rectangular occlusion. Class recalls reveal whether an aggregate score hides a weak class.

### Data
The corpus contains **{context["n_images"]:,} fictional 64×64 grayscale images**, four balanced
geometric classes and three variants per source. Source IDs are assigned before augmentation and
stratified source-level splitting yields 70% train, 15% validation and 15% test sources. Test images
are clean references with low noise and no random source occlusion. Pixels are clipped to **[0, 1]**.

### Method
Sobel derivatives produce gradient magnitudes and unsigned orientations. Eight-by-eight spatial
cells with nine orientation bins yield **576 fixed features** per image. Standardization and a
class-balanced linear SGD log-loss classifier are fit on training data; regularization is selected
by validation macro F1. Test images are reserved for reporting. Corruption returns a copied array,
leaving the clean test set byte-identical.

### Measured results
Clean accuracy is **{clean.accuracy:.1%}** and occluded accuracy is **{occluded.accuracy:.1%}**.
Errors change from **{clean.errors} to {occluded.errors}** out of **{clean.samples}** test images.
Circle and square recall changes are **{recalls.iloc[0]["recall_change"]:+.1%}** and
**{recalls.iloc[1]["recall_change"]:+.1%}**, respectively.

### Limitations
Procedural shapes are not natural images, so these measurements do not estimate real deployment
accuracy. Local gradient histograms discard some global structure and color information. The
weakest clean class is **{poor["class_name"]}**, with recall **{poor["clean_recall"]:.1%}**. This
shows that a useful aggregate score can coexist with poor class-level performance.

### Guided experiment
Move the occlusion control and compare clean and corrupted versions of the same selected image.
One inspected misclassification is **{example["image_id"]}**, true class **{example["class_name"]}**:
clean prediction **{example["clean_predicted"]}**, occluded prediction **{example["occluded_predicted"]}**.
Reset restores the default seed, scale, corruption, filters and selected error. The underlying sample
and clean predictions stay fixed while gallery and matrix display settings change.
"""
    )
    if st.button("Close case study", key="close_case_study"):
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Computer Vision Pipeline",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_state()
    st.markdown(
        """
<style>
:root { --navy:#080C16; --panel:#101827; --cyan:#42DCE8; --muted:#AAB8CA; --white:#F2F6FA; --line:#1E3B47; }
html,body,[class*="css"] { font-family:"Segoe UI",Arial,sans-serif; }
.stApp { background:var(--navy); color:var(--white); }
.stAppViewContainer { background:radial-gradient(circle at 82% 0%,#0D1B27 0%,#080C16 34%); }
.block-container { max-width:1560px; padding:2rem 2.2rem 4rem; }
h1,h2,h3 { color:var(--white); letter-spacing:-.025em; }
h1 { font-size:clamp(2.1rem,4vw,4rem); line-height:1.05; margin-bottom:1rem; }
h2 { font-size:1.55rem; margin-top:1.1rem; } h3 { font-size:1.08rem; }
p,li,label,.stMarkdown { font-size:16px; line-height:1.62; } .stMarkdown p { color:#C5D0DE; }
[data-testid="stSidebar"] { background:rgba(12,20,32,.97); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding:1.5rem 1.2rem; }
[data-testid="stMetric"] { background:rgba(16,24,39,.82); border:1px solid var(--line); padding:18px; }
[data-testid="stMetricLabel"] { color:var(--muted); font-family:Consolas,monospace; text-transform:uppercase; letter-spacing:.06em; }
[data-testid="stMetricValue"],[data-testid="stMetricDelta"] { font-family:Consolas,monospace; }
[data-testid="stMetricValue"] { color:var(--white); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button { min-height:48px; color:var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--cyan); border-bottom:2px solid var(--cyan); }
button,[role="button"],input,select { transition:border-color .16s ease,background-color .16s ease; }
button:focus-visible,[role="button"]:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible { outline:3px solid var(--cyan)!important; outline-offset:3px; }
.stButton button,.stDownloadButton button { min-height:44px; border:1px solid #2D6670; background:#122532; color:var(--white); }
.stButton button:hover,.stDownloadButton button:hover { border-color:var(--cyan); background:#17333E; }
.stButton button[kind="primary"] { background:var(--cyan); color:#071117; font-weight:700; }
.eyebrow { font-family:Consolas,monospace; font-size:.78rem; letter-spacing:.15em; color:var(--cyan); text-transform:uppercase; }
.synthetic { display:inline-block; border:1px solid #2D6670; background:#10242D; padding:5px 10px; color:#8EE7ED; font-family:Consolas,monospace; font-size:.78rem; }
.first-action { max-width:72ch; font-size:1.05rem; color:#C5D0DE; border-left:2px solid var(--cyan); padding-left:16px; }
.section-note { color:var(--muted); max-width:75ch; } .small-mono { font-family:Consolas,monospace; color:var(--muted); font-size:.82rem; }
[data-testid="stDataFrame"] { border:1px solid var(--line); }
[data-testid="stDialog"] [role="dialog"] { max-height:86vh; overflow-y:auto; background:#101827; }
[data-testid="stImage"] img { image-rendering:pixelated; border:1px solid var(--line); }
hr { border-color:var(--line); }
@media(max-width:700px) { .block-container { padding:1.2rem 1rem 3rem; } h1 { font-size:2.2rem; } [data-testid="stMetric"] { padding:14px; } }
@media(prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto!important; transition:none!important; animation:none!important; } }
</style>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('<div class="eyebrow">Experiment controls</div>', unsafe_allow_html=True)
        st.markdown("### Fixed sources. Controlled corruption.")
        st.caption(
            "Seed or scale changes regenerate sources. Occlusion changes only the copied test array and its predictions; the trained model and clean test set remain fixed."
        )
        st.number_input("Random seed", min_value=0, max_value=9999, step=1, key="seed")
        st.selectbox("Dataset scale", options=list(SCALES), key="dataset_scale")
        st.slider("Test occlusion · area fraction", 0.0, 0.50, step=0.05, key="occlusion_fraction")
        st.multiselect("Gallery and export classes", CLASSES, key="classes")
        st.radio("Gallery condition", ["Clean", "Occluded"], key="gallery_condition")
        st.radio("Main confusion matrix", ["Clean", "Occluded"], key="matrix_condition")
        st.button("Reset to default scenario", on_click=reset_defaults, use_container_width=True)
        st.markdown("---")
        st.caption(
            "Macro F1: unweighted mean of class F1 scores. Recall: correct predictions for a true class ÷ all images of that class. Occlusion fraction is approximate rectangle area, not the fraction of shape pixels hidden."
        )

    seed = int(st.session_state["seed"])
    scale = str(st.session_state["dataset_scale"])
    n_images = SCALES[scale]
    fraction = float(st.session_state["occlusion_fraction"])
    selected_classes = list(st.session_state["classes"])

    with st.spinner("Rendering fixed sources and extracting gradients…"):
        dataset = cached_generation(seed, n_images)
        parts = split_dataset(dataset)
        train_features = cached_features(parts["train"][0])
        validation_features = cached_features(parts["validation"][0])
        test_features = cached_features(parts["test"][0])
        model, clean_predicted = cached_training_and_clean(
            train_features,
            parts["train"][1],
            validation_features,
            parts["validation"][1],
            test_features,
            seed,
        )

    clean_test_images = parts["test"][0]
    test_metadata = parts["test"][1]
    clean_before = clean_test_images.copy()
    occluded_images = cached_occlusion(clean_test_images, fraction)
    occluded_features = cached_features(occluded_images)
    occluded_predicted = predict_labels(model, occluded_features)
    assert np.array_equal(clean_test_images, clean_before)
    labels = test_metadata["class_name"].to_numpy()
    clean_metrics = classification_metrics(labels, clean_predicted, condition="Clean")
    occluded_metrics = classification_metrics(labels, occluded_predicted, condition="Occluded")
    baseline_predicted = majority_predictions(test_metadata, model.majority_class)
    baseline_metrics = classification_metrics(
        labels, baseline_predicted, condition="Majority baseline"
    )
    recalls = class_recall_comparison(labels, clean_predicted, occluded_predicted)
    results = result_records(test_metadata, clean_predicted, occluded_predicted)
    clean_confusion = confusion_frame(labels, clean_predicted)
    occluded_confusion = confusion_frame(labels, occluded_predicted)

    new_errors = results[results["newly_misclassified"]]
    occluded_errors = results[~results["occluded_correct"]]
    example = new_errors.iloc[0] if not new_errors.empty else occluded_errors.iloc[0]
    image_options = results["image_id"].tolist()
    if st.session_state["selected_image"] not in image_options:
        st.session_state["selected_image"] = str(example["image_id"])
    selected_image = str(st.session_state["selected_image"])
    selected_index = int(results.index[results["image_id"] == selected_image][0])
    selected = results.iloc[selected_index]

    settings = settings_payload(seed, scale, fraction, selected_classes, model.selected_alpha)
    with st.sidebar:
        st.download_button(
            "Download reproducible settings · JSON",
            data=settings_to_json(settings),
            file_name="computer_vision_settings.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown('<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>', unsafe_allow_html=True)
    st.title("Computer Vision Pipeline")
    st.markdown(
        """
**Decision to explore:** does clean-image performance survive when part of each test shape
is hidden? Start with the clean/occluded comparison, then select a gallery image to inspect
its gradients, predictions, confusion-matrix cell and class-level recall.
"""
    )
    st.markdown(
        '<p class="first-action">First action: move the occlusion control, then click a gallery thumbnail or use the image selector to inspect one source and its errors.</p>',
        unsafe_allow_html=True,
    )
    if st.button("View Case Study", type="primary"):
        show_case_study(
            {
                "clean": clean_metrics,
                "occluded": occluded_metrics,
                "baseline": baseline_metrics,
                "recalls": recalls,
                "example": example,
                "fraction": fraction,
                "n_images": n_images,
            }
        )

    st.markdown("### Fixed-model degradation summary")
    st.caption(
        f"Seed {seed} · {n_images:,} images · {len(test_features)} clean test images · occlusion area {fraction:.0%} · corruption seed {CORRUPTION_SEED} · deltas are occluded minus clean"
    )
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Clean macro F1",
        f"{clean_metrics.macro_f1:.3f}",
        f"{clean_metrics.macro_f1 - baseline_metrics.macro_f1:+.3f} vs baseline",
    )
    kpi2.metric(
        "Occluded macro F1",
        f"{occluded_metrics.macro_f1:.3f}",
        f"{occluded_metrics.macro_f1 - clean_metrics.macro_f1:+.3f}",
    )
    kpi3.metric(
        "Clean accuracy",
        f"{clean_metrics.accuracy:.1%}",
        f"{occluded_metrics.accuracy - clean_metrics.accuracy:+.1%} occluded",
    )
    kpi4.metric(
        "Occluded errors",
        f"{occluded_metrics.errors} images",
        f"{occluded_metrics.errors - clean_metrics.errors:+d}",
        delta_color="inverse",
    )

    st.markdown("## Sample gallery → image evidence")
    st.markdown(
        '<p class="section-note">Every thumbnail is an actual 64×64 test image. Select a sample to update the inspector and highlight its true/predicted confusion cell and true-class recall. Tables below provide text alternatives.</p>',
        unsafe_allow_html=True,
    )
    gallery_column, inspector_column = st.columns([1.55, 1], gap="large")
    with gallery_column:
        gallery = results[results["class_name"].isin(selected_classes)].head(12)
        if gallery.empty:
            st.warning(
                "No test samples match the selected classes. Add a class in the sidebar to restore the gallery."
            )
        else:
            for row_start in range(0, len(gallery), 4):
                columns = st.columns(4)
                for column, (_, record) in zip(
                    columns, gallery.iloc[row_start : row_start + 4].iterrows()
                ):
                    image_index = int(results.index[results["image_id"] == record["image_id"]][0])
                    image = (
                        clean_test_images[image_index]
                        if st.session_state["gallery_condition"] == "Clean"
                        else occluded_images[image_index]
                    )
                    with column:
                        st.image(image, clamp=True, use_container_width=True)
                        st.button(
                            f"{record['image_id']} · {record['class_name']}",
                            key=f"gallery_{record['image_id']}",
                            on_click=select_image,
                            args=(record["image_id"],),
                            use_container_width=True,
                        )
        with st.expander("Gallery records · table alternative"):
            st.dataframe(
                gallery[
                    [
                        "image_id",
                        "source_id",
                        "class_name",
                        "clean_predicted",
                        "occluded_predicted",
                        "clean_correct",
                        "occluded_correct",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
    with inspector_column:
        st.selectbox("Selected test image", options=image_options, key="selected_image")
        selected_image = str(st.session_state["selected_image"])
        selected_index = int(results.index[results["image_id"] == selected_image][0])
        selected = results.iloc[selected_index]
        st.markdown(f"### {selected_image} · {selected['class_name']}")
        st.markdown(
            f"Source **{selected['source_id']}** · variant **{int(selected['variant'])}** · split **test**  \n"
            f"Rotation **{selected['rotation_deg']:.1f}°** · size **{selected['size_px']:.1f} px**  \n"
            f"Clean prediction: **{selected['clean_predicted']}** · {'correct' if selected['clean_correct'] else 'error'}  \n"
            f"Occluded prediction: **{selected['occluded_predicted']}** · {'correct' if selected['occluded_correct'] else 'error'}"
        )
        clean_column, occluded_column = st.columns(2)
        clean_column.image(
            clean_test_images[selected_index],
            caption="Clean reference",
            clamp=True,
            use_container_width=True,
        )
        occluded_column.image(
            occluded_images[selected_index],
            caption=f"Occluded · {fraction:.0%} area",
            clamp=True,
            use_container_width=True,
        )
        if selected["newly_misclassified"]:
            st.error("New error: clean was correct, but the occluded version is misclassified.")
        elif selected["occluded_correct"]:
            st.success("The occluded prediction remains correct.")
        else:
            st.warning("This image is misclassified under the occluded condition.")

    chart_left, chart_right = st.columns(2, gap="large")
    matrix_is_clean = st.session_state["matrix_condition"] == "Clean"
    chart_left.plotly_chart(
        confusion_figure(
            clean_confusion if matrix_is_clean else occluded_confusion,
            selected_true=selected["class_name"],
            selected_predicted=selected["clean_predicted"]
            if matrix_is_clean
            else selected["occluded_predicted"],
            title="Clean confusion · count and row share"
            if matrix_is_clean
            else "Occluded confusion · count and row share",
        ),
        use_container_width=True,
        config={"displaylogo": False},
    )
    chart_right.plotly_chart(
        recall_figure(recalls, selected["class_name"]),
        use_container_width=True,
        config={"displaylogo": False},
    )
    with st.expander("Confusion matrices and class recall · table alternative"):
        table_left, table_right = st.columns(2)
        table_left.markdown("**Clean confusion counts**")
        table_left.dataframe(clean_confusion, use_container_width=True)
        table_right.markdown("**Occluded confusion counts**")
        table_right.dataframe(occluded_confusion, use_container_width=True)
        st.dataframe(recalls, use_container_width=True, hide_index=True)

    st.markdown("## Clickable analysis workflow")
    tabs = st.tabs(
        [
            "1 · Inputs",
            "2 · Preparation",
            "3 · Analysis",
            "4 · Evaluation",
            "5 · Scenario comparison",
        ]
    )

    with tabs[0]:
        st.markdown("### Inputs · procedural images and source metadata")
        st.markdown(
            "Sources are created before three augmentations. Shapes vary in size, rotation, position, brightness, occlusion and Gaussian noise. Variant zero remains clean in every split; test sources always use low-noise clean references. No real images or missing metadata are used."
        )
        input_left, input_right = st.columns([1.35, 1])
        input_left.dataframe(dataset.metadata.head(15), use_container_width=True, hide_index=True)
        display_quality = quality_report(dataset).copy()
        display_quality["Value"] = display_quality["Value"].map(
            lambda value: str(value) if not isinstance(value, (int, float)) else f"{value:.6g}"
        )
        input_right.dataframe(display_quality, use_container_width=True, hide_index=True)
        distribution = (
            dataset.metadata.groupby(["split", "class_name"]).size().rename("images").reset_index()
        )
        st.markdown("**Actual split × class distribution**")
        st.dataframe(distribution, use_container_width=True, hide_index=True)
        st.info(
            "Source-isolation check: each source has exactly one split label across all three variants. Train, validation and test contain different source IDs, not merely different image IDs."
        )

    with tabs[1]:
        st.markdown("### Preparation · derivatives and fixed-width gradient histograms")
        st.markdown(
            "Sobel filters estimate horizontal and vertical derivatives. Unsigned gradient orientations are weighted by magnitude in 8×8 spatial cells and nine 20-degree bins. Every image therefore produces 576 values; L2 normalization prevents overall contrast from dominating. StandardScaler is subsequently fit on training features only."
        )
        dx, dy, magnitude = gradient_maps(clean_test_images[selected_index])
        map_columns = st.columns(4)
        map_columns[0].image(
            clean_test_images[selected_index],
            caption="Clean grayscale · [0,1]",
            clamp=True,
            use_container_width=True,
        )
        map_columns[1].image(
            display_map(dx),
            caption="Horizontal derivative · normalized display",
            clamp=True,
            use_container_width=True,
        )
        map_columns[2].image(
            display_map(dy),
            caption="Vertical derivative · normalized display",
            clamp=True,
            use_container_width=True,
        )
        map_columns[3].image(
            magnitude / max(float(magnitude.max()), 1e-12),
            caption="Gradient magnitude",
            clamp=True,
            use_container_width=True,
        )
        st.plotly_chart(
            feature_vector_figure(test_features[selected_index]), use_container_width=True
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "feature_index": np.arange(12),
                    "normalized_gradient_weight": test_features[selected_index, :12],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            f"Feature-width check: clean train {train_features.shape}, validation {validation_features.shape}, test {test_features.shape}; occluded test {occluded_features.shape}. Every row has exactly {FEATURE_WIDTH} features."
        )

    with tabs[2]:
        st.markdown("### Analysis · validation-tuned linear decision boundaries")
        st.markdown(
            "The classifier is class-balanced SGD log loss: a linear weighted sum of standardized gradient features per class. Regularization alpha is selected by validation macro F1. The modeling assumption is that local oriented edges are sufficient to separate geometric shapes; this can fail when global shape structure is occluded or ambiguous."
        )
        analysis_left, analysis_right = st.columns(2)
        analysis_left.markdown("**Actual validation candidate scores**")
        analysis_left.dataframe(model.validation_scores, use_container_width=True, hide_index=True)
        analysis_right.markdown(
            f"**Selected alpha:** {model.selected_alpha}  \n"
            f"**Majority class from train:** {model.majority_class}  \n"
            f"**Training images:** {len(train_features):,}  \n"
            f"**Validation images:** {len(validation_features):,}  \n"
            f"**Clean test images:** {len(test_features):,}  \n"
            f"**Model refit for occlusion:** no"
        )
        st.dataframe(class_weight_summary(model), use_container_width=True, hide_index=True)
        baseline_frame = pd.DataFrame(
            [clean_metrics.to_dict(), occluded_metrics.to_dict(), baseline_metrics.to_dict()]
        )
        st.markdown("**Model and identical-test majority baseline**")
        st.dataframe(baseline_frame, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.markdown("### Evaluation · errors, recalls and filtered exports")
        st.markdown(
            "Metrics use all clean test images under identical labels for every condition. Class recall is calculated before macro aggregation. A new error is an image that was correct when clean but incorrect after the current occlusion. Filtering changes only the table and CSV, never the reported aggregate metrics."
        )
        error_view = st.selectbox(
            "Error filter",
            ["All test samples", "Occluded errors", "New errors after occlusion", "Clean errors"],
        )
        filtered = filter_results(results, classes=selected_classes, error_view=error_view)
        if filtered.empty:
            st.info(
                "No records match this class/error combination. Choose a broader filter to inspect individual results."
            )
        else:
            st.caption(
                f"Showing up to 150 of {len(filtered):,} matching images. The CSV contains every matching row."
            )
            st.dataframe(
                filtered.head(150)[
                    [
                        "image_id",
                        "source_id",
                        "class_name",
                        "clean_predicted",
                        "occluded_predicted",
                        "clean_correct",
                        "occluded_correct",
                        "newly_misclassified",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.download_button(
            "Download filtered results · CSV",
            data=results_to_csv(filtered),
            file_name="computer_vision_filtered_results.csv",
            mime="text/csv",
            disabled=filtered.empty,
        )
        st.markdown("**Per-class recall changes · percentage points**")
        st.dataframe(
            recalls.assign(
                clean_recall=recalls["clean_recall"].map(lambda value: f"{value:.1%}"),
                occluded_recall=recalls["occluded_recall"].map(lambda value: f"{value:.1%}"),
                recall_change=recalls["recall_change"].map(lambda value: f"{value:+.1%}"),
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tabs[4]:
        st.markdown("### Scenario comparison · same sources, same model, controlled occlusion")
        st.button(
            "Run one-click default scenario", key="default_scenario_main", on_click=reset_defaults
        )
        changes = scenario_changes(seed, scale, fraction, selected_classes)
        changed = changes[changes["Changed"]]
        if changed.empty:
            st.success(
                "No settings changed: this is the default seed, scale, class set and 20% occlusion scenario."
            )
        else:
            st.warning(
                "Changed settings: "
                + "; ".join(changed["Setting"].tolist())
                + ". All other default settings remain unchanged."
            )
        st.dataframe(changes, use_container_width=True, hide_index=True)
        comparison_summary = pd.DataFrame(
            [
                {
                    "Condition": "Clean",
                    "Macro F1": clean_metrics.macro_f1,
                    "Accuracy": clean_metrics.accuracy,
                    "Errors": clean_metrics.errors,
                },
                {
                    "Condition": f"Occluded · {fraction:.0%}",
                    "Macro F1": occluded_metrics.macro_f1,
                    "Accuracy": occluded_metrics.accuracy,
                    "Errors": occluded_metrics.errors,
                },
                {
                    "Condition": "Majority baseline",
                    "Macro F1": baseline_metrics.macro_f1,
                    "Accuracy": baseline_metrics.accuracy,
                    "Errors": baseline_metrics.errors,
                },
            ]
        )
        st.dataframe(comparison_summary, use_container_width=True, hide_index=True)
        st.markdown(
            f"The clean and occluded arrays contain the **same {len(test_features)} image IDs and source IDs**. Occlusion changes macro F1 by **{occluded_metrics.macro_f1 - clean_metrics.macro_f1:+.3f}** and adds **{occluded_metrics.errors - clean_metrics.errors} errors**. The clean array is compared after corruption and remains byte-identical."
        )
        st.markdown("#### A case where the method performs poorly")
        weakest = recalls.loc[recalls["clean_recall"].idxmin()]
        st.markdown(
            f"**{weakest['class_name']}** has the weakest clean recall at **{weakest['clean_recall']:.1%}**. Its occluded recall is **{weakest['occluded_recall']:.1%}**. Local gradient features can miss global geometry even before corruption; an aggregate score should not hide this class-level weakness."
        )
        st.markdown("#### Inspected individual error")
        st.markdown(
            f"**{example['image_id']} · true {example['class_name']}**  \n"
            f"Clean prediction: **{example['clean_predicted']}**  \n"
            f"Occluded prediction: **{example['occluded_predicted']}**"
        )
        example_index = int(results.index[results["image_id"] == example["image_id"]][0])
        example_columns = st.columns(2)
        example_columns[0].image(
            clean_test_images[example_index],
            caption="Same clean source",
            clamp=True,
            use_container_width=True,
        )
        example_columns[1].image(
            occluded_images[example_index],
            caption="Deterministically occluded copy",
            clamp=True,
            use_container_width=True,
        )
        st.info(
            "Interpretation boundary: these are synthetic geometric-image measurements only. No natural-image accuracy, customer, business-impact or deployment claim is made."
        )

    st.markdown("---")
    st.markdown(
        '<p class="small-mono">Standalone local project · deterministic source-safe rendering · fixed linear model · clean test array preserved</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
