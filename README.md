# Computer Vision Pipeline

**Does clean-image performance survive when part of each test shape is hidden?**

This standalone Streamlit project procedurally renders labeled grayscale shapes, extracts fixed-width gradient features, trains a validation-tuned linear classifier, and compares clean and deterministically occluded versions of the same test images. A clickable gallery links to clean/occluded inspectors, derivative maps, a selected-cell confusion matrix and class-level recall changes.

**Synthetic demonstration only.** No natural-image accuracy, customers, business impact or deployment history are claimed. The app uses no runtime network data, keys, remote fonts or map tiles.

![Populated computer vision dashboard](assets/screenshots/dashboard.png)

## Guided experiment

1. Keep the default seed **42** and **1,200 images / 400 sources** corpus.
2. Compare clean test predictions with **20% deterministic occlusion area**.
3. Click a gallery thumbnail or use the image selector to inspect its two conditions and errors.
4. Open **Scenario comparison** for macro F1, accuracy, class recall and an actual misclassification.
5. Move the occlusion control from 0 to 50%; the model and clean test array stay fixed.
6. Filter **Evaluation** by class or error type and download matching CSV rows plus settings JSON.
7. Use **Reset to default scenario** to restore data, corruption, filters and the selected default error.

![Default clean-versus-occluded experiment](assets/screenshots/experiment.png)

## Reproducible default findings

Measured with Python 3.11.2, seed 42, 1,200 images, 400 sources, 576 gradient features, selected SGD alpha **0.0001**, and corruption seed **2025**. The source-level split contains **840 train, 180 validation and 180 clean test images**, with 45 test images per class.

| Condition | Macro F1 | Accuracy | Errors / 180 |
|---|---:|---:|---:|
| Clean | 0.650987 | 67.8% | 58 |
| Occluded · 20% area | 0.576220 | 57.2% | 77 |
| Majority baseline | 0.100000 | 25.0% | 135 |

Occlusion therefore changes macro F1 by **−0.074767** and creates **19 additional errors** overall. **31 images are newly misclassified** after occlusion (some pre-existing clean errors also change). One actual example is **IMG-00017**, true class **square**: clean prediction **square**, occluded prediction **triangle**.

| True class | Clean recall | Occluded recall | Change |
|---|---:|---:|---:|
| circle | 86.7% | 62.2% | −24.4 points |
| square | 71.1% | 46.7% | −24.4 points |
| triangle | 93.3% | 82.2% | −11.1 points |
| cross | 20.0% | 37.8% | +17.8 points |

Cross is the weakest clean class at **20.0% recall**, demonstrating that an aggregate score can coexist with poor class-level performance. Its improvement under this particular corruption does not imply that occlusion is generally beneficial.

## Workflow

```mermaid
flowchart LR
    A[Procedural shape sources] --> B[Source IDs before three variants]
    B --> C[Stratified source-level train / validation / test split]
    C --> D[Sobel derivatives and 576 fixed gradient features]
    D --> E[Training-only scaling and linear SGD]
    E --> F[Validation-selected alpha]
    F --> G[Fixed clean test predictions]
    C --> H[Copied deterministic test occlusion]
    H --> I[Occluded features and fixed-model predictions]
    G --> J[Clean / occluded metrics, errors and class recall]
    I --> J
    J --> K[Gallery, gradients, confusion matrix, CSV and JSON]
```

Every workflow tab exposes actual records or calculations: metadata and quality checks, selected derivative maps and features, validation scores and class weights, filtered errors and exports, then scenario changes and interpretation. See [methodology and metric definitions](docs/methodology.md) and the [field-level data dictionary](docs/data_dictionary.md).

## Run locally

### PowerShell · Windows

From the parent folder containing `computer-vision-pipeline`:

```powershell
cd computer-vision-pipeline
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Bash · Linux / macOS

```bash
cd computer-vision-pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The project targets Python 3.11 on Windows and Linux, CPU only. Dependencies are pinned in `requirements.txt`; delivered verification used a fresh isolated Python 3.11.2 installation on Linux.

## Verify

### PowerShell

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

### Bash

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

Delivered verification results:

- Fresh isolated installation and `pip check`: passed; no broken requirements.
- Pytest: **17 passed**, including pixel ranges, source isolation, fixed feature width, deterministic corruption, unchanged clean test data, baseline arithmetic, independent macro-F1 calculations, metrics, controls, reset, exports and app smoke tests.
- Ruff: passed.
- Notebook: executed in place from a fresh kernel; its first code cell supports starting in either the project root or `notebooks/`.
- Independent calculation: per-class precision/recall/F1 and majority-baseline arithmetic match the implementation.
- Live Chromium exercise: occlusion change, changed-settings message, one-click reset, gallery selection, CSV/JSON downloads and independent read-back passed.
- CSV read-back: **180 rows and 60 isolated test sources**.
- Case-study dialog: required sections present, scrollable, Escape closes and focus returns to the trigger.
- Layout: no horizontal page overflow at 375, 768, 1024 or 1440 pixels; content stacks on narrow screens and table alternatives are available.
- Final browser console: zero errors and zero warnings; inspected application/data requests returned HTTP 200.
- Windows launch commands are supplied but were not executed on a Windows host.

## Project guide

```text
computer-vision-pipeline/
├── app.py                              # Streamlit experience and cached orchestration
├── .streamlit/config.toml              # Local dark vision-workbench theme
├── data/
│   ├── generate_data.py                # Deterministic source-first shape renderer
│   └── __init__.py
├── src/
│   ├── preprocessing.py                # Split views, gradients, HOG and test corruption
│   ├── model.py                        # Validation-tuned linear classifier and baseline
│   ├── evaluation.py                   # Metrics, confusion, recall, errors and exports
│   ├── visualization.py                # Reusable Plotly evaluation figures
│   └── __init__.py
├── notebooks/
│   └── exploratory_analysis.ipynb      # Executed analysis using the same local functions
├── tests/                              # 17 pytest checks
├── docs/
│   ├── methodology.md
│   └── data_dictionary.md
├── assets/screenshots/
│   ├── dashboard.png                   # Genuine live desktop capture
│   └── experiment.png                  # Genuine live guided-experiment capture
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── .gitignore
```

Generated images, datasets, model artifacts, environments, secrets, caches and notebook checkpoints are ignored. Source generators are part of the project. Licensing is intentionally left to the owner.

## Methodological boundaries

Procedural shapes do not represent natural-image complexity. Local gradient histograms discard some global geometry, and a useful aggregate score can hide weak class recall. Occlusion area is rectangle area rather than exact foreground coverage. Aggregate metrics always use all test images; class/error filters affect only the table and CSV. Test data is never used for training or tuning.
