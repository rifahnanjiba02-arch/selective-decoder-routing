# Selective Decoder Routing for Surface Code Data

This research project studies **when to use correlated matching instead of PyMatching** on real hardware-derived surface-code syndrome data. A router sees allowed syndrome and experiment features, chooses one of two existing decoder predictions for each shot, and aims for **low logical error rate (LER) with less unnecessary correlated-matching use**. The router is a selector, not a quantum error-correction decoder.

Logistic Regression, Random Forest, XGBoost, and a variational quantum classifier (VQC) are candidate routers for the **same routing objective**. This is not primarily an ML-versus-QML benchmark. The main system figures are **LER versus correlated-matching usage** and **LER versus measured runtime**. Saved results now cover decoder feasibility, feature checks, classical and VQC validation, the Week 3 validation threshold sweep, and the held-out test evaluation. The [two-day completion plan](docs/PROJECT_COMPLETION_PLAN.md) and [report-writing guide](paper/REPORT_WRITING_GUIDE.md) use those completed results to finish the project without another data download.

The [Hugging Face dataset](https://huggingface.co/datasets/Bauxitiego/surface-code-syndromes) reformats [Google Quantum AI's original experimental data](https://zenodo.org/records/6804040). It includes train, validation, and test splits and stored per-shot decoder predictions. The full dataset is not kept in this repository.

```text
Real syndrome data
       ↓
Feature extraction
       ↓
Routing model
       ↓
Choose PyMatching or correlated matching
       ↓
Final decoder prediction
       ↓
System evaluation
```

## Decoder outcomes and evaluation logic

Start by checking the dataset schema and split definitions on a small development sample. For each shot, compare each decoder prediction with the true logical label. The four outcome groups are:

| PyMatching | Correlated matching | Meaning |
| --- | --- | --- |
| Correct | Correct | Both succeed |
| Wrong | Correct | **Rescue opportunity**; positive routing target |
| Correct | Wrong | Switching would harm this shot |
| Wrong | Wrong | Neither decoder succeeds |

The rescue opportunity is `PM wrong AND CM correct`. The **oracle LER** is the fraction `PM wrong AND CM wrong`: even a perfect selector of these two predictions fails there. PyMatching LER and correlated-matching LER are each the fraction of shots their respective decoder gets wrong. Use decoder predictions and the true label only for targets and evaluation, never as router input features.

## Notebooks

The first notebook, `00_dataset_and_feasibility.ipynb`, is complete. Its saved Colab run covers the pinned 50,000-row train sample, schema checks, four decoder outcomes, five rates, and the rescue-only routing target. All 16 code cells ran in order with no error outputs. The [data dictionary](docs/DATA_DICTIONARY.md) records the schema checks, and the [combined Week 1 findings](results/feasibility/week1_findings.md) record settings, results, and limitations. Notebooks 01–05 have saved results; notebook 02 has execution counts for all nine code cells. The completed notebooks call reusable code from the `router` package inside `src/` (for example, `from router.decoders import summarize_outcomes`):

| Notebook | Responsibility |
| --- | --- |
| `00_dataset_and_feasibility.ipynb` | Week 1, complete: inspect the train sample and schema; calculate decoder outcomes, rates, and the rescue-only routing target. |
| [`01_feature_engineering.ipynb`](notebooks/01_feature_engineering.ipynb) (complete) | Saved train and validation feature checks for detection-event count and density, round activity, active rounds, maximum round activity, distance, rounds, and basis. Padded positions are masked with `round_widths`. |
| [`02_classical_routers.ipynb`](notebooks/02_classical_routers.ipynb) (saved validation run) | Compare Dummy, Logistic Regression, Random Forest, and XGBoost on one rescue target and the same validation rows; report provisional 0.5-threshold system results. |
| [`03_qml_router.ipynb`](notebooks/03_qml_router.ipynb) (saved validation run) | Train and score a bounded VQC/QML routing candidate using compact features for the same routing objective. |
| [`04_routing_tradeoff.ipynb`](notebooks/04_routing_tradeoff.ipynb) (saved validation run) | Sweep thresholds on validation data, select the VQC under the 50% CM-usage budget, and freeze the model and threshold before test access. See the [validation table](results/tables/week3_validation_tradeoff.csv), [full curve](results/figures/week3_ler_vs_cm_usage.png), [budget-region curve](results/figures/week3_ler_vs_cm_usage_zoom.png), and [freeze record](results/tables/week3_freeze.json). |
| [`05_final_evaluation.ipynb`](notebooks/05_final_evaluation.ipynb) (saved test run) | Reload the frozen router, evaluate it once on the predeclared test sample, and measure end-to-end routing time on a separate same-shot recomputed-decoder workload. Section 12 tests an exact frozen-VQC lookup. See the [final result note](results/model_scores/week3_final.md). |

For a Colab runtime, the intended setup is:

```bash
git clone https://github.com/rifahnanjiba02-arch/selective-decoder-routing.git
cd selective-decoder-routing
pip install -e .
```

The completed Colab notebooks download the required `router` files and install their runtime dependencies. Both setup styles call the same package functions.

Week 2 is complete: the feature extractor and tests are merged; notebook 01's saved Colab run and [feature note](results/tables/week2_feature_checks.md) checked 50,000 train and 10,000 validation feature rows; and notebook 02 trained all four classical routers on the published train sample and compared them on the published validation sample. Its [classical-router results](results/model_scores/week2_classical.md) report rescue-target metrics and final decoder LER, correlated-matching usage, rescues captured, and harmful switches. Week 3's [decoder runtime notebook](notebooks/decoder_runtime_motivation.ipynb) establishes a same-shot timing method and records prediction-matching limits; notebook 03 validates the bounded VQC; notebook 04 selects and freezes the VQC at threshold `0.49101712094315775`; and notebook 05 reports the held-out result. On 100,000 test shots, its LER was `0.27308` versus `0.28459` for always-PyMatching and `0.26531` for always-CM. An exact lookup saved 9.96% warm per-shot time against CM on one separate 500-shot configuration, but its setup cost does not pay back at that workload size. See the [final result note](results/model_scores/week3_final.md), [Week 3 task guide](docs/WEEK_3_TASK_GUIDE.md), and [completion plan](docs/PROJECT_COMPLETION_PLAN.md).

The focused [PM–router–CM runtime graph](results/figures/week3_pm_router_cm_runtime.png) shows both warm per-shot time and a setup-inclusive calculation for the tested 500 shots. Its [PDF](results/figures/week3_pm_router_cm_runtime.pdf) is suitable for the report; regenerate both with `MPLCONFIGDIR=/tmp python scripts/plot_week3_runtime.py` in an environment with Matplotlib.

Install optional QML dependencies for notebooks that load the VQC: `pip install -e '.[qml]'`. Notebook 05 also installs the recorded Stim and PyMatching versions for its separate timing experiment. Keep notebook code focused on exploration and presentation; add reusable logic to the `router` package inside `src/`.

## Repository layout

```text
selective-decoder-routing/
├── README.md
├── requirements.txt            # convenience: installs pyproject dependencies
├── pyproject.toml
├── Makefile
├── .gitignore
├── configs/
│   ├── data.yaml
│   ├── features.yaml
│   └── models.yaml
├── notebooks/
│   ├── 00_dataset_and_feasibility.ipynb  (complete)
│   ├── 01_feature_engineering.ipynb      (complete)
│   ├── 02_classical_routers.ipynb        (saved validation run)
│   ├── 03_qml_router.ipynb               (saved validation run)
│   ├── 04_routing_tradeoff.ipynb         (saved validation run)
│   └── 05_final_evaluation.ipynb         (saved test run)
├── src/
│   └── router/
│       ├── __init__.py
│       ├── data.py            # dataset and development sampling
│       ├── decoders.py        # decoder outcome accounting
│       ├── labels.py          # positive routing target
│       ├── features.py        # Week 2 feature extraction
│       ├── routing.py         # threshold and decoder selection
│       ├── evaluate.py        # rescue-target and system validation metrics
│       ├── plots.py           # shared validation plots
│       └── models/
│           ├── __init__.py
│           ├── classical.py       # Week 2 classical router pipelines
│           └── qml.py
├── results/
│   ├── README.md
│   ├── feasibility/
│   ├── figures/
│   ├── tables/
│   └── model_scores/
├── artifacts/                 # local only; Git-ignored
│   ├── features/             (planned)
│   └── models/               (planned)
├── app/
│   └── streamlit_app.py      # reserved; dashboard not implemented
├── docs/
│   ├── PROJECT_GUIDE.md
│   ├── DATA_DICTIONARY.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── WEEK_1_TASK_GUIDE.md
│   └── WEEK_1_SCHEDULE.md
├── paper/
│   └── README.md
└── tests/
    ├── test_data.py
    ├── test_features.py      # hand-checked feature tests
    ├── test_classical.py     # offline classical router tests
    └── test_routing.py
```

Entries marked `(planned)` are listed for the intended workflow and have not been created. Local artifacts are ignored by Git.

The Python package, configuration templates, and protocol are the starting point for the project. Week 1's feasibility work is documented in its [schedule](docs/WEEK_1_SCHEDULE.md) and [task guide](docs/WEEK_1_TASK_GUIDE.md). Week 2 covered feature engineering and classical routers; Week 3 covered validation selection and the held-out evaluation. The [completion plan](docs/PROJECT_COMPLETION_PLAN.md) now focuses on writing the measured tradeoff report, using the [report guide](paper/REPORT_WRITING_GUIDE.md). See also the [project guide](docs/PROJECT_GUIDE.md), [data dictionary](docs/DATA_DICTIONARY.md), and [experiment protocol](docs/EXPERIMENT_PROTOCOL.md).
