
# FROM SYNTHETIC TO EMPIRICAL: A Methodological Investigation of Bernoulli Naive Bayes in Spam Classification

An empirical and synthetic investigation of **Bernoulli Naive Bayes (BernoulliNB)**, examining how controlled data properties and conditional feature dependencies relate to classification performance in spam detection.

## OVERVIEW

This project investigates how synthetic environments, both satisfactory and unsatisfactory towards the conditional independence assumption of Bernoulli Naive Bayes, can potentially provide behavioral insights on model performance before real-world data is obtained and observed for empirical modelling. In a world where the common data necessary for machine learning optimization and problem-solving is ethically constrained by questions of privacy and necessity, it becomes of question how one may obtain insightful knowledge about a proposed approach for machine learning before questions of ethics become directly engaged. The project aims to simulate such an environment with BernoulliNB Spam classification as the subject to be understood.

The goal was not to generate an adequate classifier as a product, but rather to create a methodology and attempt to understand BernoulliNB model behavior before real-world data is understood through exposure. As such, the entire methodology was accomplished without any hindsight for the data relations and complexities of real-world Spam/Scam data, meaning inferences and assumptions were proposed when designing synthetic environments.

The research is organized into three primary experimental environments:

1. **Conditionally independent synthetic data:** Establishes baseline classifier behavior under controlled feature distributions, examining factors such as sample size, class priors, feature informativeness, and smoothing.
2. **Conditionally dependent synthetic data:** Introduces feature dependencies through Bayesian network structures and conditional probability tables (CPTs), examining how departures from conditional independence relate to classification performance.
3. **Empirical Discord spam classification:** Evaluates BernoulliNB on a publicly available Discord phishing/scam dataset, examining text representation and classification performance under empirical class imbalance.

## RESEARCH REPORT

The accompanying report documents the theoretical background, experimental methodology, quantitative results, and discussion.

| File | Description |
|---|---|
| [`Report.html`](Report.html) | Browser-readable research report |
| [`Report.pdf`](Report.pdf) | Portable document format |
| [`Report.docx`](Report.docx) | Editable Microsoft Word document |
| [`Report.Rmd`](Report.Rmd) | R Markdown source used to generate the reports |

All three rendered reports are generated from the same R Markdown source.

## Repository Structure

The repository separates experimental inputs, reusable Python utilities, experiment drivers, and generated results.

### ROOT DIRECTORY

| File / Directory | Purpose |
|---|---|
| `.vscode/` | Visual Studio Code workspace configuration. |
| `data/` | Experimental inputs, generation specifications, and stored datasets. |
| `helpers/` | Reusable functions for data generation, Bayesian network construction, model execution, and metric computation. |
| `model_tests/` | Main experiment modules and supporting analysis scripts. |
| `results/` | CSV outputs produced by experimental evaluations and subsequent analysis. |
| `requirements.txt` | Python package dependencies. |
| `Report.Rmd` | Source document for the research report. |
| `Report.html` | Rendered HTML report. |
| `Report.pdf` | Rendered PDF report. |
| `Report.docx` | Rendered Word report. |
| `.gitignore` | Specifies files and directories excluded from Git tracking. |

### `data/`

Contains the data and parameter specifications used throughout the experiments.

| Subdirectory / File | Purpose |
|---|---|
| `dependent_datasets/` | Binary feature datasets generated under conditional dependence. |
| `dependent_graphs/` | GraphML representations of the directed acyclic graphs (DAGs) used to define feature dependencies. |
| `images/` | Visual assets associated with the experimental structures, including DAG visualizations. |
| `proportion_dictionaries/` | Python dictionaries defining class priors and feature probabilities. |
| `real_world_datasets/` | Stored empirical datasets, including the Discord phishing/scam dataset. |

Within `proportion_dictionaries/`:

- `independent_proportions.py` contains the feature and class proportions used by the independent synthetic experiments.
- `dependent_proportions/` contains the CPT specifications for dependent Bayesian network configurations.
- `dependent_origin_000.py` provides the initial class-specific CPT definitions used by the dependent network workshop.

The dependent datasets, graph structures, and CPT specifications are related components of the same experimental configurations.

### `helpers/`

Contains reusable implementation modules that support the experiment drivers.

| Module | Purpose |
|---|---|
| `dag_packaging.py` | Constructs, combines, saves, and loads DAG structures; supports CPT generation and dependent experiment preparation. |
| `dependent_generators.py` | Generates binary observations through ancestral sampling of Bayesian networks. |
| `feature_helpers.py` | Handles feature-name normalization, CPT conversion, and feature probability calculations. |
| `independent_generators.py` | Generates conditionally independent synthetic datasets using Bernoulli feature distributions. |
| `model_runners.py` | Coordinates model fitting, train/test evaluation, and comparisons across experimental configurations. |
| `score_computers.py` | Computes confusion matrices, classification metrics, aggregated scores, and DAG-related metrics. |

### `model_tests/`

Contains the primary experiment drivers.

| Module | Purpose |
|---|---|
| `bernoulli_independent.py` | Conducts synthetic experiments under conditional independence. |
| `dependent_workshop.py` | Constructs dependent Bayesian network configurations and generates their associated datasets, graph files, and CPT dictionaries. |
| `bernoulli_dependent.py` | Evaluates BernoulliNB using the dependent datasets and network configurations prepared by the workshop. |
| `bernoulli_spam.py` | Conducts empirical BernoulliNB experiments using the Discord phishing/scam dataset. |
| `dependence_eda.py` | Provides supporting analysis of DAG structures, conditional probability tables, and dependence-related properties. |

### `results/`

Stores experiment outputs, organized by experimental environment.

| Subdirectory | Purpose |
|---|---|
| `independent_results/` | Classification results from the conditionally independent synthetic experiments. |
| `dependent_results/` | Classification results from the conditionally dependent synthetic experiments. |
| `real_spam_results/` | Empirical Discord classification results across different text-processing and model configurations. |
| `real_synthetic_analysis/` | Results associated with comparisons and analyses connecting synthetic and empirical experiments. |

Most experimental results are stored as CSV files for subsequent inspection, comparison, and reporting.

## REQUIREMENTS

### Python

The Python experiments were developed and tested using **Python 3.12.6**.

The project uses the following packages:

| Package | General purpose |
|---|---|
| `numpy` | Numerical computation and random sampling. |
| `pandas` | Dataset manipulation and CSV processing. |
| `scikit-learn` | BernoulliNB, text vectorization, train/test splitting, and classification metrics. |
| `networkx` | Directed graph and DAG construction and analysis. |
| `pgmpy` | Bayesian network representations and probabilistic inference. |
| `matplotlib` | Visualization and plotting. |
| `huggingface_hub` | Retrieval of the empirical dataset from Hugging Face. |
| `fsspec` | Filesystem interface supporting remote dataset access. |

Install all required dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

A virtual environment is recommended to isolate project dependencies.

### Optional: R Markdown

R is not required to execute the Python experiments.

To regenerate the research report, the following additional tools are required:

- R
- R packages `rmarkdown` and `knitr`
- Pandoc
- A LaTeX distribution for PDF rendering

Install the R packages:

```r
install.packages(c("rmarkdown", "knitr"))
```

Pandoc is required for report rendering. A LaTeX distribution, such as TinyTeX, is additionally required for PDF output. HTML and Word rendering do not require LaTeX.

## INSTALLATION AND SETUP

Clone the repository:

```bash
git clone https://github.com/V3xikyte/Synthetic-to-Empirical-Investigation-of-BernoulliNB-Spam-Classification.git
cd Synthetic-to-Empirical-Investigation-of-BernoulliNB-Spam-Classification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run all experiment commands from the repository root. Several modules use relative paths to locate their datasets, dictionaries, and output directories.

## RUNNING THE EXPERIMENTS

The primary experimental workflow is organized into four stages.

### 1. Conditionally Independent Synthetic Experiments

```bash
python -m model_tests.bernoulli_independent
```

Generates synthetic datasets using specified class and feature proportions, then evaluates BernoulliNB across multiple experimental configurations.

The experiments examine factors including observation counts, class imbalance, feature informativeness, train/test splits, and smoothing parameters.

Results are written to:

`results/independent_results/`

### 2. Dependent Network Construction and Dataset Generation

```bash
python -m model_tests.dependent_workshop
```

Constructs the Bayesian network configurations used in the conditional dependence experiments.

This module generates and stores:

- DAG structures in GraphML format.
- Synthetic binary datasets in CSV format.
- Class-specific CPT dictionaries in Python modules.

Generated artifacts are stored under:

- `data/dependent_graphs/`
- `data/dependent_datasets/`
- `data/proportion_dictionaries/dependent_proportions/`

**This stage should be executed before the dependent classifier experiments.** It prepares the inputs required by the next module.

### 3. Conditionally Dependent Synthetic Experiments

```bash
python -m model_tests.bernoulli_dependent
```

Loads the generated Bayesian network structures and datasets, fits BernoulliNB models, and evaluates classification performance across the dependent configurations.

Results are written to:

`results/dependent_results/`

### 4. Empirical Discord Spam Experiments

```bash
python -m model_tests.bernoulli_spam
```

Evaluates BernoulliNB on the Discord phishing/scam dataset.

The experiments use binary text representations and examine different configurations involving stop-word removal, feature-frequency thresholds, smoothing, and class-prior handling.

The current implementation retrieves the dataset through Hugging Face's `hf://` interface. An active internet connection is therefore required for this retrieval process.

Results are written to:

`results/real_spam_results/`

### Supporting Analysis: Dependence EDA

`dependence_eda.py` contains additional code for inspecting network structures and conditional probability relationships.

It is a supporting analysis module rather than a required stage in the four-step execution sequence. Its inspection calls may need to be enabled or adjusted to examine particular experimental configurations.

## REPRODUCING THE RESEARCH REPORT

From the repository root, use `Rscript` to render the report.

**HTML:**

```powershell
Rscript -e "rmarkdown::render('Report.Rmd', output_format = 'html_document')"
```

**PDF:**

```powershell
Rscript -e "rmarkdown::render('Report.Rmd', output_format = 'pdf_document')"
```

**Microsoft Word:**

```powershell
Rscript -e "rmarkdown::render('Report.Rmd', output_format = 'word_document')"
```

The resulting document is generated in the repository directory.

PDF rendering requires a working LaTeX installation. HTML and Word rendering do not.

## REPRODUCIBILITY AND LIMITATIONS

A few considerations are important when reproducing and interpreting the experiments:

- **Synthetic data are controlled environments.** Their statistical properties are determined by explicitly defined generation parameters and network structures.
- **Conditional dependence is not synonymous with classification failure.** Its effects depend on the structure and strength of feature relationships and their association with the class variable.
- **Empirical results are dataset-specific.** Findings from Discord phishing/scam messages should not automatically be generalized to email spam or other communication environments.
- **Dataset retrieval may change.** The empirical experiment currently retrieves its data remotely from Hugging Face. Reproduction should account for the dataset version and retrieval date.
- **Randomness and configurations matter.** Random seeds, sample sizes, train/test splits, feature-processing settings, and model parameters should be retained when comparing results.
- **Dependency versions may affect execution.** The included requirements file specifies package dependencies but does not currently pin every package to an exact version.

For detailed theoretical explanations, experimental specifications, quantitative findings, and interpretation, consult the accompanying research report.
