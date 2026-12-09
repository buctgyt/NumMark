# NumMark at DSIT 2026

This directory contains the experiment code, paper, figures and aggregate results for *NumMark: A Benchmark for Numerical Data Watermarking*.

| Directory | Contents |
|---|---|
| [01_datasets](01_datasets/official_dataset_links.txt) | Official sources for HTRU2, Dry Bean, Electricity, Tourism, weekly SST and daily SST |
| [02_experiment_code](02_experiment_code/) | Experiment scripts by task and a basic watermark demo |
| [03_experiment_results](03_experiment_results/) | Scores from the original experimental batches |
| [04_paper_and_figures](04_paper_and_figures/figure_and_table_guide.md) | Final paper and scripts for Figure 2, Figure 3 and Table III |
| [05_demo](05_demo/) | Six-dataset watermark demo |
| [06_run_outputs](06_run_outputs/) | Saved figures, tables and demo summaries |

## Reproduce the figures and check Table III

From this directory, run the commands below with Python 3, NumPy and Matplotlib 3.6 or later. Each command writes to a fresh output directory and prints its path.

```sh
./run.sh fig2
./run.sh fig3
./run.sh table3
```

Figure 2 uses saved attack scores. Figure 3 summarizes downstream utility by data-use scenario. The Table III command checks all 16 rows against the aggregate classification and attack scores. These three commands work without downloading a dataset.

## Run the watermark demo

The [coverage matrix](06_run_outputs/watermarks/coverage_matrix.csv) and [condition-level results](06_run_outputs/watermarks/condition_results.csv) report 134 supported dataset–method combinations. To execute the demo on observations, first download the official data and prepare the corresponding splits, reference scales, adapter parameters and models using the task scripts. The public release omits raw data, watermarked carriers, record-level labels and predictions, and model weights. See the [demo guide](02_experiment_code/07_watermark_demo/USAGE.md) and [third-party software sources](02_experiment_code/third_party_sources.txt).
