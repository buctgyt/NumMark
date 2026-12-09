# NumMark benchmark for numerical data watermarking

NumMark evaluates whether a watermark can be recovered and whether the watermarked data still serve their intended purpose. It includes implementations of watermarking methods, evaluation protocols for classification, forecasting and oceanographic tasks, and a local console for comparing configurations against protection and utility requirements.

For the figures, tables and reproduction commands accompanying the DSIT paper, see the [DSIT 2026 release](https://github.com/buctgyt/NumMark/tree/1a29add/DSIT2026).

## Quick start

Run the commands below from the directory containing this README (`master_project/` in the GitHub repository). The example and tests use Python 3.10 and require no dataset downloads.

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-smoke.txt
python examples/score_bits.py 00 '?1000000'
python -m unittest discover -s tests/rp1 -p 'test_k1_qim_grouped_v2.py'
python -m unittest discover -s tests/rp1 -p 'test_k1_utility_gate_v1.py'
```

The original message is one byte of zeros. In the supplied extraction, the first bit is missing (`?`) and the second bit is wrong (`1`). Both count as errors, so the bit error rate (BER) is 2/8, or **0.25**. This command runs the scorer alone. The tests also cover grouped quantization index modulation (QIM) and the conditions a configuration must meet before downstream utility is evaluated.

## Code guide

| Research question | Where to start |
| --- | --- |
| How are message recovery and distortion scored? | [Scoring rules](scripts/rp1/benchmark_contract_v1.py), [watermark implementations](src/watermark/benchmark/), [method registry](configs/rp1/benchmark_registry_v1.json) |
| When is a configuration eligible for utility evaluation? | [Eligibility checks](scripts/rp1/k1_utility_gate_v1.py), [tasks and metrics](configs/rp1/task_metric_registry_v4_2.json) |
| How are HTRU2 and Dry Bean used for classification? | [Data preparation](scripts/rp1/k1_data_adapter.py), [grouped QIM](scripts/rp1/k1_qim_grouped_v2.py), [classification configuration](configs/rp1/k1_current_execution.json) |
| How is forecast utility measured? | [Electricity task](configs/rp1/k2_electricity_task_v1.json), [Tourism ETS configuration](configs/rp1/tourism_ets_current.json), [ETS evaluation script](scripts/rp1/run_tourism_ets_utility_v1.py) |
| Does watermarking change sea surface temperature reconstruction or marine heatwave detection? | [Weekly temperature reconstruction](scripts/rp1/k3_reconstruction_v1.py), [S-DEIM implementation](downstream/sdeim_python/src/), [daily marine heatwave evaluation](scripts/rp1/k4_mhw_domain_v1.py) |
| How does the console register data and compare configurations? | [Frontend](apps/watermark-console/), [backend](src/watermark/system/console_api/), [server entry point](scripts/system/serve_console_api.py) |

Other research code includes the [earlier ocean watermark benchmark](SciWaterBench/), [SRP watermarking](v2_srp_watermark/), [batch experiment runner](rq3_campaign_runner/), [RP2 solvers and task adapters](src/watermark/rp2_da/) and [test suite](tests/).

## Run the local console

The frontend uses Node.js and npm. Create a separate Python 3.13 environment for the backend because its NumPy requirements differ from those of the classification tests.

```bash
(cd apps/watermark-console && npm ci && npm run build)
python3.13 -m venv .venv-console
.venv-console/bin/python -m pip install -r apps/watermark-console/backend-requirements.txt
.venv-console/bin/python scripts/system/serve_console_api.py --port 5188
```

Open <http://127.0.0.1:5188/>. The server listens on the local machine and writes run records under `results/`. The frontend dependency versions are recorded in [package-lock.json](apps/watermark-console/package-lock.json). The [backend environment snapshot](apps/watermark-console/backend-requirements.lock.txt) records the versions used during development.

## Reusing an experiment

1. Read the task configuration first. Check where watermarking is applied, whether the model is retrained, and which original predictions or outputs serve as the reference. Historical and deferred implementations remain available for inspection. The method registry records their evaluation status.
2. Obtain the data from the [official sources for the six main datasets](docs/dataset-sources.txt). Match the version, fields and splits to the task configuration. The [classification dependencies](configs/rp1/k1_requirements.txt) are listed separately. Forecasting tasks may also require R, the forecast package or a task-specific deep learning environment. Some implementations require a C compiler, OpenSSL or Java.
3. Consult the [upstream software sources](docs/third-party-sources.txt) for PhiMark, TSForecasting, R forecast and marineHeatWaves. Some scripts load a previously trained model or a saved watermarked dataset. Reproducing the corresponding result requires those original artifacts.
4. Review historical scripts before running them in a separate working directory. Some use absolute paths, overwrite outputs, create execution markers or launch a full batch. The [path inventory](docs/paths-to-review.txt) identifies files containing literal paths to the original home directory. Task configurations list additional dependencies.

## Release scope

This directory contains source code, configurations, console assets and selected summary tables. Raw datasets, trained models, private configurations and keys, virtual environments, manuscripts, defense recordings and upstream source with unconfirmed redistribution terms are omitted. Generate your own keys for deployment. The [frontend vendor directory](apps/watermark-console/vendor/) records attribution and license information for reused components. This release does not specify a project-wide open-source license.

Five scripts differ from their original working copies. Two document-generation scripts and two frontend checks use placeholder paths under `local-inputs/`. One early WGTD script reads its key from the `NUMMARK_WGTD_DEVELOPMENT_KEY_HEX` environment variable. Their checksums therefore differ from the source snapshots used for the original experiments. [SHA256SUMS](SHA256SUMS) lists the checksums for the distributed files.

Release checks covered the BER example, the two test modules above, the frontend build and basic backend entry points. The full browser workflow and the original dataset experiments were outside the scope of these checks.
