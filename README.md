# StrataPool

Code for the manuscript

> **StrataPool: tissue-structured representations for label-efficient learning with pathology foundation models** (in preparation)

StrataPool turns the tile embeddings of a frozen pathology foundation model into a patient-level prediction when only a few patients carry the endpoint label. A tissue classifier, trained once per organ on public region annotations, assigns every tile to a tissue stratum. The strata fix how tiles are aggregated, and the endpoint labels are used only to fit the feature weights of a Bayesian linear ridge readout. The foundation model is never fine-tuned, fitting needs no validation split and no GPU, and every prediction is an exact sum of tile and tissue-compartment contributions.

The readout family covers mean pooling, the tissue-selected mean, the tissue-standardised mean and the tissue-stratified mean, with or without tumour–host interface strata. StrataPool is the tissue-stratified mean with five strata: tumour, stroma, other, tumour interface and host interface.

## Paper index

| Paper section | What it shows | Code |
|---|---|---|
| Methods, tissue classifier | Linear tissue classifier on frozen embeddings (NCT-CRC-HE) | `scripts/tissue_classifier.py`, `idea-stage/fm_extract.py`, `idea-stage/head_quality.py` |
| Methods, readout and ridge | Stratified readouts, the marginal-likelihood ridge, draw plans and bootstrap intervals | `idea-stage/fm_benchmark.py`, `idea-stage/bench_stats.py` |
| Results, benefit under few labels | Five foundation models, TCGA, SR386 and transfer | `idea-stage/fm_benchmark.py`, `idea-stage/external_validation.py`, `idea-stage/method_benchmark.py` |
| Results, comparison with MIL | MIL baselines: ABMIL, CLAM-SB, TransMIL and a STAMP-style transformer | `idea-stage/mil_models.py`, `idea-stage/method_benchmark.py`, `idea-stage/mil_ext.py`, `idea-stage/mil_ext2.py`, `idea-stage/mil_refit.py`, `idea-stage/supervised_mil.py` |
| Results, composition and morphology | Ordered decomposition of the gain and composition controls | `idea-stage/composition.py`, `idea-stage/structured.py` |
| Results, prototype partitions | k-means strata against tissue strata | `idea-stage/prototype_main.py` |
| Results, breast cancer | Breast tissue classifier from BCSS and breast readouts | `idea-stage/bcss_head.py`, `idea-stage/cross_cancer.py` |
| Figures and tables | Data preparation and plotting for every figure | `paper/figures/` |

`jobs/` holds the LSF job scripts that ran each step, numbered in the order they were run. `scripts/` holds data download, manifest and quality-control code. `envs/wsi_repr.freeze.txt` is the frozen Python environment.

## Using the code

The code was written for an LSF cluster and expects the project at one root directory. Paths in the job scripts are written as `/path/to/crc_wsi_repr`, which you replace with your own location. Scripts read precomputed tile features and write summaries under that root.

The repository contains code only. It contains no slides, no tile features, no model weights and no patient-level outputs. The data come from public sources, each under its own terms: TCGA (GDC), SurGen SR386, CPTAC (Imaging Data Commons and cBioPortal), NCT-CRC-HE and BCSS. The foundation models (UNI2-h, CONCH v1, CONCH v1.5, Virchow2, Prov-GigaPath, TITAN) are obtained from their authors under their own licences.

Parts of the analysis code are not yet included, among them the lung adenocarcinoma analyses, the RNA-guided transfer analysis and the pre-registered analysis protocols. They will be added with the publication.

## Citation

A reference will be added when the manuscript is available.

## Licence

MIT, see `LICENSE`.
