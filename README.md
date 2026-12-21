# AIO-CAST

**Accurate and high-resolution cell-type annotation for single-cell spatial transcriptomics**

## Overview

AIO-CAST is an scRNA-seq reference-based framework that applies an all-in-one decision strategy to jointly evaluate matching and exclusion evidence for each reference cell type. By requiring matching evidence to outweigh both exclusion evidence and matching evidence for competing classes, AIO-CAST refines decision boundaries among closely related subtypes while directly isolating unrepresented cell types as “unknown” without score thresholding.

A shared autoencoder maps reference and spatial expression profiles into a common embedding space. For each spatial cell, the all-in-one classifier computes a matching score and an exclusion score for every reference cell type. If the highest score is a matching score, AIO-CAST assigns the corresponding cell type. If it is an exclusion score, AIO-CAST labels the cell as **unknown**. No user-defined threshold is required.

![AIO-CAST workflow showing the shared autoencoder, matching and exclusion scores, and the decision rule for known and unknown cells](images/AIO-CAST.png)

## Benchmarks and applications

We compared AIO-CAST with five other single-reference methods across five datasets generated with MERFISH, Xenium, CosMx SMI and Slide-tags. AIO-CAST achieved higher average class-balanced accuracy and maintained its performance advantage under simulated gene dropout and count downsampling.

| Case | Application | Main finding |
| --- | --- | --- |
| [Case 1](Tutorial/Tutorial_case1_correct_manual_annotations.ipynb) | Mouse hypothalamic preoptic area · MERFISH | AIO-CAST corrected ambiguous clustering annotations and recovered cell types lacking canonical markers. |
| [Case 2](Tutorial/Tutorial_case2_precise_cell_subtype_annotation.ipynb) | Human breast cancer · Xenium | AIO-CAST resolved tumor and immune cell subtypes to enable subtype-resolved spatial cell-cell communication. |
| [Case 3](Tutorial/Tutorial_case3_unknown_cell_type_detection.ipynb) | Mouse kidney injury · seqFISH | AIO-CAST isolated injury-associated cell states in seqFISH kidney data while reducing the misclassification of neighboring healthy cells. |

## Getting started

Clone the repository with Git and run the setup commands from the repository root.

```bash
git clone https://github.com/Gaolab-XDU/AIO-CAST.git
cd AIO-CAST
```

### Environment setup

Use [Conda](https://docs.conda.io/) to create the `aiocast` environment. Choose the commands for your operating system.

**Linux**

```bash
conda env create --name aiocast --file environment/aiocast_linux.yml
conda activate aiocast
```

**Windows (Anaconda Prompt)**

```bat
conda env create --name aiocast --file environment\aiocast_windows.yml
conda activate aiocast
```

### Tutorials

Open a notebook in [Tutorial/](Tutorial/) with Jupyter or VS Code and select the Python kernel for `aiocast`. Start the kernel in the repository root or the `Tutorial/` directory.

The datasets are separate from this repository. Place the reference and spatial `.h5ad` files in `data/case/` for case studies or `data/performance/` for benchmarks. To use a different location, edit `--data_dir` in the notebook. Check the filenames against `--sc_name` and `--st_name` before running the remaining cells.

- [Case 1](Tutorial/Tutorial_case1_correct_manual_annotations.ipynb) — **Correcting clustering-based cell-type annotation.**
- [Case 2](Tutorial/Tutorial_case2_precise_cell_subtype_annotation.ipynb) — **Precise cell subtype annotation in the tumor tissue.**
- [Case 3](Tutorial/Tutorial_case3_unknown_cell_type_detection.ipynb) — **Detection of injury-associated cellular states absent from the reference.**

| Benchmark dataset | Platform | Notebook |
| --- | --- | --- |
| Mouse primary motor cortex | MERFISH | [MOP](Tutorial/Tutorial_performance_MOP.ipynb) |
| Mouse kidney | MERFISH | [Kidney](Tutorial/Tutorial_performance_Kidney.ipynb) |
| Human breast cancer | Xenium | [BC](Tutorial/Tutorial_performance_BC.ipynb) |
| Human non-small cell lung cancer | CosMx SMI | [NSCLC](Tutorial/Tutorial_performance_NSCLC.ipynb) |
| Human prefrontal cortex | Slide-tags | [HPFC](Tutorial/Tutorial_performance_HPFC.ipynb) |

## Repository contents

| Directory | Contents |
| --- | --- |
| [AIO-CAST/](AIO-CAST/) | `AIO_CAST.py`, `down_sampling.py`, `loss.py`, `main.py`, `model.py`, `preprocess.py`, `train.py`, `utils.py` |
| [environment/](environment/) | Conda environment files for Linux and Windows |
| [Tutorial/](Tutorial/) | Three case studies and five benchmark notebooks |
| [images/](images/) | AIO-CAST workflow diagram |

---

Cell icons in the workflow are from [Bioicons](https://bioicons.com/). The epithelial cell and dendritic cell icons are by Helicase 11 ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). The lymphocyte and promyelocyte icons are by DBCLS ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
