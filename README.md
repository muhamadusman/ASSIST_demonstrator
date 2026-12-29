<div align="center">

# ASSIST Demonstrator

**Automatic brain MRI segmentation for radiotherapy, from DICOM to RTSTRUCT in one Docker container**

[![Paper](https://img.shields.io/badge/Paper-Scientific%20Data-c0392b)](https://doi.org/10.1038/s41597-024-03073-x)
[![Docker](https://img.shields.io/badge/Docker-container-1f6feb?logo=docker&logoColor=white)](dockerfile)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](LICENSE)

[Overview](#overview) · [How it works](#how-it-works) · [Getting started](#getting-started) · [Input data](#input-data) · [Output](#output) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

</div>

## Overview

Radiotherapy starts with imaging, followed by segmentation of organs at risk and target volumes. The segmentation is then used for treatment planning, plan approval and treatment delivery.

This demonstrator automates the segmentation step for brain MRI. It takes a folder of DICOM images, runs all preprocessing and segmentation, and returns an RTSTRUCT file that a treatment planning system can import. It was developed in the ASSIST project to run as an app on a SAINT server, which receives images from the scanner and forwards the result. It can also be run on its own with Docker.

<p align="center">
  <img src="images/assist_demonstrator_workflow.png" width="900" alt="ASSIST demonstrator workflow. An MRI scanner sends DICOM images to a SAINT server, which selects the ASSIST demonstrator app and sends the resulting RTSTRUCT to the treatment planning system. Inside the Docker container there are six steps, each illustrated with a brain MR slice: convert, prepare, segment, upsample, clean and export.">
  <br>
  <sub>The brain images are synthetic samples from the <a href="https://github.com/muhamadusman/Assist">Assist</a> repository. The segmentations are illustrative, not output from this pipeline.</sub>
</p>

> [!IMPORTANT]
> This is a research demonstrator. It is not a medical device and is not intended for clinical use.

## How it works

[`process_pipeline.py`](process_pipeline.py) runs these steps in order:

| Step | Script | What it does |
| --- | --- | --- |
| 1. Convert | [`convert.py`](convert.py), [`singlemri.py`](singlemri.py) | Converts DICOM to NIfTI with `dcm2niix`, and sets aside the contrast-enhanced T1 series as the reference for the RTSTRUCT |
| 2. Prepare | [`getnifty.py`](getnifty.py) | Selects four MR sequences, resamples them to 256 × 256 × 140 voxels (1 × 1 × 2 mm), normalizes them and stacks them |
| 3. Segment | [`inference.py`](inference.py) | Runs a 3D SegResNet from [MONAI](https://github.com/Project-MONAI/MONAI) with sliding window inference |
| 4. Upsample | [`upsample.py`](upsample.py) | Returns the segmentation to the resolution of the contrast-enhanced T1 volume |
| 5. Clean | [`post_process.py`](post_process.py) | Keeps only the largest connected region |
| 6. Export | [`RTSTRUCT.py`](RTSTRUCT.py) | Writes each label as a region of interest in an RTSTRUCT file |

The trained weights are included in `Model_Weights.npz`.

## Getting started

You need [Docker](https://docs.docker.com/get-docker/). Clone the repository and build the image:

```bash
git clone https://github.com/muhamadusman/ASSIST_demonstrator.git
cd ASSIST_demonstrator
docker build -t assist_container .
```

Run it with your own input and output folders:

```bash
docker run --rm \
  -v /path/to/dicom:/dicom \
  -v /path/to/output:/finalOutput \
  assist_container /dicom /finalOutput
```

The model uses a GPU if one is available in the container, and otherwise runs on the CPU. To use an NVIDIA GPU, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and add `--gpus all` after `docker run`.

## Input data

Place the `.dcm` files for **one examination** directly in the input folder, without subfolders. All four sequences are required and are recognized by name:

| Sequence | Name must contain |
| --- | --- |
| T1-weighted | `Sag 3D T1 a` |
| T1-weighted with contrast | `Sag 3D T1 GD` |
| T2-weighted with contrast | `Ax T2 GD` |
| T2 FLAIR | `Sag 3D T2 flair` |

These names are specific to the scanner protocol used in the project. If yours are different, change them in `getnifty.py`, `singlemri.py`, `inference.py` and `upsample.py`.

## Output

| File | Contents |
| --- | --- |
| `RTSTRUCT_<date>_<time>.dcm` | The segmentation, linked to the contrast-enhanced T1 series |
| `completed.txt` | Written when the pipeline has finished, so that a server knows the result is ready |

The region names `GTV`, `CTV` and `BRAINSTEM` are example values. Check that `label_to_name` in `RTSTRUCT.py` matches the labels of your model.

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{akbar2024brain,
  title     = {Brain tumor segmentation using synthetic MR images - A comparison of GANs and diffusion models},
  author    = {Akbar, Muhammad Usman and Larsson, M{\aa}ns and Blystad, Ida and Eklund, Anders},
  journal   = {Scientific Data},
  volume    = {11},
  number    = {1},
  pages     = {259},
  year      = {2024},
  publisher = {Nature Publishing Group UK London},
  doi       = {10.1038/s41597-024-03073-x}
}
```

## Related work

- [Assist](https://github.com/muhamadusman/Assist): code for the paper above, with generative models and segmentation networks for brain MRI.
- [Synthetic_Memorization](https://github.com/muhamadusman/Synthetic_Memorization): a study of whether generative models memorize medical training images.

## Acknowledgements

This research was supported by the ITEA/VINNOVA project ASSIST (Automation, Surgery Support and Intuitive 3D visualization to optimize workflow in IGT SysTems, 2021-01954), LiU Cancer and the Åke Wiberg foundation.

## License

Released under the [Apache License 2.0](LICENSE).
