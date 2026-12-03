# Effect of background and photographing conditions on pulse classification

Code for: Ingle, A., Ingle, N. *Effect of background and photographing conditions on deep learning classification of five pulses.* (manuscript under review).

Data (photographs and metadata): https://doi.org/10.5281/zenodo.24738771
Archived copy of this code: included in the Zenodo record above as `pulse-field-robustness_code.zip`.

## What is here

```
notebooks/        Google Colab notebooks, in the order they were run, with their saved outputs
src/              the three helper modules as used in the final evaluation
collection_app/   the Google Apps Script web app used to take and file the field photographs
FROZEN_SETTINGS.json   settings fixed before the held-out test sessions were evaluated
requirements.txt  Python packages used
LICENSE           MIT
```

## Notebooks and the sections of the paper they produce

| Notebook | What it does | Paper |
|---|---|---|
| 01_round1_data_check | inventory of the controlled photographs, duplicate check | 2.1 |
| 01b_round1b_samples | small fixed sample of photographs and logs for inspection | 2.1 |
| 02_round2_preprocess | grain finding on the controlled photographs (background model, Otsu, U²-Net) and per-photograph measurements | 2.4 |
| 03_round3_controlled_experiments | confound audit (background-only and size baselines) and controlled results | 2.5 to 2.7, 3.1 to 3.4 |
| 04a_round4_field_setup | field pipeline with SAM, checks that it matches the training preprocessing | 2.8 to 2.10 |
| 04b_round4b_field_models | field-style augmentation, training of the +FA models, development-session results | 2.11, 3.5 |
| 04c_round4c_final_eval | one-time evaluation of the held-out test and external sessions with the frozen settings | 2.12, 3.6 to 3.8 |
| 05a, 05b, 05c | mask labelling by eye, shadow check and the post-hoc shadow rule | 3.5.5, Supplementary material |
| 06_bootstrap_ci | photograph-level bootstrap confidence intervals | 2.12, 3.6, 3.7 |
| fig_* | figures 3 to 5 and supplementary figures S1, S2, S6 and S7 | figures |

Each notebook writes its helper modules to `/content/` when it starts, so it runs on its own. Earlier notebooks contain the earlier versions of these modules exactly as they were run; `src/` holds the final versions used from round 4b onwards.

## Running

The notebooks were run in Google Colab (CPU for preprocessing, GPU for training) with the data in Google Drive under `My Drive/beans_project/`. To rerun them, download the data from Zenodo, place it in the same folder layout, and run the notebooks in order. The Segment Anything ViT-B checkpoint (`sam_vit_b_01ec64.pth`) is downloaded from the official SAM release.

The held-out test and external sessions were evaluated once, by `04c_round4c_final_eval`, after the settings in `FROZEN_SETTINGS.json` were written; the file also lists the MD5 checksum of every trained model.

## Collection app

`collection_app/` is the web app used to take the field photographs on a phone. It saves each photograph to Google Drive under `session/class/type/` and logs it in a spreadsheet. To use it, create a new Apps Script project, copy in the three files, set `ACCESS_CODE`, `ALLOWED_EMAILS` and (after the first deployment) `APP_URL` at the top of `Code.gs`, run `setup` once and deploy it as a web app.

## Citation

Please cite the paper and the dataset (https://doi.org/10.5281/zenodo.24738771).

## Licence

MIT, see `LICENSE`.
