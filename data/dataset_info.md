# Fruits-360 fruit-type dataset

## Source and license

- Source: [https://github.com/fruits-360/fruits-360-100x100](https://github.com/fruits-360/fruits-360-100x100)
- Download: GitHub codeload ZIP of `main` (no Git history).
- Source README version: 2026.10.27.0
- Source commit on `main` queried during preparation: `bed1c24ee70de1569272de3882fbde88211c08b5`
- License: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/); attribution and share-alike terms apply.
- Citation: Mihai Oltean, *Fruits-360 dataset*, 2017-.

## Download and selected extraction size

- Downloaded archive: `fruits-360-100x100-main.zip` (870,301,091 bytes; 829.98 MiB).
- Archive SHA-256: `f0154cbdcceacb91cfe37368943da0ab43dc34a77bf58363cc6baed2d1ca222a`.
- Extracted prepared JPEGs: 9,331 files (37,205,706 bytes; 35.48 MiB).
- The archive is used as a temporary input; only selected images are extracted, not the full upstream dataset.
- Archive removal after successful preparation: yes.

## Class mapping and actual partition counts

Source variety matching is case-insensitive and requires the broad fruit name to end at a word boundary. `Grapefruit` is not included in `Grape`.

| Index | Broad class | Source varieties | Available train groups | Available test groups | Train images | Validation images | Official-test images | Total selected |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Apple | Apple 10, Apple 11, Apple 12, Apple 13, Apple 14, Apple 17, Apple 18, Apple 19, Apple 20, Apple 21, Apple 22, Apple 23, Apple 5, Apple 6, Apple 7, Apple 8, Apple 9, Apple Braeburn 1, Apple Crimson Snow 1, Apple Golden 1, Apple Golden 2, Apple Golden 3, Apple Granny Smith 1, Apple Pink Lady 1, Apple Red 1, Apple Red 2, Apple Red 3, Apple Red Delicious 1, Apple Red Yellow 1, Apple Red Yellow 2 | 7383 | 2655 | 650 | 150 | 200 | 1000 |
| 1 | Banana | Banana 1, Banana 2, Banana 3, Banana 4, Banana Lady Finger 1, Banana Red 1 | 1503 | 616 | 638 | 162 | 200 | 1000 |
| 2 | Orange | Orange 1, Orange 2, Orange 3, orange 4, Orange 5, Orange peeled 1 | 1433 | 478 | 638 | 162 | 200 | 1000 |
| 3 | Mango | Mango 1, Mango Red 1 | 598 | 294 | 478 | 120 | 200 | 798 |
| 4 | Lemon | Lemon 1, Lemon Meyer 1 | 613 | 287 | 490 | 123 | 200 | 813 |
| 5 | Grape | Grape 1, Grape Blue 1, Grape Pink 1, Grape pink 2, grape pink 3, Grape White 1, Grape White 2, Grape White 3, Grape White 4 | 2783 | 1172 | 638 | 162 | 200 | 1000 |
| 6 | Strawberry | Strawberry 1, Strawberry 2, Strawberry 3, Strawberry Wedge 1 | 1027 | 424 | 640 | 160 | 200 | 1000 |
| 7 | Pineapple | Pineapple 1, Pineapple Mini 1 | 612 | 285 | 489 | 123 | 200 | 812 |
| 8 | Pear | Pear 1, Pear 10, Pear 11, Pear 12, Pear 13, Pear 14, Pear 2, Pear 3, Pear 5, Pear 6, Pear 7, Pear 8, Pear 9, Pear Abate 1, Pear Forelle 1, Pear Kaiser 1, Pear Monster 1, Pear Red 1, Pear Stone 1, Pear Williams 1 | 5118 | 2137 | 640 | 160 | 200 | 1000 |
| 9 | Kiwi | Kiwi 1, Kiwi 2, Kiwi 3 | 708 | 235 | 566 | 142 | 200 | 908 |
| **Total** | | | | | **5867** | **1464** | **2000** | **9331** |

The same class order and integer mapping are saved in `models/class_mapping.json`.

## Sampling, partitions, and leakage limitations

- Reproducible selection and train/validation assignment use seed `42`.
- Up to 800 unique filename-index groups per class are selected from official `Training`; approximately 20% are assigned to `validation`, rounded separately within each source variety.
- Up to 200 unique filename-index groups per class are selected only from the official `Test` partition. The sampled test images remain in `test` and are never used for training or validation.
- One canonical image is retained per source-variety/index group; the unrotated image is preferred, with a rotated variant used only if needed.
- **Unresolved specimen-level leakage limitation:** the source has no explicit specimen IDs. Grouping by numeric filename index within each source variety keeps documented rotated versions together, but cannot prove that adjacent indices or different varieties are different physical specimens. Related frames could still cross training and validation. The official test partition is respected, but specimen independence between official Training and Test cannot be independently established.

## Data handling

- Every selected image is decoded and verified as a genuine 100x100 JPEG before it is written.
- Images are copied byte-for-byte; no augmentation, synthetic data, or model training is performed.
- Source archives under `data/downloads/` and image files under `data/images/` are excluded from Git.
