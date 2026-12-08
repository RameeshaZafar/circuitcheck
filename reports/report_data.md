# 2. Data & Preprocessing

## 2.1 Dataset Source & Scope
- **Dataset:** PKU-Market-PCB (pooled across all original defect folders so we could design our own leakage-free board split).
- **Classes (7 total):** Six defect categories (`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`) plus a clean `pass` class created from defect-free board regions.
- **Unique Physical Boards:** 20 unique PCB templates (`01` through `20`), captured across multiple lighting conditions and defect placements.
- **Licence & Governance:** The public dataset listing marks the licence as `"Unknown"`. Written approval was obtained from the course instructor (Dr. Ahmad Mustafa) to use the dataset strictly for academic coursework and for the 3-member project team. Raw and cropped images are stored on private Google Drive and excluded from the public GitHub repository.

## 2.2 Leakage-Free Board-Grouped Splitting
Because multiple defect crops come from the same physical PCB template, a naive random crop-level split would place identical board textures and component layouts in both training and evaluation sets (data leakage). To prevent this, all images were grouped by `board_id` (`01`–`20`) prior to splitting using a fixed random seed (`seed = 42`):

| Split | Board Count | Board IDs | Total Crops |
| :--- | ---: | :--- | ---: |
| **Train** | 14 | `02, 05, 06, 07, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20` | 10,798 |
| **Validation** | 3 | `03, 08, 17` | 3,637 |
| **Test** | 3 | `01, 04, 09` | 5,313 |
| **Total** | **20** | **All 20 boards (0 overlap)** | **19,748** |

- **Leakage Verification:** Automated set-intersection assertions in `src/prepare_data.py` confirmed zero `board_id` overlap across `train`, `val`, and `test`.
- **Test Set Lock:** The 3 test boards (`01, 04, 09`) remain locked until final model evaluation.

## 2.3 Patch Extraction & Class Distribution
- **Defect Crops:** Each YOLO bounding-box annotation was converted from normalized coordinates to pixel coordinates and cropped around the defect center.
- **Non-Overlapping `pass` Crops:** Clean background patches were sampled from regions with zero intersection (`boxes_overlap == False`) against any defect bounding box on the same board, then downsampled to `3,500` patches (`1,975` train / `616` val / `909` test) so `pass` stays balanced with individual fault classes.
- **Missing Labels / Data Integrity:** `0` missing labels or unreadable images were found across all `19,748` crops, and all 7 classes appear in every split:

| Class | Train | Val | Test | Total | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `pass` | 1,975 | 616 | 909 | 3,500 | 17.72% |
| `mouse_bite` | 1,461 | 525 | 777 | 2,763 | 13.99% |
| `spurious_copper` | 1,554 | 480 | 723 | 2,757 | 13.96% |
| `spur` | 1,449 | 489 | 789 | 2,727 | 13.81% |
| `missing_hole` | 1,470 | 492 | 747 | 2,709 | 13.72% |
| `open_circuit` | 1,416 | 528 | 717 | 2,661 | 13.47% |
| `short` | 1,473 | 507 | 651 | 2,631 | 13.32% |
| **Total** | **10,798** | **3,637** | **5,313** | **19,748** | **100.00%** |

## 2.4 Crop Resolution Update (`32x32` -> `128x128`)
- **Initial Limitation:** The first crop pass saved tight `32x32` patches. Upscaling `32x32` patches to `224x224` for `MobileNetV2` blurred fine copper trace edges, limiting initial CNN validation accuracy (`0.4427` vs. `0.5095` for flattened `32x32` logistic regression).
- **Resolution Fix:** `CROP_SIZE` was parameterized in `src/prepare_data.py` (`CROP_SIZE = 128`) to extract `128x128` context-preserving windows centered on each defect (clamped to image boundaries) along with matching non-overlapping `128x128` `pass` crops in a separate Drive directory (`pcb_crops_128`), keeping the original dataset intact for reproducibility.