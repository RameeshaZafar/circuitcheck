# CircuitCheck — D2 Data Summary

## 1. Dataset Overview & Split Counts
- **Source:** PKU-Market-PCB dataset (pooled across all defect folders, cropped per bounding box plus non-overlapping `pass` regions).
- **Total unique boards:** 20 (`01` through `20`), grouped strictly by `board_id` (`seed=42`) so no board appears in more than one split.
- **Board split:**
  - **Train (14 boards):** `02, 05, 06, 07, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20` — **10,798 crops**
  - **Validation (3 boards):** `03, 08, 17` — **3,637 crops**
  - **Test (3 boards):** `01, 04, 09` — **5,313 crops** (locked until final evaluation)
  - **Total crops:** **19,748**

## 2. Class Balance Across Splits (All 7 Classes Present in Every Split)
| Class | Train | Val | Test | Total |
| :--- | ---: | ---: | ---: | ---: |
| `pass` | 1,975 | 616 | 909 | 3,500 |
| `mouse_bite` | 1,461 | 525 | 777 | 2,763 |
| `spurious_copper` | 1,554 | 480 | 723 | 2,757 |
| `spur` | 1,449 | 489 | 789 | 2,727 |
| `missing_hole` | 1,470 | 492 | 747 | 2,709 |
| `open_circuit` | 1,416 | 528 | 717 | 2,661 |
| `short` | 1,473 | 507 | 651 | 2,631 |
| **Total** | **10,798** | **3,637** | **5,313** | **19,748** |

- **Confirmation:** All 7 classes (6 defect types + `pass`) appear in every split (`train`, `val`, `test`).
- **Balance:** Each fault class has ~2,631–2,763 crops overall, and `pass` (3,500 crops, sampled from 142,421 non-overlapping candidates) is kept in the same order of magnitude without dominating the dataset.

## 3. Data Quality, Licence, & Approvals
- **Missing labels / corrupted rows:** 0 missing labels; all bounding-box annotations parsed cleanly with matching image files.
- **Known limitation (Day 3 crops):** Initial crops were saved at small resolution (`32x32`), which blurs fine trace details when upscaled to `224x224` for MobileNetV2. A `128x128` context-preserving crop set is being generated next.
- **Licence status:** Listed as `"Unknown"` on the public mirror; restricted strictly to academic coursework use only, with raw/cropped images stored on private Google Drive (excluded from GitHub).
- **Instructor approval:** Written approval obtained from course instructor Dr. Ahmad Mustafa for dataset academic use and the 3-member team (Rameesha Zafar, Hudda Farooq, Hamna Shehzad).