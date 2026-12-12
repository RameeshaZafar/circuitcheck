# Dataset Documentation — CircuitCheck

## Source
- **Dataset:** PCB Defect Dataset (PKU-Market-PCB release on Kaggle by Norbert Elter, based on Peking University Open Lab on Human Robot Interaction PCB defect data; Ding et al., 2019).
- **Source URL:** `https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset`
- **Local / Drive Storage:** Stored outside Git (`F:\circuitdataset\pcb-defect-dataset` locally; processed crops and splits kept on Google Drive and in `data/splits/*.csv`). Raw images, `.zip` files, and large model files are excluded via `.gitignore`.

## Licence & Coursework Use
- **Licence Status:** Listed as **Unknown** on the Kaggle dataset page.
- **Usage Note:** Used strictly for non-commercial university coursework (CS-451 Artificial Intelligence, Fall 2026, IIUI) and educational demonstration. No personal or sensitive data is present in the dataset.

## Structure & Classes
- **Format:** YOLO-style directories (`train`, `val`, `test`), each containing `images/` and `labels/` (`.txt` bounding-box annotations), plus `data.yaml`[cite: 3, 4].
- **Fault Classes (from `data.yaml`):**
  - `0`: `mouse_bite`[cite: 5]
  - `1`: `spur`[cite: 5]
  - `2`: `missing_hole`[cite: 5]
  - `3`: `short`[cite: 5]
  - `4`: `open_circuit`[cite: 5]
  - `5`: `spurious_copper`[cite: 5]
- **Pass Class Plan:** Fault-free reference images are not provided as a separate folder, so clean ("Pass") patches will be cropped from board areas outside annotated defect boxes during data preparation.

## Download & Inspection Steps
1. Download and extract the dataset from Kaggle to a local folder (`F:\circuitdataset\pcb-defect-dataset`) or Google Drive[cite: 3].
2. Inspect `data.yaml` to verify class IDs (`0`–`5`) and check image counts, sizes, class balance, and sample images in `notebooks/01_eda_hamna.ipynb`[cite: 5].