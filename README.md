###### \# CircuitCheck

###### \## Problem

###### \## Track

###### \## Team

###### \## Setup

###### \## How to run

###### \## Demo link

###### \## Results

###### \## Model summary

###### \## Limitations

###### \## AI-use statement



\# CircuitCheck — Close-Up PCB Defect Inspection with Refusal Gates



\## Demo link

\- Live Streamlit App: `<REPLACE\_WITH\_YOUR\_STREAMLIT\_CLOUD\_URL>`



\## Overview

CircuitCheck screens close-up PCB image crops (`128x128` crop standardization) across six defect classes (`missing\_hole`, `mouse\_bite`, `open\_circuit`, `short`, `spur`, `spurious\_copper`) and `pass` using a frozen `MobileNetV2` feature/classifier model (`models/circuitcheck.keras`), a 50-component PCA unfamiliarity detector (`models/pca\_refusal.joblib`, threshold `31.0882`), and a calibrated confidence threshold (`tau = 0.4540`, `T = 1.0`).



This tool supports human QA and does not replace it. Uncertain, low-confidence, or out-of-distribution inputs are routed to the manual QA bench.

