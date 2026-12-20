# 🧠 AgenticSensor: Interpretable Wearable Anomaly Diagnosis via Multi-Agent Reasoning

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="#"><img src="https://img.shields.io/badge/Architecture-Multi--Agent-10B981?style=for-the-badge&logo=openai&logoColor=white" alt="Multi-Agent"></a>
  <a href="#"><img src="https://img.shields.io/badge/Evaluation-MHEALTH%20%2B%20Real--World%20Test-3B82F6?style=for-the-badge&logo=pytest&logoColor=white" alt="Evaluation"></a>
  <a href="https://archive.ics.uci.edu/ml/datasets/mhealth+dataset"><img src="https://img.shields.io/badge/Datasets-MHEALTH%20%7C%20SisFall%20%7C%20UNIVRFall-F97316?style=for-the-badge&logo=database&logoColor=white" alt="Dataset"></a>
</p>

---

## 📐 Framework Architecture & Perception Pipeline

This repository implements the **Perception Layer (Layer 2)** within the 4-layer System Architecture Framework:

<div align="center">
  <img src="utils/framework_architecture.png" alt="System Architecture Framework" width="95%"/>
</div>

> **System Framework**: The Perception Layer transforms raw multi-modal sensor streams (accelerometer, gyroscope, ECG) into structured diagnostic insights through feature extraction, statistical signal processing, and multi-modal visual plot encoding.

### 🔄 Multi-Agent 2-Thread Pipeline

```text
Raw Sensor Data (Parquet) & Fused Image Plots
                      │
                      ▼
         [Thread 1: Vision & Evidence Pipeline]
         - Encodes multi-sensor plots into visual representations
         - Extracts baseline evidence & visual anomaly tags
                      │
                      ▼
         [Thread 2: Specialist Reasoning Engine]
         ┌──────────────────┬──────────────────┬──────────────────┐
         │  Impact Agent    │   Health Agent   │ Sensor Fault Agt │
         │ (Falls/Impacts)  │(Heart Rate/Exert)│ (Dropout/Drift)  │
         └──────────────────┴──────────────────┴──────────────────┘
                      │
                      ▼
         [Thread 2 Final Reasoning Agent]
         - Aggregates specialist reasoning & numerical evidence
         - Generates unified root-cause diagnostic report
```

---

## 🔍 Anomaly Types & Capabilities

| Anomaly Category | Target Events & Signal Characteristics |
| :--- | :--- |
| 💥 **Physical Impact** | Sudden acceleration spikes, freefall deceleration windows, and physical collision patterns. |
| 🩺 **Health Event** | Physiological stress, abnormal heart rate fluctuations, and activity state transitions. |
| 🛠️ **Sensor Hardware Fault** | Signal dropouts (zero-variance flatlines), Gaussian noise injection, value clipping, and sensor drift. |
| 🖥️ **Interactive Inspection** | PyQt visual interface for step-by-step sensor signal plot analysis and agent debugging. |

---

## 📊 Experimental Evaluation

Results below match the manuscript (IEEE Sensors Journal submission). All language-model systems use DeepSeek-V4-Flash.

### 1. On-Device Fall Detector (TinyFallNet, perception layer)

5-fold subject-disjoint cross-validation, trial level, F1 (%).

| Model | Params | MACs | UNIVRFall | SisFall | Own |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bourke 2010 | – | – | 95.54 | 91.70 | 58.95 |
| Kangas 2008 | – | – | 96.30 | 95.76 | 80.27 |
| Chen 2005 | – | – | 93.92 | 89.07 | 90.41 |
| CNN-BiLSTM | 181.7k | 5.47M | 97.82 | 97.90 | 83.75 |
| Transformer | 105.1k | 9.02M | 97.41 | 97.76 | 93.71 |
| Dilated TCN | 68.7k | 10.53M | 97.41 | 97.33 | 96.30 |
| Multi-scale 1D-CNN | 69.3k | 3.94M | 97.49 | 98.03 | 91.16 |
| **TinyFallNet (ours)** | **8.5k** | **0.09M** | 97.24 | 97.49 | 89.33 |

TinyFallNet compiles to 37.5 KB of flash and 12 KB of RAM on the ESP32-S3 and detects all 67 falls in our own recordings (recall 100%).

### 2. End-to-End Diagnosis

| Data | System | THR | TIoU | EFA | TLC | TSA | SemSim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MHEALTH (injected impacts and device faults, n = 196) | Codex | 0.724 | 0.250 | 0.240 | 0.158 | 0.000 | 0.559 |
| | Antigravity | 0.495 | 0.097 | 0.112 | 0.041 | 0.000 | 0.591 |
| | Copilot | 0.474 | 0.063 | 0.469 | 0.214 | 0.000 | 0.586 |
| | TSAD-Agents | 0.327 | 0.145 | 0.316 | 0.270 | 0.000 | 0.230 |
| | SAGE | 0.755 | 0.518 | **0.837** | 0.694 | 0.000 | 0.631 |
| | **AgenticSensor** | **0.954** | **0.645** | 0.801 | **0.781** | **0.628** | **0.775** |
| Real-world test, waist-worn ESP32-S3 node † | Codex | 0.725 | 0.502 | 0.650 | 0.625 | 0.625 | 0.677 |
| | Antigravity | 0.625 | 0.394 | 0.525 | 0.525 | 0.525 | 0.599 |
| | SAGE | **0.925** | 0.323 | 0.325 | 0.325 | 0.000 | 0.520 |
| | **AgenticSensor** | 0.875 | **0.658** | **0.775** | **0.775** | **0.750** | **0.733** |

† Common subset of the test scenarios (Section S4 of the supplementary material). On real recordings, TSA is scored on coarse activity states. Per scenario, AgenticSensor uses 1.2k tokens and 1.6 s, SAGE 0.3k and 2 s, Codex 12k and 36 s, Antigravity 22k and 44 s.

**Real-world test (214 scenarios: falls, coughing, rapid breathing)**
- Correct event family in **92.3%** of observable events and **87.0%** for an unseen participant.
- Before–event–after coarse state sequence recovered in **87.6%** of observable events.
- False alarms on 6.0 h of everyday activity reduced from 7.5 to **4.0 per hour**.

### 3. Ablation (observable real-world events)

| Variant | EFA | TSA (7 activities) | TSA (coarse) | SemSim |
| :--- | :---: | :---: | :---: | :---: |
| w/o evidence table | 0.554 | 0.529 | 0.529 | 0.669 |
| w/o HAR states | **0.926** | 0.545 | 0.826 | 0.762 |
| **Full** | 0.923 | **0.772** | **0.876** | **0.812** |

> 📌 Removing the evidence table lowers family accuracy from 0.923 to 0.554: the grounding, not the language model alone, drives the diagnosis.

---

## 🛠️ Quick Installation & Setup

1. **Clone repository:**
   ```bash
   git clone https://github.com/hoa-10/AgenticSensor-Interpretable-Wearable-Anomaly-Diagnosis-via-Multi-Agent-Reasoning.git
   cd AgenticSensor-Interpretable-Wearable-Anomaly-Diagnosis-via-Multi-Agent-Reasoning
   ```

2. **Set up virtual environment:**
   ```bash
   python -m venv env
   # On Windows: env\Scripts\activate
   # On Linux/macOS: source env/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚡ Execution Commands

- **Batch Scenario Runner:**
  ```bash
  python perception_layer/main.py
  ```

- **Single Scenario Execution:**
  ```bash
  python perception_layer/main_2.py <scenario_id>
  ```

- **Interactive GUI Visualizer:**
  ```bash
  python perception_layer/gui.py
  ```
