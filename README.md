# psp-integrity-triage-llm

Minimal code and data package for a manuscript in preparation:

**Prioritizing Integrity Threats in Gas Pipeline Incident Narratives: Cost-Aware Triage with Locally Deployed Language Models**

Han Ding, Wandi Huang, Yuyang Wang, Zhiyi Xing  
State Grid Suzhou Power Supply Company, Suzhou, Jiangsu, China

**Status: the manuscript has not yet been submitted.** This repository is provided so that the code, split manifests, and per-report outputs can be inspected and reproduced. It will be linked from the manuscript's Data Availability statement at submission. Please cite the repository until the paper is published; the citation will be updated after publication.

## Scope

This is a deliberately minimal package. It contains only the material needed to reproduce and audit the reported results:

| Path | Contents |
| :--- | :--- |
| `exp_iter*.py` | Core experiment, evaluation, calibration, routing, and latency scripts |
| `src/` | Shared configuration, Ollama client, and GCR utilities used by the core scripts |
| `splits/` | `pilot_frame.csv` (PHMSA), `d6_frame_public.csv` (OSHA, narrative/title fields removed), `d6_label_map.csv` |
| `runs/pilot_phmsa/` | Per-report class probabilities (`iter12_probs_*.npz`), summary metrics (`iter12_summary_*.csv`), cost matrix, cost-sensitivity summary, clean idle latency, router output |
| `runs/dataset_d6/` | Per-report class probabilities (`iter16_probs.npz`, `iter16_text_probs.npz`), summary metrics, latency |
| `PROMPTS.md` | Summary of the prompt templates; exact strings are embedded in the scripts |

Not included: raw incident narratives, model weights, fine-tuned checkpoints, API keys, figures, and intermediate/exploratory outputs. The split manifests keep only report identifiers, dates, labels, and split membership.

## Data sources

- PHMSA Gas Transmission and Gathering Incident Data (January 2010 to present):
  https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data
- OSHA Severe Injury Reports (January 2015 to December 2025):
  https://www.osha.gov/severeinjury

To rebuild the frames from raw files, download the public datasets and place them under `data/raw/` using the paths expected by `exp_iter11_phmsa_pilot.py` and `exp_iter15_d6_build.py`. Raw narrative text is not redistributed here.

## Environment

- Python 3.13.11
- NumPy 2.4.4, pandas, SciPy, scikit-learn 1.8.0, PyTorch 2.11.0 (CPU), matplotlib 3.10.9
- `transformers` 5.24.1 and `huggingface-hub` 1.33.0 (after the documented upgrade)
- Ollama 0.40.21 for local `qwen3.5:4b`, `tev1:0.8b`, and `tev1:latest`
- CPU-only workstation (Intel Core i7-1260P, 15.7 GB RAM, Windows); no GPU

Install Python dependencies with `pip install -r requirements.txt`. Model weights, API keys, and the fine-tuned checkpoint are not included; install the Ollama models locally if you want to rerun inference. No cloud API is required for the reported results.

## Reproduction notes

- Run scripts from the repository root; paths are relative (`runs/`, `data/`, `src/`).
- Per-report probability archives and the public split manifests are sufficient to recompute the summary metrics and paired-bootstrap tests with the evaluation scripts. The reported summary tables are included for direct inspection.
- The scripts are research code, not a packaged library. Model tags, Ollama endpoints, and local paths may need adjustment on another machine.
- Exact prompt strings are in `exp_iter11_phmsa_pilot.py` (PHMSA), `exp_iter16b_d6_infer.py` (OSHA), `exp_iter14b_qwen_logprobs.py` (log-probability parsing), and `exp_iter14c_laya.py` (Laya).

## AI-assisted code

Parts of the experiment and analysis code were drafted with **DeepSeek** assistance and were reviewed, edited, and verified by the authors. The authors take full responsibility for the code and for every reported result. This note is provided for transparency and is consistent with the manuscript's AI-use disclosure.

## Licenses

- **Code:** MIT License (see `LICENSE`).
- **Derived data, split manifests, summary tables, and documentation:** CC BY 4.0 (see `DATA_LICENSE`).
- The original PHMSA and OSHA data remain subject to their publishers' terms; this repository does not relicense the raw source data.

## Contact

Han Ding, hding1998@foxmail.com
