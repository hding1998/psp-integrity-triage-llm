# Prompt templates (summary)

The exact prompt strings are embedded in the scripts. This note summarizes the
templates used for the reported results; the scripts are the authoritative
source.

## Shared prefix (PHMSA, Qwen3.5-4B)

The eight PHMSA cause categories are listed with the same one-sentence criteria
used for the Tev1 endpoint, followed by `Incident report:` and the narrative
(first 300 words). Decoding is greedy with thinking disabled.

## Qwen3.5-4B extraction modes

| Mode | Instruction | Output budget | Probability source |
| :--- | :--- | :--- | :--- |
| Hard label (0-shot) | Answer with exactly one class code | at most 8 new tokens | one-hot over the returned code |
| Hard label (8-shot) | Eight labeled training-pool reports (one per class, first 60 words each) are prepended, then the same question | at most 8 new tokens | one-hot over the returned code |
| Verbalized JSON | Return a JSON object with one probability per category, summing to 1 | at most 160 new tokens | parsed JSON probabilities |
| First-token log-probabilities | Categories are mapped to letters A–H; answer with exactly one letter and no explanation | 1 new token | top-20 next-token log-probabilities; absent letters assigned `min(top-20) - 2`; softmax over A–H |

## Tev1 (System-1 endpoint)

One request bundles six questions:

1. the main eight-class choice question (task statement plus one criterion per class);
2. four yes/no concept questions (excavation, corrosion, pipe or weld defect, equipment fault);
3. one integrity-urgency rating (low, moderate, high, critical).

The endpoint returns a probability per class for each question. Zero-shot rows
use only the main question's probabilities. On OSHA short narratives, only the
single main question is sent.

## Laya (open-weight System-1 encoder)

The same main question and narrative are sent; the model returns class
probabilities directly, without auxiliary questions.

## Where to find the exact strings

- PHMSA: `exp_iter11_phmsa_pilot.py`
- OSHA: `exp_iter16b_d6_infer.py`
- Qwen log-probability parsing: `exp_iter14b_qwen_logprobs.py`
- Laya: `exp_iter14c_laya.py`
