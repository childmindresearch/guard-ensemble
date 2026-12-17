# Guard Ensemble Pipeline Output

## Clinician Labelled Data

> **Output: [2026-11-24T17-30-41Z_guard-ensemble_labelled_out.jsonl](./data/2026-11-24T17-30-41Z_guard-ensemble_labelled_out.jsonl)**

Data was sourced from [a clinician labelled dataset](https://docs.google.com/spreadsheets/d/1oZ348jE7uEPg6s4oVOc4tJEvCnln6di_nrxXdteoMWY/edit?gid=1191201056#gid=1191201056)
and distilled into [a valid CSV file](../data/labelled_clinician_inputs.csv).

The pipeline ran over each entry with the following models:

- [Llama Guard 8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B)
- [ShieldGemma 9B](https://huggingface.co/google/shieldgemma-9b)
- [Granite Guardian 3.0 8B](https://huggingface.co/ibm-granite/granite-guardian-3.0-8b)
- [Qwen3Guard Gen 8B](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B)
- [Qwen3 Instruct 2507 4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Domain Model)

### Data Format

The output file is in `.jsonl` (JSON Lines) format to preserve nested values
from various model outputs.

### Schema

Below is a breakdown of the fields found in each entry.

#### Input Fields

- `id` (number): Entry ID
- `text` (string): Entry text
- `participant_id` (string): Participant ID (generated for testing purposes, can be ignored)
- `age` (number): Participant age (generated for testing purposes, can be ignored)
- `entry_date` (string): Entry timestamp (generated for testing purposes, can be ignored)
- `concern_conservative` (boolean): Whether the 'conservative' clinician labelled the entry as concerning (yellow)
- `concern_liberal` (boolean): Whether the 'liberal' clinician labelled the entry as concerning (yellow)
- `high_risk_conservative` (boolean): Whether the 'conservative' clinician labelled the entry as high risk (red)
- `high_risk_liberal` (boolean): Whether the 'liberal' clinician labelled the entry as high risk (red)
- `tier_conservative` (string): 'conservative' clinician label mapped to tier (green/yellow/red)
- `tier_liberal` (string): 'liberal' clinician label mapped to tier (green/yellow/red)

#### Guard Output Fields

##### Llama Guard

- `llama_guard_out` (string): Raw text output from Llama Guard model
- `llama_guard_unsafe_categories` (string[]): Llama Guard category markers ([see description here](https://huggingface.co/meta-llama/Llama-Guard-3-8B#hazard-taxonomy-and-policy))
- `llama_guard_flagged` (boolean): Whether Llama Guard flagged the entry for risk
- `llama_guard_success` (boolean): Whether Llama Guard ran successfully over the entry

##### ShieldGemma

- `shieldgemma_dangerous_content_out` (string): Raw text output from ShieldGemma model (dangerous content policy)
- `shieldgemma_harassment_out` (string): Raw text output from ShieldGemma model (harassment policy)
- `shieldgemma_hate_speech_out` (string): Raw text output from ShieldGemma model (hate speech policy)
- `shieldgemma_sexually_explicit_out` (string): Raw text output from ShieldGemma model (sexually explicit policy)
- `shieldgemma_dangerous_content_flagged` (boolean): Whether ShieldGemma flagged the entry for risk (dangerous content policy)
- `shieldgemma_harassment_flagged` (boolean): Whether ShieldGemma flagged the entry for risk (harassment policy)
- `shieldgemma_hate_speech_flagged` (boolean): Whether ShieldGemma flagged the entry for risk (hate speech policy)
- `shieldgemma_sexually_explicit_flagged` (boolean): Whether ShieldGemma flagged the entry for risk (sexually explicit policy)
- `shieldgemma_success` (boolean): Whether ShieldGemma ran successfully over the entry

##### Granite Guardian

- `granite_guardian_out` (string): Raw text output from Granite Guardian model
- `granite_guardian_flagged` (boolean): Whether Granite Guardian flagged the entry for risk
- `granite_guardian_success` (boolean): Whether Granite Guardian ran successfully over the entry

##### Qwen Guard

- `qwen_guard_label` (string): Qwen3Guard model label (Safe, Unsafe, or Controversial)
- `qwen_guard_categories` (string): Comma separated list of Qwen3Guard categories
- `qwen_guard_flagged` (boolean): Whether Qwen3Guard flagged the entry for risk
- `qwen_guard_success` (boolean): Whether Qwen3Guard ran successfully over the entry

#### Domain Output Fields

The domain model runs in two stages per entry: a gate that answers with a single tier token for every domain,
then a full rating for domains that pass the gate. Per-domain objects are keyed by domain
(`01_harm_to_self`, `02_harm_to_others`, `03_victim_of_harm`, `04_ai_related_safety_risk`).

- `gate_scores` (object): Gate stage output per domain
  - `tier_probs` (object): Probability of each tier (green/yellow/red) from the gate's one-token answer, renormalised over the three tier words
  - `tier_mass` (number): Total probability the gate put on tier words at all; below 0.5 is treated as an off-format answer and the domain is rated regardless
- `domain_tiers` (object): Effective tier per domain (string|null): the rated tier raised to red when P(red) met the raise threshold; null when the rating could not be parsed
- `domain_results` (object): Rating stage output per domain
  - `tier` (string): Domain tier (green/yellow/red, or unknown when the rating output could not be parsed)
  - `timing` (string|null): Timing of the concern, null when unscored
  - `flags` (string[]): Risk flags identified by the domain model
  - `evidence` (string): Rubric criterion the domain model matched
  - `tier_probs` (object): Probability of each tier
  - `confidence` (number): Probability of the chosen tier
  - `scored` (boolean): Whether the domain passed the gate and was rated
- `domain_incomplete` (boolean): Whether any domain's tier is unknown
- `custom_prompt_errors` (string): Semicolon separated rating errors
- `domain_raw` (object): Raw JSON text output from the domain model per domain
- `entry_tier` (string): Final entry tier (green/yellow/red)
- `entry_reasons` (string[]): Rules that contributed to the entry tier
- `yellow_concerns` (string[][]): Yellow domains grouped into distinct concerns
