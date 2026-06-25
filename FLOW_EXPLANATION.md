# CAMPro Commentary Flow

This document explains how the current commentary generation flow works in this folder.

## Purpose

The goal of this setup is simple:

1. Read the probe response from `Probe_response.txt`
2. Pass the available data into the CAMPro commentary engine
3. Generate section-wise commentary using Vertex AI / Gemini
4. Save the final readable report into `commentary_output.txt`

There is no API required in the current setup. The flow is local and file-driven.

## Files Used

The main files involved in the current flow are:

- `Probe_response.txt`
  Input data file. This contains the probe response used as the source for commentary generation.

- `commentry.py`
  Main entrypoint. This is the file you run with:
  `python commentry.py`

- `campro_commentary.py`
  Main commentary engine. It builds prompts, generates report sections, and orchestrates the overall CAM report flow.

- `campro_config.py`
  Shared configuration file. It handles environment setup, Vertex AI configuration, model routing, and shared helper utilities.

- `campro_ews.py`
  Handles EWS generation logic such as financial, legal, credit, and management early warning signals.

- `commentary_output.txt`
  Final generated output file in readable report format.

## High-Level Flow

The execution path is:

1. `python commentry.py`
2. `commentry.py` loads `Probe_response.txt`
3. The input payload is normalized into the structure expected by the commentary engine
4. `run_full_pipeline_campro(...)` is called
5. Each report section is generated one by one
6. Each AI-based section uses `run_model(...)`
7. `run_model(...)` calls Vertex AI / Gemini
8. The final result is rendered into report format
9. Output is written to `commentary_output.txt`

## Step-by-Step Execution

### 1. Entry Point

Execution starts in `commentry.py`.

The main function is:

- `main()`

This function:

- checks that `Probe_response.txt` exists
- reads the file
- converts the input into the expected internal structure
- selects the `public` model route
- calls the full pipeline
- writes the final commentary report to `commentary_output.txt`

### 2. Input Loading and Normalization

`commentry.py` uses:

- `load_probe_payload()`
- `_normalize_probe_payload()`

These functions are responsible for reading the input file and converting it into the format expected by the CAMPro engine.

The code supports:

- direct `data`
- `response.data`
- `result.data`
- the currently available `report.sections` structure inside `Probe_response.txt`

For the current project, this is important because `Probe_response.txt` is not always a raw API payload. In the current folder, it already contains processed report-style data, so normalization rebuilds a usable `data` object for the engine.

### 3. Main Commentary Pipeline

Once the payload is ready, `commentry.py` calls:

- `run_full_pipeline_campro(...)`

This function lives in `campro_commentary.py` and is the main orchestrator of the report.

It generates the report in sections, including:

- Industry Analysis
- Financial Analysis
- SWOT Strengths and Weaknesses
- SWOT Opportunities and Threats
- Management Analysis
- Financial Profile
- Financial Profile Comparison Table
- Credit Rating Summary
- Business Analysis
- Early Warning Signals
- Executive Summary

This function also collects:

- generated section outputs
- generation errors
- overall report status

## Section Generation Logic

Inside `campro_commentary.py`, each section has its own generator function.

Important section functions include:

- `get_industry_analysis(...)`
- `generate_financial_analysis(...)`
- `generate_business_analysis(...)`
- `generate_management_analysis(...)`
- `generate_financial_profile_analysis(...)`
- `generate_credit_rating_summary(...)`
- `generate_executive_summary(...)`

SWOT and EWS sections are also generated through dedicated functions.

Each section function typically does the following:

1. extract relevant data from the payload
2. build a structured prompt
3. call `run_model(...)`
4. receive AI output
5. return the generated section text

## Vertex AI / Gemini Call

The actual LLM call path is controlled through `campro_config.py`.

The key function is:

- `run_model(prompt, model_type, model_name, json_mode=False)`

For the current flow:

- `model_type = "public"`
- `model_name = "gemini-2.5-flash"` by default

When `model_type` is `public`, the prompt is sent to Vertex AI / Gemini.

The code uses:

- `warmup_vertex_auth(...)`
- `generate_text_async(...)`

If the internal `CamPro.vertex_ai` module is unavailable, the code falls back to direct Vertex AI SDK usage.

## Early Warning Signals

The EWS portion is handled through `campro_ews.py`.

The main entrypoint there is:

- `run_unified_ews_campro(...)`

This generates:

- Financial EWS
- Legal EWS
- Management EWS

These outputs are then included in the final report.

## Output Rendering

After the pipeline finishes, `commentry.py` formats the raw section outputs into a readable report using:

- `render_commentary(...)`

This function:

- arranges content into report sections
- converts HTML-like model output into readable text
- formats tables and EWS blocks
- builds the final report layout

The final rendered content is saved to:

- `commentary_output.txt`

## What Happens When You Run the Script

When you run:

```powershell
python commentry.py
```

the following happens:

1. input is read from `Probe_response.txt`
2. the payload is normalized
3. Vertex AI configuration is loaded
4. the CAMPro commentary pipeline starts
5. report sections are generated
6. EWS is generated
7. executive summary is generated last
8. all sections are assembled into a final report
9. `commentary_output.txt` is overwritten with the latest output

## Current Practical Summary

If you only want to use the system, the only command you need is:

```powershell
python commentry.py
```

The practical flow is:

- input: `Probe_response.txt`
- engine: `commentry.py` -> `campro_commentary.py` -> `campro_config.py` / `campro_ews.py`
- AI model: Vertex AI Gemini
- output: `commentary_output.txt`

## Most Important Functions

If someone wants to understand the code quickly, these are the most important functions:

- `main()` in `commentry.py`
- `load_probe_payload()` in `commentry.py`
- `_normalize_probe_payload()` in `commentry.py`
- `render_commentary()` in `commentry.py`
- `run_full_pipeline_campro()` in `campro_commentary.py`
- `run_model()` in `campro_config.py`
- `run_unified_ews_campro()` in `campro_ews.py`

## In One Line

This project reads probe data from `Probe_response.txt`, sends section-wise prompts to Vertex AI through the CAMPro engine, and writes the final detailed commentary report to `commentary_output.txt`.
