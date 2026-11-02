# Next Steps: Batch Transcription & LLM Post-Processing Pipeline

## Epic: Pivot to LLM-Based Diarization

### 1. Maintain Raw ASR Integrity
- [ ] Keep the raw ASR output (Faster-Whisper) completely immutable.
- [ ] Ensure that the clean (raw) transcript and the LLM-annotated version are stored and saved separately (critical for future Q&A/RAG workflows).

### 2. Implementation of LLM Post-Processing Step
- [ ] Only execute the LLM step on the **merged** transcript, not chunk-by-chunk blindly, to ensure contextual continuity.
- [ ] Provide strict fallback logic: if the LLM API times out, fails, or returns junk, default gracefully to the plain merged transcript.
- [ ] Ensure the LLM output is structured: include speaker labels, paragraph breaks, and (if available/passed) timestamps.
- [ ] UI Update: Add settings for users to select between a local LM Studio instance and a Sovereign API (BYOK) on a per-job basis.

### 3. Prompt Engineering & Hallucination Prevention
- [ ] Implement a strict system prompt constraint:
  > "The model must not invent speakers. Keep uncertain segments unlabeled. Preserve all factual content verbatim as much as possible."
- [ ] Answer implementation questions during development:
  - *Diarize vs Rewrite*: Should the LLM purely diarize, or lightly clean up for readability (e.g., removing stutters)?
  - *Timestamps*: Will we pass chunk-level timestamps to the LLM, or just raw text?
  - *Speaker Consistency*: How to ensure speaker IDs remain consistent across extremely large transcripts that might need chunking?

## Epic: Batch Transcription
- [ ] Add directory/batch selection to the UI.
- [ ] Implement a batch queue system in `TranscriptionWorker` to process multiple files sequentially without reloading the model.
- [ ] Output raw and diarized results for each file in the batch automatically.

## Epic: Strong UX Flow & INSIGHTS (Post-Processing)

### 1. Three-Step Architecture
- [ ] **Step 1: Whisper** (Acoustic extraction).
- [ ] **Step 2: Dsearch** (Optional, Diarization). "Make the transcript usable."
- [ ] **Step 3: INSIGHTS** (Optional, Post-pass extraction). "Extract answers, claims, evidence, timelines, or debate wins."

### 2. UI / UX Design Choices
- [ ] Implement a **Prompt Dropdown** + memory for the last prompt used (crucial for repeat use).
- [ ] Ensure **Separate output files** (Raw ASR, Dsearch Diarized, INSIGHTS output).
- [ ] Let users select specific INSIGHT types via UI checkboxes or dropdowns:
  - Legal issue spotting
  - Factual claims
  - Contradiction detection
  - "Times I was right"
  - Timestamped evidence

### 3. INSIGHTS Implementation & Schema
- [ ] Enforce a **Strict Schema** for INSIGHTS output to prevent vagueness or hallucinations. Provide outputs in a structured Matrix/Table (CSV, JSON, or Markdown).
- [ ] **Recommended Schema Example**:
  - `timestamp`
  - `claim`
  - `evidence`
  - `result`
  - `confidence`
- [ ] **Architecture Questions to Resolve During Build**:
  - *Data Source*: Should INSIGHTS run on the raw transcript, the Dsearch output, or a combination of both?
  - *Confidence Scores*: Do we want the LLM to output explicit confidence scores for its insights?
  - *Definition of "Right"*: For the "tell me all the times I was right" prompt, how will the system define "right" (factual agreement, later vindication, argumentative success)?
  - *Multi-Select*: Can users run multiple insight types at once, or just one per pass?
  - *Output Formats*: Do we want JSON/CSV for programmatic use, or just human-readable Markdown?
- [ ] **Addition of GGUF Radio Button**
  - *Data Source*: Pressing BYOK allows users to navigate to a shared folder of GGUF Models they have sourced from sources such as huggingface, including Transformer models, llama.cpp, models. 
    - *Data Source*: Discuss and advise on this implementation.  Users are met with bug errors when pressing BYOK and choosing models. 
- [ ] **UI Click Logging**: Introduce UI click logging for debugging. Only pass Last 40 lines of the log to antigravity, no need for passing the entire log file every time, Reduce token utilization. 
    - *Data Source*: Keep a seperate Crash.log 
- [ ] **Upon Download of a Model**: UI should GO, automatically utilizing this model if an audio file is loaded. User can press cancel if they want.  Removes workflow bottleneck. 
	