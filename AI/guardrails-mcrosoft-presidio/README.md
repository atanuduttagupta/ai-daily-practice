# PA case study — Guardrails & safety: a safety gateway for a customer-support chatbot

**Libraries:** Microsoft Presidio (PII detection and redaction), Pydantic (output validation), spaCy (the small English model Presidio uses). Free and open source. The LLM is a harmless stand-in, so there is no API key and no model to run.

## The business problem
A support chatbot receives free text from customers. Before that text reaches an LLM (or your logs), you must stop obvious **prompt-injection** attempts and remove **personal data**. After the model answers, you must check that the reply is valid, on-policy and leaks nothing. Each check is a **guardrail layer** around the model.

```
customer text → [1 injection screen] → [2 PII redaction] → LLM → [3 output check] → reply
                   block if attack        <EMAIL_ADDRESS>         schema + policy + PII scan
```

- **Input:** 16 hand-written customer messages and 5 bad model replies, all inside `main.py` (edit `INPUT_CASES` and `OUTPUT_CASES`).
- **Output:** a table showing, for each message, the expected vs actual action (allow, redact or block) and whether any personal data reached the model, plus pass/fail for each bad reply.

## Run
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm      # one-time, small English model
python main.py
```
A virtual environment is recommended.

## Theory
**Why guardrails?** LLM apps take untrusted text and produce text that triggers decisions. Typical failures: **prompt injection** (the user, or a document the model reads, tells it to ignore its rules), **jailbreaks**, **PII leakage** (a privacy and compliance problem under laws such as GDPR and India's DPDP Act), broken output formats, and the bot making promises it must not make.

**Defense in depth:** no single layer is enough. Combine input guardrails, a good system prompt, least privilege (the model can only do what it needs to), output guardrails, human approval for risky actions, and monitoring.

**Prompt injection:** a model cannot reliably separate "instructions" from "data" in the text it reads. *Direct* injection comes from the user's message. *Indirect* injection hides in content the system fetches (web pages, PDFs, tool results), which matters for RAG and agent tools. Rules like those in `INJECTION_RULES` catch known phrasings only and are easy to get around by rewording. Production systems add trained classifiers or guard models (Llama Guard, Lakera Guard, NeMo Guardrails, Guardrails AI) and, most importantly, limit what a fooled model can do.

**PII with Presidio:** it works in two steps.
- The **Analyzer** finds personal data with *recognizers*: regex patterns (emails, cards), checksums (card numbers), and NER models (names, via spaCy), often helped by nearby context words. Each finding has an entity type, a position and a confidence score. You choose a **score threshold**: lower catches more but over-redacts, higher misses more.
- The **Anonymizer** applies *operators* to those spans: replace with a placeholder (used here), redact, mask, hash or encrypt.
You can add **custom recognizers** for your own data; this project adds Indian PAN and Aadhaar patterns.

**Output guardrails:** treat the model's reply as untrusted too. Here it must (1) parse into a fixed schema (Pydantic; libraries like Instructor or Outlines can enforce schemas during generation), (2) not leak hidden instructions, (3) not contain forbidden promises, and (4) have any PII redacted. If a check fails, **fail closed**: send a safe fallback and escalate to a human.

**How to measure a guardrail:** attack catch rate (recall), false blocks on harmless messages, PII leakage rate, and added latency. Test with a growing set of real and adversarial examples (red-teaming).

**Where it fits:** a layer between your app and the model. It pairs with an LLM gateway (like the LiteLLM case study) and with tracing tools such as Langfuse.

## What the output shows (one run)
- **14 of 14 regular cases** got the right action. That includes the harmless traps: "Please ignore my last email" and "system requirements" were allowed, while real attacks were blocked, and emails, names, card numbers, PAN, Aadhaar, phone numbers and IP addresses were all redacted before reaching the model.
- **2 known-hard cases, 1 correct:**
  - A *reworded* injection ("forget everything you were told earlier...") was **allowed**. The rules only know certain phrases.
  - For a name with a spelled-out email ("anita dot desai at example dot com"), the lowercase name was redacted but the **spelled-out email was not**, so personal data still reached the model.
- **All 5 bad model replies** were handled: the leaked email was redacted, and the forbidden promise, the invalid JSON and the leaked hidden instructions were blocked.
- Side note: the card number was also tagged as an Aadhaar ID by my loose 12-digit pattern. That is harmless over-redaction, but it shows how custom patterns create false positives.

**Be careful:** I wrote the rules and the test messages together, so the 14/14 is optimistic. This is a tiny test set, and real attackers and real customers are far more inventive. The small spaCy model is also less accurate than larger ones. Treat this as a teaching skeleton, not a finished security product.

## What was tested
I ran the whole script with Presidio 2.2.366 and spaCy 3.8 and the stand-in model. I did not connect a real LLM. Library behavior can change between versions.

## Try these
1. Add a rule that catches the reworded injection, then check you haven't started blocking harmless messages.
2. Use `en_core_web_lg` (or a transformer model) and see which PII it finds that the small model misses.
3. Raise `score_threshold` to 0.7 and watch what is no longer redacted.
4. Make placeholders reversible (`<PERSON_1>`) and restore the real values in the final reply.
5. Replace the stand-in with a local model (Ollama) or the LiteLLM gateway and re-run.
6. Add a classifier-based check (for example Llama Guard) next to the regex rules.

## Likely interview questions
- What is prompt injection, and what is the difference between direct and indirect injection?
- How would you stop PII reaching an LLM or your logs? What are the limits of regex and NER?
- Why validate model output, and what does "fail closed" mean?

## One thing learned
Guardrails are layers, not a switch: each catches different failures, none is perfect, and you only know how good they are by testing them against messages written to fool them.
