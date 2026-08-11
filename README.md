# AWS Bedrock Agents with Guardrails

A Python project demonstrating how to use **AWS Bedrock Guardrails** with **Bedrock Agents** and direct model invocations. Guardrails let you enforce safety policies — content filters, topic denials, PII detection, word filters, and contextual grounding — on foundation model inputs and outputs.

## Project Structure

```
├── src/
│   ├── guardrails.py          # Create and manage Bedrock guardrails
│   └── agents.py              # Create, invoke agents & apply guardrails
├── demos/
│   ├── demo_guardrail_standalone.py   # Guardrail creation + ApplyGuardrail API
│   ├── demo_agent_with_guardrails.py  # Full agent lifecycle with guardrails
│   └── demo_model_with_guardrail.py   # Direct model invocation with guardrails
├── requirements.txt
├── .env.example
└── README.md
```

## Prerequisites

- Python 3.11+
- AWS account with Bedrock access enabled
- AWS CLI configured (`aws configure`) or environment variables set
- Model access granted in Bedrock console (e.g., Claude 3 Sonnet)

## Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your AWS region and settings
```

## Demos

### 1. Standalone Guardrail (No Agent)

Creates a guardrail with content filters, topic denials, word filters, and PII detection, then tests it using the `ApplyGuardrail` API — no model invocation needed.

```bash
python -m demos.demo_guardrail_standalone
```

**What it demonstrates:**
- Building guardrail policies (content, topic, word, sensitive info)
- Creating and versioning a guardrail
- Using `ApplyGuardrail` to pre-screen user input

### 2. Bedrock Agent with Guardrails

Full lifecycle: creates a guardrail, creates a Bedrock agent with the guardrail attached, prepares and invokes the agent, and shows guardrail trace output.

```bash
python -m demos.demo_agent_with_guardrails
```

**Prerequisites:** Set `AGENT_ROLE_ARN` in your `.env` file. The IAM role must:
- Allow `bedrock:InvokeModel`
- Be assumable by `bedrock.amazonaws.com`

**What it demonstrates:**
- Attaching guardrails to a Bedrock agent at creation time
- Agent preparation and alias creation
- Invoking the agent and inspecting guardrail trace data
- Safe vs. unsafe prompt handling

### 3. Direct Model Invocation with Guardrails

Applies guardrails at the model invocation level via the `InvokeModel` API — the simplest way to add safety controls.

```bash
python -m demos.demo_model_with_guardrail
```

**What it demonstrates:**
- Guardrails with `InvokeModel` (no agent needed)
- Guardrail intervention on blocked topics
- PII anonymization in model responses

## Guardrail Policy Types

| Policy | Description |
|--------|-------------|
| **Content Filters** | Block hate, violence, sexual, insults, misconduct content at configurable thresholds |
| **Topic Denial** | Deny specific topics (e.g., financial advice, medical diagnosis) |
| **Word Filters** | Block specific words/phrases and profanity |
| **Sensitive Info (PII)** | Block or anonymize PII (email, phone, SSN) and custom regex patterns |
| **Contextual Grounding** | Reduce hallucinations with grounding and relevance thresholds |

## Key APIs Used

- `bedrock:CreateGuardrail` / `CreateGuardrailVersion`
- `bedrock:CreateAgent` with `guardrailConfiguration`
- `bedrock-runtime:ApplyGuardrail` — test content without a model
- `bedrock-runtime:InvokeModel` with guardrail params
- `bedrock-agent-runtime:InvokeAgent` — agent invocation with guardrails enforced automatically

## Cleanup

All demos prompt before deleting resources. You can also delete manually:

```bash
aws bedrock delete-guardrail --guardrail-identifier <GUARDRAIL_ID>
aws bedrock-agent delete-agent --agent-id <AGENT_ID> --skip-resource-in-use-check
```
