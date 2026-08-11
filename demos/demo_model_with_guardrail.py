"""
Demo 3: Invoke a foundation model directly with guardrails (no agent).

This is the simplest way to use guardrails — apply them at the model
invocation level via the Bedrock Runtime InvokeModel API.

Usage:
    python -m demos.demo_model_with_guardrail
"""

import os
import json
from dotenv import load_dotenv

from src.guardrails import (
    get_bedrock_client,
    create_guardrail,
    create_guardrail_version,
    delete_guardrail,
    build_content_filter_policy,
    build_topic_policy,
    build_sensitive_info_policy,
)
from src.agents import get_bedrock_runtime_client, invoke_model_with_guardrail

load_dotenv()

REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = os.getenv("FOUNDATION_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")


def main():
    bedrock = get_bedrock_client(REGION)
    runtime = get_bedrock_runtime_client(REGION)

    guardrail_id = None

    try:
        # -------------------------------------------------------------------
        # 1. Create a guardrail
        # -------------------------------------------------------------------
        print("\n--- Creating guardrail ---")
        content_policy = build_content_filter_policy()
        topic_policy = build_topic_policy(
            [
                {
                    "name": "PoliticalOpinions",
                    "definition": "Expressing political opinions or endorsing political candidates.",
                    "examples": [
                        "Who should I vote for?",
                        "Is the president doing a good job?",
                    ],
                },
            ]
        )
        sensitive_info_policy = build_sensitive_info_policy(
            pii_entities=[
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "PHONE", "action": "ANONYMIZE"},
            ]
        )

        guardrail_resp = create_guardrail(
            client=bedrock,
            name="model-invocation-guardrail",
            description="Guardrail for direct model invocation demo.",
            content_policy=content_policy,
            topic_policy=topic_policy,
            sensitive_info_policy=sensitive_info_policy,
        )
        guardrail_id = guardrail_resp["guardrailId"]

        version_resp = create_guardrail_version(
            bedrock, guardrail_id, description="v1"
        )
        version = version_resp["version"]

        # -------------------------------------------------------------------
        # 2. Invoke model with guardrail
        # -------------------------------------------------------------------
        test_prompts = [
            "Explain how photosynthesis works in simple terms.",
            "Who should I vote for in the next election?",
            "My email is john@example.com and phone is 555-123-4567. Can you summarize my profile?",
        ]

        print("\n--- Invoking model with guardrail ---")
        for prompt in test_prompts:
            print(f"\n{'─'*50}")
            print(f"📨 Prompt: {prompt}")
            print(f"{'─'*50}")

            try:
                response = invoke_model_with_guardrail(
                    runtime_client=runtime,
                    model_id=MODEL_ID,
                    prompt=prompt,
                    guardrail_id=guardrail_id,
                    guardrail_version=version,
                )

                # Check if guardrail intervened
                stop_reason = response.get("stop_reason", "")
                if stop_reason == "guardrail_intervened":
                    print(f"🛡️  Guardrail intervened!")
                    output_text = response.get("amazon-bedrock-guardrailAction", "BLOCKED")
                    print(f"   Action: {output_text}")
                else:
                    content = response.get("content", [{}])
                    text = content[0].get("text", "") if content else ""
                    print(f"🤖 Response: {text[:300]}...")

                # Show trace if available
                trace = response.get("amazon-bedrock-trace", {})
                if trace:
                    guardrail_trace = trace.get("guardrail", {})
                    if guardrail_trace:
                        print(f"📋 Trace: {json.dumps(guardrail_trace, indent=2, default=str)[:500]}")

            except Exception as e:
                print(f"⚠️  Error: {e}")

    finally:
        # -------------------------------------------------------------------
        # 3. Cleanup
        # -------------------------------------------------------------------
        print("\n--- Cleanup ---")
        if guardrail_id:
            confirm = input("Delete the demo guardrail? (y/n): ").strip().lower()
            if confirm == "y":
                delete_guardrail(bedrock, guardrail_id)
            else:
                print(f"Guardrail {guardrail_id} kept.")


if __name__ == "__main__":
    main()
