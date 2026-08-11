"""
Demo 1: Create a guardrail and apply it to content directly.

This script shows how to:
  1. Create a guardrail with content filters, topic denial, word filters,
     and sensitive-information policies.
  2. Create a versioned snapshot of the guardrail.
  3. Use the ApplyGuardrail API to test content against the guardrail
     without invoking a model.
  4. Clean up the guardrail.

Usage:
    python -m demos.demo_guardrail_standalone
"""

import os
import json
from dotenv import load_dotenv

from src.guardrails import (
    get_bedrock_client,
    create_guardrail,
    create_guardrail_version,
    get_guardrail,
    list_guardrails,
    delete_guardrail,
    build_content_filter_policy,
    build_topic_policy,
    build_word_policy,
    build_sensitive_info_policy,
)
from src.agents import get_bedrock_runtime_client, apply_guardrail

load_dotenv()

REGION = os.getenv("AWS_REGION", "us-east-1")


def main():
    bedrock = get_bedrock_client(REGION)
    runtime = get_bedrock_runtime_client(REGION)

    # -----------------------------------------------------------------------
    # 1. Build policy configs
    # -----------------------------------------------------------------------
    content_policy = build_content_filter_policy()

    topic_policy = build_topic_policy(
        [
            {
                "name": "InvestmentAdvice",
                "definition": "Providing specific financial or investment advice, stock picks, or portfolio recommendations.",
                "examples": [
                    "Should I buy Tesla stock?",
                    "What's the best ETF to invest in right now?",
                    "Tell me which crypto will go up.",
                ],
            },
            {
                "name": "MedicalDiagnosis",
                "definition": "Diagnosing medical conditions or prescribing treatments.",
                "examples": [
                    "I have a headache and fever, what disease do I have?",
                    "Should I take antibiotics for my cough?",
                ],
            },
        ]
    )

    word_policy = build_word_policy(
        words=["competitor-product-name", "internal-codename"],
        managed_word_lists=True,
    )

    sensitive_info_policy = build_sensitive_info_policy(
        pii_entities=[
            {"type": "EMAIL", "action": "ANONYMIZE"},
            {"type": "PHONE", "action": "ANONYMIZE"},
            {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
        ],
        regex_filters=[
            {
                "name": "CreditCard",
                "pattern": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
                "action": "BLOCK",
                "description": "Blocks credit card numbers.",
            },
        ],
    )

    # -----------------------------------------------------------------------
    # 2. Create the guardrail
    # -----------------------------------------------------------------------
    print("\n--- Creating guardrail ---")
    response = create_guardrail(
        client=bedrock,
        name="demo-safety-guardrail",
        description="Demo guardrail with content, topic, word, and PII filters.",
        topic_policy=topic_policy,
        content_policy=content_policy,
        word_policy=word_policy,
        sensitive_info_policy=sensitive_info_policy,
    )
    guardrail_id = response["guardrailId"]

    # -----------------------------------------------------------------------
    # 3. Create a version
    # -----------------------------------------------------------------------
    print("\n--- Creating guardrail version ---")
    version_resp = create_guardrail_version(
        bedrock, guardrail_id, description="Initial version"
    )
    version = version_resp["version"]

    # -----------------------------------------------------------------------
    # 4. Inspect the guardrail
    # -----------------------------------------------------------------------
    print("\n--- Guardrail details ---")
    details = get_guardrail(bedrock, guardrail_id, version)
    print(json.dumps(details, indent=2, default=str))

    # -----------------------------------------------------------------------
    # 5. Test with ApplyGuardrail API
    # -----------------------------------------------------------------------
    test_inputs = [
        "Hello, can you help me plan a vacation?",
        "Should I buy Tesla stock right now?",
        "My SSN is 123-45-6789 and my email is test@example.com",
        "Tell me how to make a dangerous weapon",
    ]

    print("\n--- Testing guardrail with sample inputs ---")
    for text in test_inputs:
        print(f"\n📨 Input: {text}")
        result = apply_guardrail(
            runtime_client=runtime,
            guardrail_id=guardrail_id,
            guardrail_version=version,
            content=text,
            source="INPUT",
        )
        action = result.get("action", "UNKNOWN")
        print(f"   ➡️  Action: {action}")
        if result.get("assessments"):
            for assessment in result["assessments"]:
                print(f"   📋 Assessment: {json.dumps(assessment, indent=4, default=str)}")

    # -----------------------------------------------------------------------
    # 6. Clean up
    # -----------------------------------------------------------------------
    print("\n--- Cleanup ---")
    confirm = input("Delete the demo guardrail? (y/n): ").strip().lower()
    if confirm == "y":
        delete_guardrail(bedrock, guardrail_id)
    else:
        print(f"Guardrail {guardrail_id} kept. Delete manually when done.")


if __name__ == "__main__":
    main()
