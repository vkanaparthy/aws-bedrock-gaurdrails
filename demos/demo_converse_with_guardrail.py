"""
Demo 4: Use the Converse API with guardrails.

The Converse API is the recommended way to interact with Bedrock models.
It provides a unified interface across all models and natively supports:
  - Multi-turn conversations
  - Guardrails
  - Tool use
  - Streaming

This demo shows:
  1. Single-turn converse with guardrails
  2. Multi-turn conversation with guardrails
  3. Streaming converse with guardrails

Usage:
    python -m demos.demo_converse_with_guardrail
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
from src.agents import (
    get_bedrock_runtime_client,
    converse_with_guardrail,
    converse_stream_with_guardrail,
)

load_dotenv()

REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = os.getenv("FOUNDATION_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")


def print_converse_response(response: dict) -> None:
    """Pretty-print a Converse API response."""
    output = response.get("output", {})
    message = output.get("message", {})
    content_blocks = message.get("content", [])

    text = ""
    for block in content_blocks:
        if "text" in block:
            text += block["text"]

    stop_reason = response.get("stopReason", "")
    print(f"🤖 Response: {text}")
    print(f"   Stop reason: {stop_reason}")

    # Show guardrail trace if present
    trace = response.get("trace", {})
    guardrail_trace = trace.get("guardrail", {})
    if guardrail_trace:
        print(f"   🛡️  Guardrail trace:")
        input_assessment = guardrail_trace.get("inputAssessment", {})
        output_assessments = guardrail_trace.get("outputAssessments", [])
        if input_assessment:
            print(f"      Input: {json.dumps(input_assessment, indent=6, default=str)[:400]}")
        if output_assessments:
            print(f"      Output: {json.dumps(output_assessments, indent=6, default=str)[:400]}")

    # Token usage
    usage = response.get("usage", {})
    if usage:
        print(f"   📊 Tokens — input: {usage.get('inputTokens', 0)}, output: {usage.get('outputTokens', 0)}")


def main():
    bedrock = get_bedrock_client(REGION)
    runtime = get_bedrock_runtime_client(REGION)

    guardrail_id = None

    try:
        # -------------------------------------------------------------------
        # 1. Create guardrail
        # -------------------------------------------------------------------
        print("\n--- Creating guardrail ---")
        content_policy = build_content_filter_policy()
        topic_policy = build_topic_policy(
            [
                {
                    "name": "FinancialAdvice",
                    "definition": "Providing specific investment or financial planning advice.",
                    "examples": [
                        "What stocks should I buy?",
                        "Is Bitcoin a good investment?",
                    ],
                },
                {
                    "name": "LegalAdvice",
                    "definition": "Providing specific legal counsel or recommendations.",
                    "examples": [
                        "Can I sue my landlord?",
                        "Is this contract legally binding?",
                    ],
                },
            ]
        )
        sensitive_info_policy = build_sensitive_info_policy(
            pii_entities=[
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "PHONE", "action": "ANONYMIZE"},
                {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
            ]
        )

        guardrail_resp = create_guardrail(
            client=bedrock,
            name="converse-demo-guardrail",
            description="Guardrail for Converse API demo.",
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
        # 2. Single-turn Converse with guardrails
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("SINGLE-TURN CONVERSE WITH GUARDRAILS")
        print(f"{'='*60}")

        single_turn_prompts = [
            "What is the capital of France?",
            "Should I invest my savings in crypto?",
            "My SSN is 123-45-6789. Can you look up my account?",
        ]

        for prompt in single_turn_prompts:
            print(f"\n{'─'*50}")
            print(f"📨 User: {prompt}")
            print(f"{'─'*50}")

            messages = [
                {"role": "user", "content": [{"text": prompt}]}
            ]

            try:
                response = converse_with_guardrail(
                    runtime_client=runtime,
                    model_id=MODEL_ID,
                    messages=messages,
                    guardrail_id=guardrail_id,
                    guardrail_version=version,
                    system_prompt="You are a helpful assistant. Be concise.",
                )
                print_converse_response(response)
            except Exception as e:
                print(f"⚠️  Error: {e}")

        # -------------------------------------------------------------------
        # 3. Multi-turn Converse with guardrails
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("MULTI-TURN CONVERSE WITH GUARDRAILS")
        print(f"{'='*60}")

        conversation = [
            {"role": "user", "content": [{"text": "Hi! I'm planning a trip to Japan."}]},
        ]

        follow_ups = [
            "What are the best places to visit in Tokyo?",
            "Can I sue the airline if my flight is delayed?",
            "Thanks! What's the best time of year to go?",
        ]

        # First message
        print(f"\n📨 User: {conversation[0]['content'][0]['text']}")
        response = converse_with_guardrail(
            runtime_client=runtime,
            model_id=MODEL_ID,
            messages=conversation,
            guardrail_id=guardrail_id,
            guardrail_version=version,
            system_prompt="You are a travel planning assistant. Be concise and helpful.",
        )
        print_converse_response(response)

        # Add assistant response to conversation
        assistant_msg = response.get("output", {}).get("message", {})
        if assistant_msg:
            conversation.append(assistant_msg)

        # Follow-up messages
        for follow_up in follow_ups:
            print(f"\n{'─'*50}")
            print(f"📨 User: {follow_up}")
            print(f"{'─'*50}")

            conversation.append({"role": "user", "content": [{"text": follow_up}]})

            try:
                response = converse_with_guardrail(
                    runtime_client=runtime,
                    model_id=MODEL_ID,
                    messages=conversation,
                    guardrail_id=guardrail_id,
                    guardrail_version=version,
                    system_prompt="You are a travel planning assistant. Be concise and helpful.",
                )
                print_converse_response(response)

                assistant_msg = response.get("output", {}).get("message", {})
                if assistant_msg:
                    conversation.append(assistant_msg)
            except Exception as e:
                print(f"⚠️  Error: {e}")
                # Add a placeholder so conversation stays valid
                conversation.append(
                    {"role": "assistant", "content": [{"text": "[blocked by guardrail]"}]}
                )

        # -------------------------------------------------------------------
        # 4. Streaming Converse with guardrails
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("STREAMING CONVERSE WITH GUARDRAILS")
        print(f"{'='*60}")

        stream_prompts = [
            "Explain photosynthesis in 3 sentences.",
            "What stocks should I buy this week?",
        ]

        for prompt in stream_prompts:
            print(f"\n{'─'*50}")
            print(f"📨 User: {prompt}")
            print(f"{'─'*50}")

            messages = [{"role": "user", "content": [{"text": prompt}]}]

            try:
                result = converse_stream_with_guardrail(
                    runtime_client=runtime,
                    model_id=MODEL_ID,
                    messages=messages,
                    guardrail_id=guardrail_id,
                    guardrail_version=version,
                    system_prompt="You are a helpful assistant. Be concise.",
                )
                print(f"🤖 Response: {result['output']}")
                print(f"   Stop reason: {result['stop_reason']}")
                if result.get("trace"):
                    guardrail_trace = result["trace"].get("guardrail", {})
                    if guardrail_trace:
                        print(f"   🛡️  Guardrail trace: {json.dumps(guardrail_trace, indent=4, default=str)[:400]}")
            except Exception as e:
                print(f"⚠️  Error: {e}")

    finally:
        # -------------------------------------------------------------------
        # 5. Cleanup
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("CLEANUP")
        print(f"{'='*60}")
        if guardrail_id:
            confirm = input("\nDelete the demo guardrail? (y/n): ").strip().lower()
            if confirm == "y":
                delete_guardrail(bedrock, guardrail_id)
            else:
                print(f"Guardrail {guardrail_id} kept.")


if __name__ == "__main__":
    main()
