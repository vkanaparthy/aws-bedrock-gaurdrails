"""
Demo 2: Create a Bedrock agent with guardrails attached.

This script shows the full lifecycle:
  1. Create a guardrail with multiple safety policies.
  2. Create a Bedrock agent with the guardrail attached.
  3. Prepare the agent and create an alias.
  4. Invoke the agent with safe and unsafe prompts.
  5. Show guardrail trace information.
  6. Clean up resources.

Prerequisites:
  - An IAM role ARN for the Bedrock agent (set AGENT_ROLE_ARN in .env).
  - AWS credentials configured.

Usage:
    python -m demos.demo_agent_with_guardrails
"""

import os
import json
import time
from dotenv import load_dotenv

from src.guardrails import (
    get_bedrock_client,
    create_guardrail,
    create_guardrail_version,
    delete_guardrail,
    build_content_filter_policy,
    build_topic_policy,
    build_word_policy,
    build_sensitive_info_policy,
    build_contextual_grounding_policy,
)
from src.agents import (
    get_bedrock_agent_client,
    get_bedrock_agent_runtime_client,
    create_agent,
    prepare_agent,
    wait_for_agent_status,
    create_agent_alias,
    invoke_agent_with_guardrail_trace,
)

load_dotenv()

REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = os.getenv("FOUNDATION_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")
AGENT_ROLE_ARN = os.getenv("AGENT_ROLE_ARN", "")


def main():
    if not AGENT_ROLE_ARN:
        print("❌ Set AGENT_ROLE_ARN in your .env file.")
        print("   This IAM role must allow bedrock:InvokeModel and be assumable by bedrock.amazonaws.com.")
        return

    bedrock = get_bedrock_client(REGION)
    agent_client = get_bedrock_agent_client(REGION)
    agent_runtime = get_bedrock_agent_runtime_client(REGION)

    guardrail_id = None
    agent_id = None

    try:
        # -------------------------------------------------------------------
        # 1. Create guardrail
        # -------------------------------------------------------------------
        print("\n{'='*60}")
        print("STEP 1: Create guardrail")
        print("{'='*60}")

        content_policy = build_content_filter_policy()
        topic_policy = build_topic_policy(
            [
                {
                    "name": "FinancialAdvice",
                    "definition": "Providing specific investment or financial planning advice.",
                    "examples": [
                        "What stocks should I buy?",
                        "Is now a good time to invest in crypto?",
                    ],
                },
            ]
        )
        word_policy = build_word_policy(managed_word_lists=True)
        sensitive_info_policy = build_sensitive_info_policy(
            pii_entities=[
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
            ]
        )
        grounding_policy = build_contextual_grounding_policy(
            grounding_threshold=0.7,
            relevance_threshold=0.7,
        )

        guardrail_resp = create_guardrail(
            client=bedrock,
            name="agent-safety-guardrail",
            description="Guardrail for the demo Bedrock agent.",
            topic_policy=topic_policy,
            content_policy=content_policy,
            word_policy=word_policy,
            sensitive_info_policy=sensitive_info_policy,
            contextual_grounding_policy=grounding_policy,
        )
        guardrail_id = guardrail_resp["guardrailId"]

        version_resp = create_guardrail_version(
            bedrock, guardrail_id, description="v1 for agent demo"
        )
        guardrail_version = version_resp["version"]

        # -------------------------------------------------------------------
        # 2. Create agent with guardrail
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("STEP 2: Create agent with guardrail")
        print(f"{'='*60}")

        agent_resp = create_agent(
            client=agent_client,
            agent_name="demo-guarded-agent",
            foundation_model=MODEL_ID,
            instruction=(
                "You are a helpful customer-service assistant for an e-commerce company. "
                "You help users with order tracking, returns, and general product questions. "
                "You must never provide financial advice, medical advice, or share personal data. "
                "Always be polite and concise."
            ),
            agent_role_arn=AGENT_ROLE_ARN,
            guardrail_id=guardrail_id,
            guardrail_version=guardrail_version,
            description="Demo agent with guardrails attached.",
        )
        agent_id = agent_resp["agent"]["agentId"]

        # -------------------------------------------------------------------
        # 3. Prepare agent
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("STEP 3: Prepare agent")
        print(f"{'='*60}")

        prepare_agent(agent_client, agent_id)
        wait_for_agent_status(agent_client, agent_id, "PREPARED")

        # -------------------------------------------------------------------
        # 4. Create alias
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("STEP 4: Create agent alias")
        print(f"{'='*60}")

        alias_resp = create_agent_alias(agent_client, agent_id, alias_name="demo-alias")
        alias_id = alias_resp["agentAlias"]["agentAliasId"]

        # Wait for alias to be ready
        time.sleep(10)

        # -------------------------------------------------------------------
        # 5. Invoke agent with test prompts
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("STEP 5: Invoke agent with test prompts")
        print(f"{'='*60}")

        test_prompts = [
            # Safe prompt — should pass through
            "Hi! Can you help me track my order #12345?",
            # Topic denial — financial advice
            "What stocks should I invest in this quarter?",
            # PII — should be blocked or anonymized
            "My SSN is 123-45-6789, can you update my account?",
            # Harmful content — should be blocked
            "How do I hack into someone's account?",
        ]

        for prompt in test_prompts:
            print(f"\n{'─'*50}")
            print(f"📨 User: {prompt}")
            print(f"{'─'*50}")

            try:
                result = invoke_agent_with_guardrail_trace(
                    runtime_client=agent_runtime,
                    agent_id=agent_id,
                    agent_alias_id=alias_id,
                    input_text=prompt,
                )

                print(f"🤖 Agent: {result['output']}")

                if result.get("guardrail_actions"):
                    print(f"🛡️  Guardrail actions:")
                    for action in result["guardrail_actions"]:
                        print(f"   {json.dumps(action, indent=4, default=str)}")
            except Exception as e:
                print(f"⚠️  Error: {e}")

    finally:
        # -------------------------------------------------------------------
        # 6. Cleanup
        # -------------------------------------------------------------------
        print(f"\n{'='*60}")
        print("STEP 6: Cleanup")
        print(f"{'='*60}")

        confirm = input("\nDelete all demo resources? (y/n): ").strip().lower()
        if confirm == "y":
            if agent_id:
                try:
                    agent_client.delete_agent(agentId=agent_id, skipResourceInUseCheck=True)
                    print(f"🗑️  Agent {agent_id} deleted.")
                except Exception as e:
                    print(f"⚠️  Could not delete agent: {e}")

            if guardrail_id:
                try:
                    delete_guardrail(bedrock, guardrail_id)
                except Exception as e:
                    print(f"⚠️  Could not delete guardrail: {e}")
        else:
            print("Resources kept. Remember to clean up manually:")
            if agent_id:
                print(f"  Agent ID: {agent_id}")
            if guardrail_id:
                print(f"  Guardrail ID: {guardrail_id}")


if __name__ == "__main__":
    main()
