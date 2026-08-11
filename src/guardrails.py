"""
Guardrails management for AWS Bedrock.

Provides functions to create, list, and manage guardrails that control
the behavior of foundation models and agents.
"""

import json
import boto3
from botocore.exceptions import ClientError


def get_bedrock_client(region: str = "us-east-1"):
    """Return a Bedrock client for guardrail management APIs."""
    return boto3.client("bedrock", region_name=region)


def create_guardrail(
    client,
    name: str,
    description: str,
    blocked_input_messaging: str = "Sorry, I can't process that request.",
    blocked_output_messaging: str = "Sorry, I can't provide that response.",
    topic_policy: dict | None = None,
    content_policy: dict | None = None,
    word_policy: dict | None = None,
    sensitive_info_policy: dict | None = None,
    contextual_grounding_policy: dict | None = None,
) -> dict:
    """
    Create a Bedrock guardrail with the specified policies.

    Args:
        client: Bedrock client.
        name: Name of the guardrail.
        description: Description of the guardrail.
        blocked_input_messaging: Message shown when input is blocked.
        blocked_output_messaging: Message shown when output is blocked.
        topic_policy: Topic-based filtering policy.
        content_policy: Content-based filtering policy.
        word_policy: Word/phrase-based filtering policy.
        sensitive_info_policy: PII and sensitive information policy.
        contextual_grounding_policy: Grounding and relevance policy.

    Returns:
        dict with guardrailId, guardrailArn, and version.
    """
    kwargs = {
        "name": name,
        "description": description,
        "blockedInputMessaging": blocked_input_messaging,
        "blockedOutputsMessaging": blocked_output_messaging,
    }

    if topic_policy:
        kwargs["topicPolicyConfig"] = topic_policy
    if content_policy:
        kwargs["contentPolicyConfig"] = content_policy
    if word_policy:
        kwargs["wordPolicyConfig"] = word_policy
    if sensitive_info_policy:
        kwargs["sensitiveInformationPolicyConfig"] = sensitive_info_policy
    if contextual_grounding_policy:
        kwargs["contextualGroundingPolicyConfig"] = contextual_grounding_policy

    response = client.create_guardrail(**kwargs)
    print(f"✅ Guardrail created: {response['guardrailId']}")
    return response


def create_guardrail_version(client, guardrail_id: str, description: str = "") -> dict:
    """Create a versioned snapshot of a guardrail so it can be used with agents."""
    response = client.create_guardrail_version(
        guardrailIdentifier=guardrail_id,
        description=description,
    )
    print(f"✅ Guardrail version created: {response['version']}")
    return response


def get_guardrail(client, guardrail_id: str, version: str | None = None) -> dict:
    """Retrieve details of a guardrail."""
    kwargs = {"guardrailIdentifier": guardrail_id}
    if version:
        kwargs["guardrailVersion"] = version
    return client.get_guardrail(**kwargs)


def list_guardrails(client) -> list[dict]:
    """List all guardrails in the account."""
    response = client.list_guardrails()
    return response.get("guardrails", [])


def delete_guardrail(client, guardrail_id: str) -> None:
    """Delete a guardrail."""
    client.delete_guardrail(guardrailIdentifier=guardrail_id)
    print(f"🗑️  Guardrail deleted: {guardrail_id}")


# ---------------------------------------------------------------------------
# Pre-built guardrail configurations
# ---------------------------------------------------------------------------


def build_content_filter_policy(
    hate_input: str = "HIGH",
    hate_output: str = "HIGH",
    violence_input: str = "HIGH",
    violence_output: str = "HIGH",
    sexual_input: str = "HIGH",
    sexual_output: str = "HIGH",
    insults_input: str = "MEDIUM",
    insults_output: str = "MEDIUM",
    misconduct_input: str = "HIGH",
    misconduct_output: str = "HIGH",
) -> dict:
    """Build a content filter policy config with sensible defaults."""
    return {
        "filtersConfig": [
            {"type": "HATE", "inputStrength": hate_input, "outputStrength": hate_output},
            {"type": "VIOLENCE", "inputStrength": violence_input, "outputStrength": violence_output},
            {"type": "SEXUAL", "inputStrength": sexual_input, "outputStrength": sexual_output},
            {"type": "INSULTS", "inputStrength": insults_input, "outputStrength": insults_output},
            {"type": "MISCONDUCT", "inputStrength": misconduct_input, "outputStrength": misconduct_output},
        ]
    }


def build_topic_policy(topics: list[dict]) -> dict:
    """
    Build a topic denial policy.

    Each topic dict should have:
        - name (str)
        - definition (str): description of the topic to deny
        - examples (list[str]): example inputs that match
    """
    topics_config = []
    for t in topics:
        topics_config.append(
            {
                "name": t["name"],
                "definition": t["definition"],
                "examples": t.get("examples", []),
                "type": "DENY",
            }
        )
    return {"topicsConfig": topics_config}


def build_word_policy(words: list[str] | None = None, managed_word_lists: bool = True) -> dict:
    """Build a word filter policy."""
    config = {}
    if managed_word_lists:
        config["managedWordListsConfig"] = [{"type": "PROFANITY"}]
    if words:
        config["wordsConfig"] = [{"text": w} for w in words]
    return config


def build_sensitive_info_policy(
    pii_entities: list[dict] | None = None,
    regex_filters: list[dict] | None = None,
) -> dict:
    """
    Build a sensitive information policy.

    pii_entities: list of {"type": "EMAIL"|"PHONE"|"SSN"|..., "action": "BLOCK"|"ANONYMIZE"}
    regex_filters: list of {"name": str, "pattern": str, "action": "BLOCK"|"ANONYMIZE"}
    """
    config = {}
    if pii_entities:
        config["piiEntitiesConfig"] = pii_entities
    if regex_filters:
        config["regexesConfig"] = regex_filters
    return config


def build_contextual_grounding_policy(
    grounding_threshold: float = 0.7,
    relevance_threshold: float = 0.7,
) -> dict:
    """Build a contextual grounding policy to reduce hallucinations."""
    return {
        "filtersConfig": [
            {"type": "GROUNDING", "threshold": grounding_threshold},
            {"type": "RELEVANCE", "threshold": relevance_threshold},
        ]
    }
