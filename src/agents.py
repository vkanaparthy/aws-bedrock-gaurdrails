"""
Bedrock Agent management and invocation with guardrail support.

Provides functions to create agents, attach guardrails, and invoke agents
with guardrail enforcement.
"""

import json
import time
import uuid

import boto3
from botocore.exceptions import ClientError


def get_bedrock_agent_client(region: str = "us-east-1"):
    """Return a Bedrock Agent client (for creating/managing agents)."""
    return boto3.client("bedrock-agent", region_name=region)


def get_bedrock_agent_runtime_client(region: str = "us-east-1"):
    """Return a Bedrock Agent Runtime client (for invoking agents)."""
    return boto3.client("bedrock-agent-runtime", region_name=region)


def create_agent(
    client,
    agent_name: str,
    foundation_model: str,
    instruction: str,
    agent_role_arn: str,
    guardrail_id: str | None = None,
    guardrail_version: str | None = None,
    idle_session_ttl: int = 600,
    description: str = "",
) -> dict:
    """
    Create a Bedrock agent optionally linked to a guardrail.

    Args:
        client: bedrock-agent client.
        agent_name: Human-readable name.
        foundation_model: Model ID (e.g. anthropic.claude-3-sonnet-20240229-v1:0).
        instruction: System prompt / instruction for the agent.
        agent_role_arn: IAM role ARN the agent assumes.
        guardrail_id: Optional guardrail to attach.
        guardrail_version: Version of the guardrail (use numbered version, not DRAFT).
        idle_session_ttl: Session timeout in seconds.
        description: Agent description.

    Returns:
        CreateAgent response dict.
    """
    kwargs = {
        "agentName": agent_name,
        "foundationModel": foundation_model,
        "instruction": instruction,
        "agentResourceRoleArn": agent_role_arn,
        "idleSessionTTLInSeconds": idle_session_ttl,
    }
    if description:
        kwargs["description"] = description

    if guardrail_id and guardrail_version:
        kwargs["guardrailConfiguration"] = {
            "guardrailIdentifier": guardrail_id,
            "guardrailVersion": guardrail_version,
        }

    response = client.create_agent(**kwargs)
    agent = response["agent"]
    print(f"✅ Agent created: {agent['agentId']} ({agent['agentName']})")
    return response


def prepare_agent(client, agent_id: str) -> dict:
    """Prepare (build) the agent so it can be invoked."""
    response = client.prepare_agent(agentId=agent_id)
    print(f"⏳ Preparing agent {agent_id}...")
    return response


def wait_for_agent_status(client, agent_id: str, target_status: str = "PREPARED", timeout: int = 120) -> dict:
    """Poll until the agent reaches the target status."""
    start = time.time()
    while time.time() - start < timeout:
        response = client.get_agent(agentId=agent_id)
        current = response["agent"]["agentStatus"]
        if current == target_status:
            print(f"✅ Agent {agent_id} is {target_status}")
            return response
        if current in ("FAILED", "DELETING"):
            raise RuntimeError(f"Agent reached terminal status: {current}")
        time.sleep(5)
    raise TimeoutError(f"Agent {agent_id} did not reach {target_status} within {timeout}s")


def create_agent_alias(client, agent_id: str, alias_name: str = "live") -> dict:
    """Create an alias for the agent (required to invoke it)."""
    response = client.create_agent_alias(
        agentId=agent_id,
        agentAliasName=alias_name,
    )
    alias_id = response["agentAlias"]["agentAliasId"]
    print(f"✅ Agent alias created: {alias_id} ({alias_name})")
    return response


def update_agent_guardrail(
    client,
    agent_id: str,
    guardrail_id: str,
    guardrail_version: str,
) -> dict:
    """
    Update an existing agent to attach or change its guardrail.

    Fetches the current agent config and merges in the new guardrail.
    """
    agent_info = client.get_agent(agentId=agent_id)["agent"]

    response = client.update_agent(
        agentId=agent_id,
        agentName=agent_info["agentName"],
        agentResourceRoleArn=agent_info["agentResourceRoleArn"],
        foundationModel=agent_info["foundationModel"],
        instruction=agent_info.get("instruction", ""),
        guardrailConfiguration={
            "guardrailIdentifier": guardrail_id,
            "guardrailVersion": guardrail_version,
        },
    )
    print(f"✅ Agent {agent_id} updated with guardrail {guardrail_id} v{guardrail_version}")
    return response


# ---------------------------------------------------------------------------
# Agent invocation
# ---------------------------------------------------------------------------


def invoke_agent(
    runtime_client,
    agent_id: str,
    agent_alias_id: str,
    input_text: str,
    session_id: str | None = None,
    enable_trace: bool = False,
) -> dict:
    """
    Invoke a Bedrock agent and return the full response.

    The guardrail attached to the agent is automatically enforced.

    Args:
        runtime_client: bedrock-agent-runtime client.
        agent_id: The agent ID.
        agent_alias_id: The agent alias ID.
        input_text: User's input message.
        session_id: Optional session ID for multi-turn conversations.
        enable_trace: Whether to include trace information.

    Returns:
        dict with 'output' (str) and 'trace' (list) keys.
    """
    if not session_id:
        session_id = str(uuid.uuid4())

    response = runtime_client.invoke_agent(
        agentId=agent_id,
        agentAliasId=agent_alias_id,
        sessionId=session_id,
        inputText=input_text,
        enableTrace=enable_trace,
    )

    result = {"output": "", "trace": [], "session_id": session_id}
    event_stream = response.get("completion", [])

    for event in event_stream:
        if "chunk" in event:
            chunk = event["chunk"]
            result["output"] += chunk.get("bytes", b"").decode("utf-8")
        if "trace" in event and enable_trace:
            result["trace"].append(event["trace"])

    return result


def invoke_agent_with_guardrail_trace(
    runtime_client,
    agent_id: str,
    agent_alias_id: str,
    input_text: str,
    session_id: str | None = None,
) -> dict:
    """
    Invoke agent with tracing enabled and extract guardrail trace info.

    Returns the output and any guardrail actions that were triggered.
    """
    result = invoke_agent(
        runtime_client,
        agent_id,
        agent_alias_id,
        input_text,
        session_id=session_id,
        enable_trace=True,
    )

    guardrail_actions = []
    for trace_entry in result.get("trace", []):
        trace_data = trace_entry.get("trace", {})
        guardrail_trace = trace_data.get("guardrailTrace", {})
        if guardrail_trace:
            guardrail_actions.append(guardrail_trace)

    result["guardrail_actions"] = guardrail_actions
    return result


# ---------------------------------------------------------------------------
# Inline guardrail invocation (model-level, without agents)
# ---------------------------------------------------------------------------


def get_bedrock_runtime_client(region: str = "us-east-1"):
    """Return a Bedrock Runtime client for direct model invocation."""
    return boto3.client("bedrock-runtime", region_name=region)


def invoke_model_with_guardrail(
    runtime_client,
    model_id: str,
    prompt: str,
    guardrail_id: str,
    guardrail_version: str,
    max_tokens: int = 512,
) -> dict:
    """
    Invoke a foundation model directly with a guardrail applied.

    This demonstrates using guardrails without agents — useful for
    simpler use cases or testing guardrail behavior.
    """
    body = json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    )

    response = runtime_client.invoke_model(
        modelId=model_id,
        body=body,
        guardrailIdentifier=guardrail_id,
        guardrailVersion=guardrail_version,
        trace="ENABLED",
    )

    response_body = json.loads(response["body"].read())
    return response_body


# ---------------------------------------------------------------------------
# Converse API with guardrails
# ---------------------------------------------------------------------------


def converse_with_guardrail(
    runtime_client,
    model_id: str,
    messages: list[dict],
    guardrail_id: str,
    guardrail_version: str,
    system_prompt: str | None = None,
    max_tokens: int = 512,
) -> dict:
    """
    Use the Converse API with a guardrail applied.

    The Converse API provides a unified interface across models and natively
    supports multi-turn conversations, tool use, and guardrails.

    Args:
        runtime_client: bedrock-runtime client.
        model_id: Foundation model ID.
        messages: Conversation messages in Converse format:
            [{"role": "user", "content": [{"text": "..."}]}, ...]
        guardrail_id: The guardrail ID.
        guardrail_version: The guardrail version.
        system_prompt: Optional system prompt.
        max_tokens: Maximum tokens in the response.

    Returns:
        Converse API response dict with output, stopReason, usage, and trace.
    """
    kwargs = {
        "modelId": model_id,
        "messages": messages,
        "guardrailConfig": {
            "guardrailIdentifier": guardrail_id,
            "guardrailVersion": guardrail_version,
            "trace": "enabled",
        },
        "inferenceConfig": {
            "maxTokens": max_tokens,
        },
    }

    if system_prompt:
        kwargs["system"] = [{"text": system_prompt}]

    response = runtime_client.converse(**kwargs)
    return response


def converse_stream_with_guardrail(
    runtime_client,
    model_id: str,
    messages: list[dict],
    guardrail_id: str,
    guardrail_version: str,
    system_prompt: str | None = None,
    max_tokens: int = 512,
) -> dict:
    """
    Use the ConverseStream API with a guardrail for streaming responses.

    Args:
        runtime_client: bedrock-runtime client.
        model_id: Foundation model ID.
        messages: Conversation messages in Converse format.
        guardrail_id: The guardrail ID.
        guardrail_version: The guardrail version.
        system_prompt: Optional system prompt.
        max_tokens: Maximum tokens in the response.

    Returns:
        dict with 'output' (str), 'stop_reason' (str), and 'trace' (dict).
    """
    kwargs = {
        "modelId": model_id,
        "messages": messages,
        "guardrailConfig": {
            "guardrailIdentifier": guardrail_id,
            "guardrailVersion": guardrail_version,
            "trace": "enabled",
            "streamProcessingMode": "async",
        },
        "inferenceConfig": {
            "maxTokens": max_tokens,
        },
    }

    if system_prompt:
        kwargs["system"] = [{"text": system_prompt}]

    response = runtime_client.converse_stream(**kwargs)

    result = {"output": "", "stop_reason": "", "trace": {}}
    stream = response.get("stream", [])

    for event in stream:
        if "contentBlockDelta" in event:
            delta = event["contentBlockDelta"].get("delta", {})
            result["output"] += delta.get("text", "")
        if "messageStop" in event:
            result["stop_reason"] = event["messageStop"].get("stopReason", "")
        if "metadata" in event:
            trace = event["metadata"].get("trace", {})
            if trace:
                result["trace"] = trace

    return result


# ---------------------------------------------------------------------------
# Apply guardrail independently (ApplyGuardrail API)
# ---------------------------------------------------------------------------


def apply_guardrail(
    runtime_client,
    guardrail_id: str,
    guardrail_version: str,
    content: str,
    source: str = "INPUT",
) -> dict:
    """
    Apply a guardrail to content without invoking a model.

    Useful for pre-screening user input or post-processing model output.

    Args:
        runtime_client: bedrock-runtime client.
        guardrail_id: The guardrail ID.
        guardrail_version: The guardrail version.
        content: The text to evaluate.
        source: "INPUT" or "OUTPUT".

    Returns:
        ApplyGuardrail response with action and assessments.
    """
    response = runtime_client.apply_guardrail(
        guardrailIdentifier=guardrail_id,
        guardrailVersion=guardrail_version,
        source=source,
        content=[{"text": {"text": content}}],
    )
    return response
