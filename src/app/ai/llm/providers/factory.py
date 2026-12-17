import boto3

from app.config import settings

from ...exceptions import InvalidLLMProviderException
from ...models import LLMClient


def provider_factory(provider: str) -> LLMClient:
    match provider:
        case "bedrock":
            from app.ai.llm.providers.bedrock import BedrockClient

            return BedrockClient.from_settings(settings)
        case "gemini":
            from app.ai.llm.providers.gemini import GeminiClient
            return GeminiClient.from_settings(settings)
        case "groq":
            from app.ai.llm.providers.groq import GroqClient
            return GroqClient.from_settings(settings)
        case "mock":
            from app.ai.llm.providers.mock import MockLLMClient

            return MockLLMClient()
        case _:
            raise InvalidLLMProviderException(f"Unknown provider: {provider}")
