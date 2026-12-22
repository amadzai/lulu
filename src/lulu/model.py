"""Chat model access through LangChain's provider-agnostic initialiser."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from .settings import Secrets, Settings


def build_chat_model(settings: Settings, secrets: Secrets) -> BaseChatModel:
    return init_chat_model(
        settings.model.name,
        model_provider=settings.model.provider,
        api_key=secrets.model_api_key,
        max_tokens=settings.limits.max_tokens,
        max_retries=0,  # the budget cannot see retries made inside the provider's SDK
    )
