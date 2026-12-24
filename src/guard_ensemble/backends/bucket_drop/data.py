# ruff: noqa: UP045
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

## Chat Log Schemas ------------------------------------------------------------

# Claude


class ClaudeMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    created_at: str
    sender: str


class ClaudeConversation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chat_messages: list[ClaudeMessage]


ClaudeChatLog = TypeAdapter(list[ClaudeConversation])

# ChatGPT


class ChatGPTMessageAuthor(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str


class ChatGPTMessageContent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content_type: str
    parts: list[Any] = Field(default_factory=list)


class ChatGPTMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    author: ChatGPTMessageAuthor
    create_time: float | None
    content: ChatGPTMessageContent


class ChatGPTMapping(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: ChatGPTMessage | None


class ChatGPTConversation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mapping: Optional[dict[str, ChatGPTMapping]] = None


ChatGPTChatLog = TypeAdapter(list[ChatGPTConversation])

# ChatGPT V2


class ChatGPTMessageV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    timestampUtc: str | None
    message: str


class ChatGPTConversationV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    messages: list[ChatGPTMessageV2]


ChatGPTChatLogV2 = TypeAdapter(list[ChatGPTConversationV2])

# Gemini


class GeminiPrompt(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    time: Optional[str] = None


GeminiChatLog = TypeAdapter(list[GeminiPrompt])

# Union

type ChatLog = (
    tuple[Literal["claude"], list[ClaudeConversation]]
    | tuple[Literal["chatgpt"], list[ChatGPTConversation]]
    | tuple[Literal["chatgpt_v2"], list[ChatGPTConversationV2]]
    | tuple[Literal["gemini"], list[GeminiPrompt]]
)

## Parsing ---------------------------------------------------------------------


def safe_parse[T](adapter: TypeAdapter[T], data: Any) -> T | None:
    try:
        return adapter.validate_python(data)
    except ValidationError:
        return None


def classify(data: Any) -> ChatLog | None:
    if not isinstance(data, list):
        return None

    if len(data) == 0:
        return None

    sample = data[0]

    if not isinstance(sample, dict):
        return None

    if isinstance(sample.get("chat_messages"), list):
        data = safe_parse(ClaudeChatLog, data)
        return ("claude", data) if data is not None else None

    if "mapping" in sample:
        data = safe_parse(ChatGPTChatLog, data)
        return ("chatgpt", data) if data is not None else None

    if isinstance(sample.get("createTimeUtc"), str):
        data = safe_parse(ChatGPTChatLogV2, data)
        return ("chatgpt_v2", data) if data is not None else None

    if isinstance(sample.get("activityControls"), list):
        data = safe_parse(GeminiChatLog, data)
        return ("gemini", data) if data is not None else None

    return None
