import asyncio
import base64
from io import BytesIO
import mimetypes
from collections.abc import AsyncIterator
from pathlib import Path

from openai import AsyncOpenAI

from app.core.config import get_settings


class AIProvider:
    """Routes model calls to explicitly configured cloud or local OpenAI-compatible endpoints."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._bge_model = None
        cloud_key = self.settings.openai_api_key.get_secret_value().strip() if self.settings.openai_api_key else ""
        local_key = self.settings.local_api_key.get_secret_value().strip() if self.settings.local_api_key else "local-dev"
        self.cloud_client = (AsyncOpenAI(api_key=cloud_key, base_url=self.settings.openai_base_url)
                             if cloud_key else None)
        # A down local endpoint should fail once instead of spending several
        # seconds retrying both RAG embeddings and chat completions.
        self.local_client = (AsyncOpenAI(api_key=local_key, base_url=self.settings.local_base_url,
                                         max_retries=0)
                             if self.settings.local_base_url.strip() else None)

    def client_for(self, provider_name: str | None = None) -> AsyncOpenAI | None:
        selected = (provider_name or self.settings.default_model_provider).lower()
        if selected == "cloud":
            return self.cloud_client
        if selected == "local":
            return self.local_client
        raise ValueError("provider must be 'cloud' or 'local'")

    def model_for(self, capability: str, provider_name: str | None = None) -> str:
        selected = (provider_name or self.settings.default_model_provider).lower()
        if selected == "cloud":
            return self.settings.vision_model if capability == "vision" else self.settings.llm_model
        if selected == "local":
            return self.settings.local_vision_model if capability == "vision" else self.settings.local_llm_model
        raise ValueError("provider must be 'cloud' or 'local'")

    def _require_cloud_disclosure(self, provider_name: str) -> None:
        if provider_name == "cloud" and not self.settings.allow_external_phi:
            raise PermissionError("External AI data sharing is disabled by deployment policy")

    async def generate(self, messages: list[dict[str, str]], provider_name: str | None = None,
                       thinking_mode: bool = False) -> tuple[str, str]:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            if selected == "cloud":
                raise RuntimeError("Cloud AI provider is not configured; set OPENAI_API_KEY or select the local provider")
            raise RuntimeError("Local model endpoint is not configured; set LOCAL_BASE_URL")
        self._require_cloud_disclosure(selected)
        model = self.model_for("llm", selected)
        request_options = {"extra_body": {"reasoning_effort": "high" if thinking_mode else "none"}} if selected == "local" else {}
        response = await client.chat.completions.create(model=model, messages=messages, **request_options)
        return response.choices[0].message.content or "", f"{selected}:{model}"

    async def transcribe(self, audio: bytes, filename: str, language: str = "vi",
                         provider_name: str | None = None) -> tuple[str, str]:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            raise RuntimeError(f"{selected.title()} model endpoint is not configured")
        self._require_cloud_disclosure(selected)
        model = self.model_for("llm", selected)
        audio_file = BytesIO(audio)
        audio_file.name = filename
        result = await client.audio.transcriptions.create(
            model=model, file=audio_file, language=language,
            prompt="Transcribe Vietnamese speech verbatim. Preserve medical terms, medicine names, numbers, and negations. Do not summarize or infer.",
            response_format="text",
        )
        return str(result), f"{selected}:{model}"

    async def translate_audio(self, audio: bytes, filename: str, source_language: str, target_language: str,
                              provider_name: str | None = None) -> tuple[str, str]:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            raise RuntimeError(f"{selected.title()} model endpoint is not configured")
        self._require_cloud_disclosure(selected)
        model = self.model_for("llm", selected)
        audio_file = BytesIO(audio)
        audio_file.name = filename
        result = await client.audio.translations.create(
            model=model, file=audio_file,
            extra_body={"to_language": target_language, "language": source_language},
            response_format="text",
        )
        return str(result), f"{selected}:{model}"

    async def stream(self, messages: list[dict[str, str]],
                     provider_name: str | None = None) -> AsyncIterator[tuple[str, str]]:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            if selected == "cloud":
                raise RuntimeError("Cloud AI provider is not configured; set OPENAI_API_KEY or select the local provider")
            raise RuntimeError("Local model endpoint is not configured; set LOCAL_BASE_URL")
        self._require_cloud_disclosure(selected)
        model = self.model_for("llm", selected)
        response = await client.chat.completions.create(model=model, messages=messages, stream=True)
        async for part in response:
            delta = part.choices[0].delta.content
            if delta:
                yield delta, f"{selected}:{model}"

    @property
    def can_embed(self) -> bool:
        embedding_provider = self.settings.embedding_provider.lower()
        if embedding_provider == "bge_m3":
            return True
        if embedding_provider == "local":
            return self.local_client is not None
        return bool(self.cloud_client and self.settings.allow_external_phi)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        embedding_provider = self.settings.embedding_provider.lower()
        if embedding_provider == "bge_m3":
            return await asyncio.to_thread(self._embed_bge_m3, texts)
        if embedding_provider == "local":
            client = self.local_client
            model = self.settings.local_endpoint_embedding_model
        else:
            client = self.cloud_client
            model = self.settings.embedding_model
            if not self.settings.allow_external_phi:
                raise PermissionError("External AI data sharing is disabled by deployment policy")
        if not client:
            return []
        vectors = []
        # Smaller batches keep local Ollama memory and per-request latency bounded.
        batch_size = 16 if embedding_provider == "local" else 64
        for offset in range(0, len(texts), batch_size):
            kwargs = {"model": model, "input": texts[offset:offset + batch_size]}
            if embedding_provider != "local":
                kwargs["dimensions"] = self.settings.embedding_dimensions
            # Bound a stalled local embedding request instead of leaving the
            # document worker's RabbitMQ delivery unacked for the SDK's default timeout.
            request_client = client.with_options(timeout=120.0) if embedding_provider == "local" else client
            result = await request_client.embeddings.create(**kwargs)
            vectors.extend(item.embedding for item in result.data)
        return vectors

    def _embed_bge_m3(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._bge_model is None:
            try:
                from FlagEmbedding import BGEM3FlagModel
            except ImportError as exc:
                raise RuntimeError("Install requirements-ml.txt and configure the local BGE-M3 model") from exc
            self._bge_model = BGEM3FlagModel(self.settings.local_embedding_model, use_fp16=False)
        encoded = self._bge_model.encode(texts, batch_size=16, max_length=8192)
        return encoded["dense_vecs"].tolist()

    async def embed_text(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0] if vectors else []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self.embed(texts)

    async def tool_call(self, messages: list[dict[str, str]], tools: list[dict],
                        provider_name: str | None = None) -> dict:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            return {"status": "unconfigured", "tool_calls": []}
        self._require_cloud_disclosure(selected)
        model = self.model_for("llm", selected)
        result = await client.chat.completions.create(model=model, messages=messages, tools=tools,
                                                     tool_choice="auto")
        message = result.choices[0].message
        return {"content": message.content, "tool_calls": [call.model_dump() for call in message.tool_calls or []],
                "model": f"{selected}:{model}"}

    async def health_check(self, provider_name: str | None = None) -> bool:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            return False
        try:
            await client.models.list()
            return True
        except Exception:
            return False

    async def analyze_image(self, path: str, prompt: str,
                            provider_name: str | None = None) -> tuple[str, str]:
        selected = (provider_name or self.settings.default_model_provider).lower()
        client = self.client_for(selected)
        if not client:
            raise RuntimeError(f"The {selected} vision endpoint is not configured")
        self._require_cloud_disclosure(selected)
        image = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        mime_type = mimetypes.guess_type(path)[0] or "image/jpeg"
        model = self.model_for("vision", selected)
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image}"}},
            ]}],
        )
        return response.choices[0].message.content or "", f"{selected}:{model}"


provider = AIProvider()
