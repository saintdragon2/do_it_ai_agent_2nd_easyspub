from collections.abc import Sequence

import torch
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


def get_available_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Qwen3Embeddings(Embeddings):
    """LangChain embedding adapter for Qwen3-Embedding."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str | None = None,
    ) -> None:
        self.model = SentenceTransformer(
            model_name,
            device=device or get_available_device(),
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], prompt_name="query")[0]

    def _encode(
        self,
        texts: Sequence[str],
        prompt_name: str | None = None,
    ) -> list[list[float]]:
        embeddings = self.model.encode(
            list(texts),
            prompt_name=prompt_name,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()


if __name__ == "__main__":
    embedding = Qwen3Embeddings()
    queries = [
        "한국에서 제일 유명한 사람은 누구지?",
        "세상에서 가장 인기있는 스포츠는 뭐지?",
    ]
    documents = [
        "BTS, 봉준호, 손흥민, Jay park, 레츠고!",
        "F1, 축구, 야구 등 여러가지 의견이 있지만 축구 같은데...",
    ]
    query_embeddings = [embedding.embed_query(query) for query in queries]
    document_embeddings = embedding.embed_documents(documents)
    similarity = embedding.model.similarity(query_embeddings, document_embeddings)
    print(similarity)
