"""Two-stage hybrid retrieval (Qdrant Dense + BM25 RRF, then Cross-Encoder reranking)."""

from fastembed import SparseTextEmbedding, TextEmbedding
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from src.assistant.config import Settings, get_settings


class RetrievedChunk(BaseModel):
    """A retrieved document chunk scored by RRF and a cross-encoder reranker."""

    doc_id: str
    chunk_id: str
    source_file: str
    page_number: int
    text: str
    rrf_score: float
    rerank_score: float


class HybridRetriever:
    """Performs Stage-1 RRF hybrid search in Qdrant and Stage-2 Cross-Encoder reranking."""

    def __init__(
        self,
        client: QdrantClient,
        dense_model: TextEmbedding | None = None,
        sparse_model: SparseTextEmbedding | None = None,
        reranker: CrossEncoder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client
        self.dense_model = dense_model or TextEmbedding(model_name=self.settings.DENSE_MODEL)
        self.sparse_model = sparse_model or SparseTextEmbedding(
            model_name=self.settings.SPARSE_MODEL
        )
        self.reranker = reranker or CrossEncoder(self.settings.RERANKER_MODEL)

    def search(
        self,
        query: str,
        collection_name: str = "knowledge_base",
        prefetch_limit: int = 20,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run hybrid dense+sparse RRF search and rerank top candidates with CrossEncoder."""
        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0 or prefetch_limit <= 0:
            return []
        if not self.client.collection_exists(collection_name):
            return []

        dense_vector = next(iter(self.dense_model.query_embed(cleaned_query))).tolist()
        sparse_embedding = next(iter(self.sparse_model.query_embed(cleaned_query)))
        sparse_vector = models.SparseVector(
            indices=sparse_embedding.indices.tolist(),
            values=sparse_embedding.values.tolist(),
        )

        response = self.client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=prefetch_limit,
            with_payload=True,
        )

        candidates = response.points
        if not candidates:
            return []

        pairs = [(cleaned_query, point.payload["text"]) for point in candidates if point.payload]
        if not pairs:
            return []

        valid_points = [point for point in candidates if point.payload]
        rerank_scores = self.reranker.predict(pairs)

        results = [
            RetrievedChunk(
                doc_id=point.payload["doc_id"],
                chunk_id=point.payload["chunk_id"],
                source_file=point.payload["source_file"],
                page_number=point.payload["page_number"],
                text=point.payload["text"],
                rrf_score=float(point.score),
                rerank_score=float(rerank_score),
            )
            for point, rerank_score in zip(valid_points, rerank_scores, strict=True)
        ]

        results.sort(key=lambda item: (item.rerank_score, item.rrf_score), reverse=True)
        return results[:top_k]
