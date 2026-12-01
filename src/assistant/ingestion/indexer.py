"""Hybrid dense + BM25 sparse vector indexer backed by Qdrant and FastEmbed."""

import uuid

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src.assistant.config import Settings, get_settings
from src.assistant.ingestion.parser import DocumentChunk

_CHUNK_UUID_NAMESPACE = uuid.UUID("7f3c8e2a-9b41-4c7e-8a62-1d5f4e8c9a10")


class HybridIndexer:
    """Generates dense and BM25 sparse embeddings and upserts chunks into Qdrant."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self.client = client
        elif self.settings.QDRANT_PATH == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=self.settings.QDRANT_PATH)

        self.dense_model = TextEmbedding(model_name=self.settings.DENSE_MODEL)
        self.sparse_model = SparseTextEmbedding(model_name=self.settings.SPARSE_MODEL)

    def ensure_collection(self, collection_name: str = "knowledge_base") -> None:
        """Create the Qdrant collection with named dense and sparse vectors if missing."""
        if self.client.collection_exists(collection_name):
            return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        collection_name: str = "knowledge_base",
    ) -> int:
        """Embed chunk texts and upsert points with deterministic UUIDs into Qdrant."""
        if not chunks:
            return 0

        self.ensure_collection(collection_name)

        texts = [chunk.text for chunk in chunks]
        dense_embeddings = list(self.dense_model.embed(texts))
        sparse_embeddings = list(self.sparse_model.embed(texts))

        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_CHUNK_UUID_NAMESPACE, chunk.chunk_id)),
                vector={
                    "dense": dense_vec.tolist(),
                    "sparse": models.SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist(),
                    ),
                },
                payload=chunk.model_dump(),
            )
            for chunk, dense_vec, sparse_vec in zip(
                chunks, dense_embeddings, sparse_embeddings, strict=True
            )
        ]

        self.client.upsert(collection_name=collection_name, points=points)
        return len(points)
