import json

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Metadata is stored in the Qdrant payload and returned with every search hit, so a
# single request must not be able to store megabytes of it on the free-tier database.
MAX_METADATA_KEYS = 20
MAX_METADATA_BYTES = 4096


class IndexRequest(BaseModel):
    # Qdrant point ids are unsigned integers: a negative id was accepted here and then
    # failed inside the upsert as a 500. An empty text embeds to a zero vector, which
    # cosine search cannot rank; the length cap keeps one request from hashing megabytes.
    model_config = ConfigDict(str_strip_whitespace=True)

    doc_id: int = Field(ge=0, le=2**63 - 1)
    text: str = Field(min_length=1, max_length=20000)
    metadata: dict = {}

    @field_validator("metadata")
    @classmethod
    def _metadata_is_small_and_plain(cls, value: dict) -> dict:
        if len(value) > MAX_METADATA_KEYS:
            raise ValueError(f"metadata may have at most {MAX_METADATA_KEYS} keys")
        try:
            # allow_nan=False: NaN/Infinity are accepted by the JSON parser but cannot be
            # stored in a Qdrant payload, which failed inside the upsert as a 500.
            size = len(json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError):
            raise ValueError("metadata must contain only plain JSON values (no NaN or Infinity)")
        if size > MAX_METADATA_BYTES:
            raise ValueError(f"metadata may be at most {MAX_METADATA_BYTES} bytes as JSON")
        return value


class QueryRequest(BaseModel):
    # Whitespace is stripped first, so a blank query is rejected (it would embed to a
    # zero vector and drag the drift centroid) instead of being searched.
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)


class QueryResult(BaseModel):
    doc_id: int
    score: float
    payload: dict


class QueryResponse(BaseModel):
    results: list[QueryResult]
    cache_hit: bool
    drift: dict
