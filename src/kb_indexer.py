import os
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
import yaml
from rank_bm25 import BM25Okapi

from src.models import DocumentMetadata, KBChunk, RetrievalResult

try:
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
except ImportError:
    _stemmer = None


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into lowercase alphanumeric words/tokens and apply stemming.
    Splits hyphenated words (e.g. final-sale -> final, sale) for robust matching.
    """
    if not text:
        return []
    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    if _stemmer:
        return [_stemmer.stem(w) for w in words if w]
    return [w for w in words if w]


def parse_front_matter_and_body(file_content: str) -> Tuple[DocumentMetadata, str]:
    """
    Parses YAML front matter and body from markdown file content.
    Expects front matter enclosed between lines starting with '---'.
    """
    lines = file_content.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("File content does not start with YAML front matter '---'")

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break

    if end_idx == -1:
        raise ValueError("Closing '---' for YAML front matter not found")

    front_matter_str = "\n".join(lines[1:end_idx])
    body_str = "\n".join(lines[end_idx + 1:]).strip()

    raw_yaml: Dict[str, Any] = yaml.safe_load(front_matter_str) or {}

    def _str_val(v: Any) -> Optional[str]:
        if v is None:
            return None
        return str(v)

    metadata = DocumentMetadata(
        document_id=_str_val(raw_yaml.get("document_id")) or "UNKNOWN",
        title=_str_val(raw_yaml.get("title")) or "",
        status=_str_val(raw_yaml.get("status")) or "unknown",
        effective_date=_str_val(raw_yaml.get("effective_date")),
        last_reviewed=_str_val(raw_yaml.get("last_reviewed")),
        audience=_str_val(raw_yaml.get("audience")) or "customer",
        policy_authority=_str_val(raw_yaml.get("policy_authority")) or "official",
        supersedes=_str_val(raw_yaml.get("supersedes")),
        superseded_by=_str_val(raw_yaml.get("superseded_by")),
        superseded_date=_str_val(raw_yaml.get("superseded_date")),
        customer_answering=bool(raw_yaml.get("customer_answering", True)),
        raw=raw_yaml
    )

    return metadata, body_str


def chunk_markdown(filename: str, metadata: DocumentMetadata, body: str) -> List[KBChunk]:
    """
    Splits markdown body into logical section chunks based on '## ' headings.
    Preserves all front matter metadata and heading context in each chunk.
    """
    chunks: List[KBChunk] = []
    lines = body.splitlines()

    current_heading = "Overview"
    current_lines: List[str] = []
    chunk_index = 0

    for line in lines:
        if line.startswith("## "):
            section_content = "\n".join(current_lines).strip()
            if section_content:
                chunk_index += 1
                chunks.append(
                    KBChunk(
                        chunk_id=f"{metadata.document_id}_{chunk_index:02d}",
                        filename=filename,
                        document_id=metadata.document_id,
                        title=metadata.title,
                        heading=current_heading,
                        content=section_content,
                        status=metadata.status,
                        audience=metadata.audience,
                        policy_authority=metadata.policy_authority,
                        customer_answering=metadata.customer_answering,
                        effective_date=metadata.effective_date,
                        last_reviewed=metadata.last_reviewed,
                        supersedes=metadata.supersedes,
                        superseded_by=metadata.superseded_by,
                        superseded_date=metadata.superseded_date,
                    )
                )
                current_lines = []

            current_heading = line[3:].strip()
        else:
            if line.startswith("# ") and not current_lines:
                if not metadata.title:
                    metadata.title = line[2:].strip()
                continue
            current_lines.append(line)

    # Save trailing section
    section_content = "\n".join(current_lines).strip()
    if section_content:
        chunk_index += 1
        chunks.append(
            KBChunk(
                chunk_id=f"{metadata.document_id}_{chunk_index:02d}",
                filename=filename,
                document_id=metadata.document_id,
                title=metadata.title,
                heading=current_heading,
                content=section_content,
                status=metadata.status,
                audience=metadata.audience,
                policy_authority=metadata.policy_authority,
                customer_answering=metadata.customer_answering,
                effective_date=metadata.effective_date,
                last_reviewed=metadata.last_reviewed,
                supersedes=metadata.supersedes,
                superseded_by=metadata.superseded_by,
                superseded_date=metadata.superseded_date,
            )
        )

    return chunks


class BM25Retriever:
    """
    Local BM25 retriever supporting metadata-based filtering and document precedence.
    """

    def __init__(self, all_chunks: List[KBChunk]):
        self.all_chunks = all_chunks
        self.authoritative_chunks = [c for c in all_chunks if c.is_authoritative]

        # Build BM25 index for all chunks
        self.all_tokenized = [tokenize(c.searchable_text) for c in self.all_chunks]
        self.all_bm25 = BM25Okapi(self.all_tokenized) if self.all_tokenized else None

        # Build BM25 index for authoritative chunks only
        self.auth_tokenized = [tokenize(c.searchable_text) for c in self.authoritative_chunks]
        self.auth_bm25 = BM25Okapi(self.auth_tokenized) if self.auth_tokenized else None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        authoritative_only: bool = True,
        min_score: float = 0.0,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant chunks for a given query.
        
        Args:
            query: The user search query.
            top_k: Maximum number of chunks to return.
            authoritative_only: If True, restricts search to active official docs only
                                (excludes superseded, draft, non-official docs).
            min_score: Minimum BM25 score threshold.
            
        Returns:
            List of RetrievalResult objects sorted by relevance score descending.
        """
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        if authoritative_only:
            chunks = self.authoritative_chunks
            bm25_model = self.auth_bm25
        else:
            chunks = self.all_chunks
            bm25_model = self.all_bm25

        if not bm25_model or not chunks:
            return []

        scores = bm25_model.get_scores(query_tokens)

        # Pair chunks with scores
        scored_chunks: List[Tuple[KBChunk, float]] = []
        for chunk, score in zip(chunks, scores):
            if score > min_score:
                scored_chunks.append((chunk, float(score)))

        # Sort by score descending
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        results: List[RetrievalResult] = []
        for rank, (chunk, score) in enumerate(scored_chunks[:top_k], start=1):
            results.append(RetrievalResult(chunk=chunk, score=score, rank=rank))

        return results


class KnowledgeBaseService:
    """
    High-level service for indexing and searching the Aster & Row knowledge base.
    """

    def __init__(self, kb_dir: Union[str, Path]):
        self.kb_dir = Path(kb_dir)
        self.documents: Dict[str, DocumentMetadata] = {}
        self.chunks: List[KBChunk] = []
        self._load_and_index()
        self.retriever = BM25Retriever(self.chunks)

    def _load_and_index(self) -> None:
        if not self.kb_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {self.kb_dir}")

        md_files = sorted(list(self.kb_dir.glob("*.md")))
        if not md_files:
            raise ValueError(f"No markdown files found in {self.kb_dir}")

        for filepath in md_files:
            filename = filepath.name
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            metadata, body = parse_front_matter_and_body(content)
            self.documents[filename] = metadata

            file_chunks = chunk_markdown(filename, metadata, body)
            self.chunks.extend(file_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        authoritative_only: bool = True,
        min_score: float = 0.0,
    ) -> List[RetrievalResult]:
        """Query knowledge base and retrieve ranked chunks."""
        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            authoritative_only=authoritative_only,
            min_score=min_score,
        )

    def get_document_metadata(self, filename: str) -> Optional[DocumentMetadata]:
        return self.documents.get(filename)
