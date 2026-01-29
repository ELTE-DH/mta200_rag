from abc import ABC, abstractmethod
from collections import defaultdict
import time
from typing import Callable, Dict, List, Union, cast, override
from typing import List

import semchunk
from langchain.embeddings.cache import CacheBackedEmbeddings
from langchain.storage import LocalFileStore
from langchain_community.embeddings import AzureOpenAIEmbeddings
import numpy as np
from pydantic import ConfigDict
import spacy
import tiktoken
from transformers import AutoTokenizer


class BaseChunker(ABC):
    @abstractmethod
    def split_text(self, text: str) -> tuple[List[str], List[tuple[int, int]]]:
        pass


DENSE_MODELS = [
    "BAAI/bge-m3",
    "multi-qa-mpnet-base-dot-v1",
    "paraphrase-multilingual-MiniLM-L12-v2",
    "distiluse-base-multilingual-cased-v1",
    "distiluse-base-multilingual-cased-v2",
    "intfloat/multilingual-e5-large",
    "HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1",
    "jinaai/jina-embeddings-v3",
]

encoding = tiktoken.get_encoding("cl100k_base")


from langchain_huggingface import HuggingFaceEmbeddings
import logging

import numpy as np
from torch import Tensor

from beir.retrieval.models.util import extract_corpus_sentences
from langchain.storage import LocalFileStore

logger = logging.getLogger(__name__)
store = LocalFileStore("vector_cache")


class SentenceBERT:
    def __init__(
        self,
        model_path: str | tuple | None = None,
        max_length: int | None = None,
        sep: str | None = " ",
        prompts: dict[str, str] | None = None,
        prompt_names: dict[str, str] | None = None,
        batch_size: int = 16,
        **kwargs,
    ):
        self.sep = sep
        self.max_length = max_length

        if isinstance(model_path, str):
            self.q_model = CacheBackedEmbeddings.from_bytes_store(
                HuggingFaceEmbeddings(model_name=model_path, model_kwargs=kwargs),
                store,
                namespace=model_path,
            )
            self.doc_model = self.q_model

        elif isinstance(model_path, tuple):
            self.q_model = CacheBackedEmbeddings.from_bytes_store(
                HuggingFaceEmbeddings(model_name=model_path[0], model_kwargs=kwargs),
                store,
                namespace=model_path[0],
            )
            self.doc_model = CacheBackedEmbeddings.from_bytes_store(
                HuggingFaceEmbeddings(model_name=model_path[1], model_kwargs=kwargs),
                store,
                namespace=model_path[1],
            )

        self.query_prefix, self.query_prompt_name = None, None
        self.doc_prefix, self.doc_prompt_name = None, None

        # Checks if prompts are not set in Sentence Transformers but required during inference
        if prompts and (
            len(self.q_model.underlying_embeddings._client.prompts)
            or len(self.doc_model.underlying_embeddings._client.prompts) == 0
        ):
            self.query_prefix = prompts["query"]
            self.doc_prefix = prompts["passage"]

        if prompt_names:
            self.query_prompt_name = prompt_names["query"]
            self.doc_prompt_name = prompt_names["passage"]

        self.query_enc_args = {
            "prompt": self.query_prefix,
            "prompt_name": self.query_prompt_name,
            "batch_size": batch_size,
        }

        self.doc_enc_args = {
            "prompt": self.query_prefix,
            "prompt_name": self.doc_prompt_name,
            "batch_size": batch_size,
        }

        logger.info(
            f"Query prompt: {self.query_prefix}, Passage prompt: {self.doc_prefix}"
        )
        logger.info(
            f"Query prompt name: {self.query_prompt_name}, Passage prompt name: {self.doc_prompt_name}"
        )

    def encode_queries(
        self, queries: list[str], batch_size: int = 16, **kwargs
    ) -> list[Tensor] | np.ndarray | Tensor:
        sentences = extract_corpus_sentences(corpus=queries, sep=self.sep)
        self.q_model.underlying_embeddings.encode_kwargs = self.query_enc_args
        return np.array(
            self.q_model.embed_documents(
                sentences,
            )
        )

    def encode_corpus(
        self,
        corpus: list[dict[str, str]] | dict[str, list] | list[str],
        batch_size: int = 8,
        **kwargs,
    ) -> list[Tensor] | np.ndarray | Tensor:
        sentences = extract_corpus_sentences(corpus=corpus, sep=self.sep)
        self.q_model.underlying_embeddings.encode_kwargs = self.doc_enc_args
        return np.array(
            self.q_model.embed_documents(
                sentences,
            )
        )


def get_splitter(
    nlp=spacy.load(
        "hu_core_news_lg",
        disable=[
            "tok2vec",
            "senter",
            "tagger",
            "morphologizer",
            "lookup_lemmatizer",
            "trainable_lemmatizer",
            "parser",
            "ner",
        ],
    ),
) -> Callable[[str], List[str]]:
    nlp.max_length = 1507809 * 5
    nlp.add_pipe("sentencizer")

    def splitter(text: str) -> List[str]:
        doc = nlp(text)
        boundaries = [(s.start_char, s.end_char) for s in doc.sents]
        sentences: list[str] = []
        last_end_boundary = 0
        for start, end in boundaries:
            if last_end_boundary == start:
                sentences.append(text[start:end])
            else:
                sentences.append(text[last_end_boundary:end])
            last_end_boundary = end
        return sentences

    return splitter


class SemchunkChunker(BaseChunker):
    """
    A chunker that uses the semchunk library to split text into semantically coherent chunks.
    It returns both the text chunks and their corresponding character offsets by using offsets=True.

    Parameters:
        chunk_size (int): Desired size of each chunk.
        overlap (int): Number of characters (or tokens, if supported) to overlap between chunks.
    """

    def __init__(self, chunk_size: int = 400, overlap: int | float = 0):
        self.chunk_size = chunk_size
        self.overlap = overlap
        tokenizer = AutoTokenizer.from_pretrained("GaborMadarasz/hut5-base")
        self.chunker = semchunk.semchunk.chunkerify(tokenizer, chunk_size=chunk_size)

    def split_text(self, text: str) -> tuple[list[str], list[tuple[int, int]]]:
        # Use semchunk's split_text functionality with offsets enabled.
        chunks, offsets = self.chunker(text, overlap=self.overlap, offsets=True)
        return chunks, offsets  # type: ignore


class KamradtModifiedChunker(BaseChunker):
    """
    A chunker that splits text into chunks of approximately a specified average size based on semantic similarity.
    In addition to returning the chunk texts, it also returns the boundaries as character indices for each chunk,
    and supports an adjustable overlap (in sentence count) between consecutive chunks.
    """

    def __init__(
        self,
        embedding_model,
        avg_chunk_size: int = 400,
        min_chunk_size: int = 50,
        max_chunk_size: int | None = None,
        length_function=lambda inp: len(encoding.encode(inp)),
    ):
        """
        Initializes the KamradtModifiedChunker with the specified parameters.
        """
        self.splitter = get_splitter()
        self.avg_chunk_size = avg_chunk_size
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.embedding_model = embedding_model
        self.length_function = length_function

    @staticmethod
    def _get_sentence_offsets(sentences: List[str], text: str) -> list[tuple[int, int]]:
        """
        Given a list of sentence strings (in order) and the original text, returns a list of (start, end)
        character offsets for each sentence.
        """
        offsets = []
        search_start = 0
        for sentence in sentences:
            # Find the sentence in the original text starting from the last found offset.
            pos = text.find(sentence, search_start)
            if pos == -1:
                # If not found, fallback: assume the remainder of the text.
                pos = search_start
            offsets.append((pos, pos + len(sentence)))
            search_start = pos + len(sentence)
        return offsets

    def combine_sentences(
        self, sentences: List[Dict], buffer_size: int = 1
    ) -> List[Dict]:
        """
        For each sentence dict, creates a 'combined_sentence' field that includes a buffer of sentences before
        and after the current sentence.
        """
        for i in range(len(sentences)):
            combined_sentence = ""
            # Pre-buffer: sentences before the current sentence.
            for j in range(i - buffer_size, i):
                if j >= 0:
                    combined_sentence += sentences[j]["sentence"]
            # Current sentence.
            combined_sentence += sentences[i]["sentence"]
            # Post-buffer: sentences after the current sentence.
            for j in range(i + 1, i + 1 + buffer_size):
                if j < len(sentences):
                    combined_sentence += " " + sentences[j]["sentence"]
            sentences[i]["combined_sentence"] = combined_sentence
        return sentences

    def calculate_cosine_distances(
        self, sentences: List[Dict]
    ) -> tuple[List[float], List[Dict]]:
        """
        Calculates cosine distances between the embeddings of consecutive combined sentences.
        """
        BATCH_SIZE = 500
        distances = []
        embedding_matrix = None
        for i in range(0, len(sentences), BATCH_SIZE):
            batch = sentences[i : i + BATCH_SIZE]
            batch_texts = [s["combined_sentence"] for s in batch]
            embeddings = self.embedding_model.encode_corpus(batch_texts)
            batch_embedding_matrix = np.array(embeddings)
            if embedding_matrix is None:
                embedding_matrix = batch_embedding_matrix
            else:
                embedding_matrix = np.concatenate(
                    (embedding_matrix, batch_embedding_matrix), axis=0
                )

        # Normalize embeddings to unit vectors.
        norms = np.linalg.norm(embedding_matrix, axis=1, keepdims=True)
        embedding_matrix = embedding_matrix / norms

        similarity_matrix = np.dot(embedding_matrix, embedding_matrix.T)

        for i in range(len(sentences) - 1):
            similarity = similarity_matrix[i, i + 1]
            distance = 1 - similarity
            distances.append(distance)
            sentences[i]["distance_to_next"] = distance

        return distances, sentences

    def split_text(self, text: str) -> tuple[List[str], List[tuple[int, int]]]:
        """
        Splits the input text into chunks based on semantic similarity,
        respecting an average chunk size and enforcing a maximum chunk size.
        Also returns boundaries (character indices) for each chunk.

        Args:
            text (str): The input text to be split.

        Returns:
            chunks (List[str]): List of text chunks.
            boundaries (List[Tuple[int, int]]): List of (start_char, end_char) boundaries for each chunk.
        """
        sentences_strips = self.splitter(text)
        if not sentences_strips:
            return [], []

        offsets = self._get_sentence_offsets(sentences_strips, text)

        sentences = []
        for i, s in enumerate(sentences_strips):
            start, end = offsets[i]
            sentences.append({"sentence": s, "index": i, "start": start, "end": end})

        # Combine sentences (if using buffer/context)
        sentences_combined = self.combine_sentences(
            sentences, buffer_size=3
        )
        _, sentences_with_distances = self.calculate_cosine_distances(
            sentences_combined
        )
        sentences = sentences_with_distances

        total_tokens = sum(self.length_function(s["sentence"]) for s in sentences)
        # Avoid division by zero if avg_chunk_size is 0 or text is empty
        if self.avg_chunk_size <= 0 or total_tokens == 0:
            number_of_cuts = 0
        else:
            number_of_cuts = max(
                0, (total_tokens // self.avg_chunk_size) - 1
            )  # Aim for N chunks means N-1 cuts

        # Binary search for threshold to determine cut points.
        distances = [s.get("distance_to_next", 0) for s in sentences[:-1]]
        if not distances:  # Handle case with 0 or 1 sentence
            indices_above_thresh = []
        else:
            distances_np = np.array(distances)
            threshold = 0.5  # Default threshold if binary search doesn't run
            # Only run binary search if there are distances and cuts needed
            if number_of_cuts > 0 and len(distances_np) > 0:
                lower_limit, upper_limit = 0.0, 1.0
                while upper_limit - lower_limit > 1e-6:
                    threshold = (upper_limit + lower_limit) / 2.0
                    num_points_above = np.sum(distances_np > threshold)
                    # Adjust binary search logic to find a threshold resulting
                    # in roughly the desired number of cuts.
                    if num_points_above > number_of_cuts:
                        lower_limit = threshold
                    else:
                        upper_limit = threshold
            else:
                # If no cuts are needed (text shorter than avg size),
                # set threshold high to avoid splitting
                threshold = 1.1  # Higher than any possible cosine distance

            indices_above_thresh = [i for i, d in enumerate(distances) if d > threshold]

        chunks = []
        boundaries = []
        start_sent_index = 0  # Index in the 'sentences' list

        split_points = sorted(list(set(indices_above_thresh)))

        for i, potential_end_sent_index in enumerate(split_points):
            current_group_sentences = sentences[
                start_sent_index : potential_end_sent_index + 1
            ]

            if not current_group_sentences:
                continue

            current_combined_text = "".join(
                [d["sentence"] for d in current_group_sentences]
            )
            current_token_count = self.length_function(current_combined_text)

            # Enforce Maximum Chunk Size
            while (
                self.max_chunk_size
                and current_token_count > self.max_chunk_size
                and len(current_group_sentences) > 1
            ):
                current_group_sentences.pop()
                current_combined_text = "".join(
                    [d["sentence"] for d in current_group_sentences]
                )
                current_token_count = self.length_function(current_combined_text)

            if current_group_sentences:
                chunks.append(current_combined_text)
                chunk_start_char = current_group_sentences[0]["start"]
                chunk_end_char = current_group_sentences[-1]["end"]
                boundaries.append((chunk_start_char, chunk_end_char))
                last_sent_index_in_chunk = current_group_sentences[-1]["index"]
                start_sent_index = last_sent_index_in_chunk + 1
            else:
                # Fallback if shrinking somehow emptied the group
                start_sent_index = potential_end_sent_index + 1

        while start_sent_index < len(sentences):
            # Identify the group starting from the current start_sent_index
            # Initially, try to take all remaining sentences
            current_group_sentences = sentences[start_sent_index:]

            # Combine text and calculate tokens for this potential final chunk
            current_combined_text = "".join(
                [d["sentence"] for d in current_group_sentences]
            )
            current_token_count = self.length_function(current_combined_text)

            # Enforce Max Size on this chunk (potentially the last one, or one of several)
            # Keep shrinking from the end until it fits OR only one sentence remains.
            while (
                self.max_chunk_size
                and current_token_count > self.max_chunk_size
                and len(current_group_sentences) > 1
            ):
                # Remove the last sentence *from this potential chunk*
                current_group_sentences.pop()
                # Recalculate text and token count for the smaller group
                current_combined_text = "".join(
                    [d["sentence"] for d in current_group_sentences]
                )
                current_token_count = self.length_function(current_combined_text)

            # Store the finalized chunk (it should not be empty here unless start_sent_index was already >= len(sentences))
            if not current_group_sentences:
                # This condition should theoretically not be hit if start_sent_index < len(sentences)
                # but adding a safeguard break prevents infinite loops in unexpected scenarios.
                print(
                    "Warning: Empty group encountered unexpectedly in final chunk processing."
                )
                break

            chunks.append(current_combined_text)
            chunk_start_char = current_group_sentences[0]["start"]
            chunk_end_char = current_group_sentences[-1]["end"]
            boundaries.append((chunk_start_char, chunk_end_char))

            last_sent_index_in_chunk = current_group_sentences[-1]["index"]
            start_sent_index = last_sent_index_in_chunk + 1
            # The 'while start_sent_index < len(sentences)' loop condition will handle termination.

        return chunks, boundaries


class AzureOpenAIRateLimitedEmbeddings(AzureOpenAIEmbeddings):
    request_per_minute_limit: int
    tokens_per_minute_limit: int
    request_count: int
    tokens_count: int
    last_request_time: float
    last_token_time: float
    encoding: tiktoken.Encoding
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        request_per_minute_limit=720,
        tokens_per_minute_limit=120_000,
        chunk_size=1000,
        **kwargs,
    ):
        super().__init__(
            chunk_size=chunk_size,
            last_token_time=time.time(),  # type: ignore
            last_request_time=time.time(),  # type: ignore
            tokens_count=0,  # type: ignore
            request_count=0,  # type: ignore
            request_per_minute_limit=request_per_minute_limit,  # type: ignore
            tokens_per_minute_limit=tokens_per_minute_limit,  # type: ignore
            encoding=tiktoken.get_encoding("cl100k_base"),  # type: ignore
            **kwargs,
        )

    @override
    def embed_documents(
        self, texts: List[str], chunk_size: int | None = None
    ) -> List[List[float]]:
        all_results: List[List[float]] = []
        batches = self.chunk_texts_under_token_limit(
            texts, self.tokens_per_minute_limit, self.encoding
        )

        for batch in batches:
            token_count = sum(
                len(tokens) for tokens in self.encoding.encode_batch(batch)
            )
            self.check_rate_limit(token_count)
            self.tokens_count += token_count
            self.request_count += 1
            all_results.extend(super().embed_documents(batch, chunk_size=chunk_size))
            self.last_request_time = time.time()

        return all_results

    def check_rate_limit(self, token_count):
        self.check_request_rate_limit()
        self.check_token_rate_limit(token_count)

    def check_request_rate_limit(self):
        elapsed_time = time.time() - self.last_request_time

        if self.request_count + 1 >= self.request_per_minute_limit:
            if elapsed_time < 60:
                print("Hit rate request limit, waiting for request reset.")
                time.sleep(60 - elapsed_time)
            self.request_count = 0
        elif elapsed_time >= 60:
            self.request_count = 0

    def check_token_rate_limit(self, token_count):
        if self.tokens_count + token_count >= self.tokens_per_minute_limit:
            elapsed_time = time.time() - self.last_token_time
            if elapsed_time < 60:
                print("Hit token rate limit, waiting for token reset.")
                time.sleep(60 - elapsed_time)
            self.tokens_count = 0
        self.last_token_time = time.time()

    @staticmethod
    def chunk_texts_under_token_limit(
        texts: list[str], tokens_per_minute_limit: int, encoding: tiktoken.Encoding
    ) -> list[list[str]]:
        batches = []
        current_batch = []
        current_tokens = 0

        for text in texts:
            t_count = len(encoding.encode(text))
            if t_count > tokens_per_minute_limit:
                if current_batch:
                    batches.append(current_batch)
                batches.append([text])
                current_batch = []
                current_tokens = 0
            else:
                if current_tokens + t_count > tokens_per_minute_limit:
                    batches.append(current_batch)
                    current_batch = [text]
                    current_tokens = t_count
                else:
                    current_batch.append(text)
                    current_tokens += t_count
        if current_batch:
            batches.append(current_batch)

        return batches


def initialize_cached_embedder(underlying_embeddings=None):
    if not underlying_embeddings:
        underlying_embeddings = AzureOpenAIRateLimitedEmbeddings()

    store = LocalFileStore("./cache/")

    cached_embedder = CacheBackedEmbeddings.from_bytes_store(
        underlying_embeddings, store, namespace=underlying_embeddings.model
    )

    return cached_embedder


class AzureOpenAIClientDEModel:
    def __init__(self, model: str, **kwargs):
        """
        Initializes the Azure OpenAI embedding model client.

        Args:
            model_path: Deployment name for the embedding model.
            kwargs:
                - endpoint: Azure OpenAI endpoint
                - api_key: API key for Azure OpenAI
                - api_version: API version (default: 2024-02-01)
        """
        self.client = initialize_cached_embedder(
            AzureOpenAIRateLimitedEmbeddings(model=model)
        )

    def _get_embeddings(self, inputs: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Internal method to query Azure OpenAI for embeddings.
        """
        embeddings = []

        for i in range(0, len(inputs), batch_size):
            batch = inputs[i : i + batch_size]
            batch_embeddings = self.client.embed_documents(batch)
            embeddings.extend(batch_embeddings)

        return np.array(embeddings, dtype=np.float32)

    def encode_queries(
        self, queries: List[str], batch_size: int = 32, **kwargs
    ) -> np.ndarray:
        """
        Encodes queries into embeddings using Azure OpenAI.
        """
        return self._get_embeddings(queries, batch_size)

    def encode_corpus(
        self,
        corpus: Union[List[Dict[str, str]], Dict[str, List[str]], List[str]],
        batch_size: int = 32,
        sep: str = " ",
        **kwargs,
    ) -> np.ndarray:
        """
        Encodes corpus documents into embeddings using Azure OpenAI.

        Args:
            corpus: List of dicts, dict of lists, or list of strings.
            sep: Separator for title + text fields.
        """
        texts = self.extract_corpus_sentences(corpus, sep)
        return self._get_embeddings(texts, batch_size)

    @staticmethod
    def extract_corpus_sentences(
        corpus: Union[List[Dict[str, str]], Dict[str, List[str]], List[str]], sep: str
    ) -> List[str]:
        """
        Extracts plain text sentences from various corpus formats.
        """
        if isinstance(corpus, dict):
            sentences = [
                (
                    (corpus["title"][i] + sep + corpus["text"][i]).strip()
                    if "title" in corpus
                    else corpus["text"][i].strip()
                )
                for i in range(len(corpus["text"]))
            ]
        elif isinstance(corpus, list):
            if isinstance(corpus[0], str):
                sentences = cast(list[str], corpus)
            else:
                sentences = [
                    (
                        (doc["title"] + sep + doc["text"]).strip()
                        if "title" in doc
                        else doc["text"].strip()
                    )
                    for doc in corpus
                ]
        else:
            raise ValueError("Invalid corpus format.")
        return sentences


def reciprocal_rank_fusion(
    results: list[dict[str, dict[str, float]]], top_k: int, k: int = 60
) -> dict[str, dict[str, float]]:
    """
    Perform Reciprocal Rank Fusion (RRF) on multiple search result sets.

    Args:
        results: List of search result dictionaries from different search methods.
        top_k: Number of top results to return after fusion.
        k: Hyperparameter for RRF, typically set around 60.

    Returns:
        A dictionary with query IDs as keys, each mapping to a dictionary of document IDs and their fused scores.
    """
    fused_results = {}

    for query_id in results[0]:
        doc_scores = defaultdict(float)

        for result in results:
            items = list(result[query_id].items())
            scores_array = np.array([score for _, score in items])
            sorted_indices = np.argsort(-scores_array)  # Sort descending

            for rank, idx in enumerate(sorted_indices):
                doc_id = items[idx][0]
                doc_scores[doc_id] += 1.0 / (k + rank + 1)

        doc_ids, scores = zip(*doc_scores.items())
        scores = np.array(scores)
        top_indices = np.argsort(-scores)[:top_k]

        fused_results[query_id] = {doc_ids[i]: float(scores[i]) for i in top_indices}

    return fused_results
