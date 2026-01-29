import heapq
from pathlib import Path
from beir.logging import LoggingHandler
import numpy as np
import argparse
import logging
import os
import json
import pandas as pd
import pickle
from typing import Dict, Literal, Mapping, Optional, cast, List 

from beir.retrieval.evaluation import EvaluateRetrieval
from beir.datasets.data_loader import GenericDataLoader
import torch

from .utils import AzureOpenAIClientDEModel, reciprocal_rank_fusion, SentenceBERT

from .bm25_retrieval import BM25, HUNGARIAN_ANALYZER

from beir.retrieval.search.base import BaseSearch
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from beir.retrieval import models

from beir.reranking.models import CrossEncoder
from beir.reranking import Rerank

logger = logging
logging.basicConfig(
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
    handlers=[LoggingHandler()],
)


class DRESWithQuery2Doc(DRES):
    def __init__(self, query2doc_passages: dict[str, list[str]], corpus_chunk_size: int = 50000, **kwargs):
        self.query2doc_passages = query2doc_passages
        super().__init__(corpus_chunk_size=corpus_chunk_size, **kwargs)

    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        score_function: str = "cos_sim",
        return_sorted: bool = False,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        if score_function not in self.score_functions:
            raise ValueError(
                f"score function: {score_function} must be either (cos_sim) for cosine similarity or (dot) for dot product"
            )
        query_ids = list(queries.keys())
        self.results = {qid: {} for qid in query_ids}

        logger.info(f"Encoding query2doc passages with batch size {self.batch_size}")
        query2doc_passages: dict[str, list[str]] = self.query2doc_passages

        passage_list: list[str] = [
            queries[qid] + "[SEP]" + query2doc_passages[queries[qid]][0]
            for qid in query_ids
        ]
        missing_qids = [qid for qid in query_ids if queries[qid] not in query2doc_passages]
        if missing_qids:
            raise ValueError(f"Query text for QIDs {missing_qids} not found in query2doc_passages keys.")
        passage_list: list[str] = []
        for qid in query_ids:
            query_text = queries[qid]
            if query_text in query2doc_passages and query2doc_passages[query_text]:
                 passage_list.append(query_text + "[SEP]" + query2doc_passages[query_text][0])
            else:
                 logger.warning(f"Query '{query_text}' (ID: {qid}) not found in query2doc_passages or has no passages. Using query text alone.")
                 passage_list.append(query_text) # Fallback to just using the query

        if len(queries) != len(passage_list):
             logger.error(f"Length mismatch: {len(queries)} queries, {len(passage_list)} passages generated.")
             raise ValueError("Mismatch between number of queries and generated passages for encoding.")


        query_embeddings: torch.Tensor = torch.tensor(self.model.encode_queries(
            passage_list,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress_bar,
            convert_to_tensor=self.convert_to_tensor,
        ))
        logger.info(f"Query embedding dimensions: {query_embeddings.shape}")
        logger.info("Sorting Corpus by document length (Longest first)...")

        corpus_ids = sorted(
            corpus,
            key=lambda k: len(corpus[k].get("title", "") + corpus[k].get("text", "")),
            reverse=True,
        )
        corpus_list = [corpus[cid] for cid in corpus_ids if corpus[cid].get("text") or corpus[cid].get("title")]
        original_corpus_ids = corpus_ids
        corpus_ids = [cid for cid in corpus_ids if corpus[cid].get("text") or corpus[cid].get("title")]


        logger.info("Encoding Corpus in batches... Warning: This might take a while!")
        logger.info(
            f"Using corpus chunk size: {self.corpus_chunk_size}"
        )
        logger.info(
            f"Scoring Function: {self.score_function_desc[score_function]} ({score_function})"
        )

        itr = range(0, len(corpus_list), self.corpus_chunk_size)

        result_heaps = {
            qid: [] for qid in query_ids
        } 
        for batch_num, corpus_start_idx in enumerate(itr):
            logger.info(f"Encoding Batch {batch_num + 1}/{len(itr)}...")
            corpus_end_idx = min(
                corpus_start_idx + self.corpus_chunk_size, len(corpus_list)
            )

            sub_corpus_embeddings = self.model.encode_corpus(
                corpus_list[corpus_start_idx:corpus_end_idx],
                batch_size=self.batch_size,
                show_progress_bar=self.show_progress_bar,
                convert_to_tensor=self.convert_to_tensor,
            )

            cos_scores = self.score_functions[score_function](
                query_embeddings, sub_corpus_embeddings
            )
            cos_scores[torch.isnan(cos_scores)] = -1

            effective_top_k = min(top_k + 1, sub_corpus_embeddings.shape[0])
            if effective_top_k <= 0:
                continue

            cos_scores_top_k_values, cos_scores_top_k_idx = torch.topk(
                cos_scores,
                k=effective_top_k, 
                dim=1,
                largest=True,
                sorted=return_sorted, 
            )
            cos_scores_top_k_values = cos_scores_top_k_values.cpu().tolist()
            cos_scores_top_k_idx = cos_scores_top_k_idx.cpu().tolist()

            for query_itr in range(len(query_embeddings)):
                query_id = query_ids[query_itr]
                for sub_corpus_id_idx, score in zip(
                    cos_scores_top_k_idx[query_itr], cos_scores_top_k_values[query_itr]
                ):
                    corpus_id = corpus_ids[corpus_start_idx + sub_corpus_id_idx]
                    score = float(score)
                    if corpus_id != query_id:
                        if len(result_heaps[query_id]) < top_k:
                            heapq.heappush(result_heaps[query_id], (score, corpus_id))
                        else:
                            heapq.heappushpop(result_heaps[query_id], (score, corpus_id))


        for qid in result_heaps:
            sorted_heap = sorted(result_heaps[qid], key=lambda x: x[0], reverse=True)
            for score, corpus_id in sorted_heap:
                self.results[qid][corpus_id] = float(score)

        return self.results


class DRESWithHyDE(DRES):
    def __init__(self, hyde_passages: dict[str, list[str]], hyde_N: int, corpus_chunk_size: int = 50000, **kwargs):
        self.hyde_passages = hyde_passages
        self.hyde_N = hyde_N
        super().__init__(corpus_chunk_size=corpus_chunk_size, **kwargs)

    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        score_function: str = "cos_sim",
        return_sorted: bool = False,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        if score_function not in self.score_functions:
            raise ValueError(
                f"score function: {score_function} must be either (cos_sim) for cosine similarity or (dot) for dot product"
            )
        query_ids = list(queries.keys())
        self.results = {qid: {} for qid in query_ids}

        logger.info(f"Encoding HyDE passages with batch size {self.batch_size}")
        hyde_passages_map: dict[str, list[str]] = self.hyde_passages
        hyde_N: int = self.hyde_N

        missing_qids = [qid for qid in query_ids if queries[qid] not in hyde_passages_map]
        if missing_qids:
            logger.warning(f"Query text for QIDs {missing_qids} not found in hyde_passages keys. These queries might be processed differently or skipped.")

        passage_list: list[str] = []
        valid_query_indices = [] 
        for idx, qid in enumerate(query_ids):
            query_text = queries[qid]
            if query_text in hyde_passages_map:
                passages_for_query = hyde_passages_map[query_text][:hyde_N]
                if passages_for_query:
                    passage_list.extend(passages_for_query)
                    valid_query_indices.append(idx)
                else:
                     logger.warning(f"No HyDE passages found for query '{query_text}' (ID: {qid}). Skipping HyDE for this query.")
            else:
                pass

        if not passage_list:
             logger.error("No HyDE passages could be collected for any query.")
             return self.results

        num_valid_queries = len(valid_query_indices)
        expected_passages = num_valid_queries * hyde_N 

        actual_passage_count = 0
        processed_passage_list = []
        temp_valid_query_indices = []
        current_passage_idx = 0
        for idx in valid_query_indices:
            qid = query_ids[idx]
            query_text = queries[qid]
            passages_for_query = hyde_passages_map[query_text][:hyde_N]
            if passages_for_query:
                num_passages = len(passages_for_query)
                actual_passage_count += num_passages
                processed_passage_list.extend(passages_for_query)
                temp_valid_query_indices.append(idx)
            else:

                logger.warning(f"Query ID {qid} was marked valid but generated no passages.")


        valid_query_indices = temp_valid_query_indices
        num_valid_queries = len(valid_query_indices)
        passage_list = processed_passage_list

        if actual_passage_count != len(passage_list):
             raise ValueError(f"Internal logic error: Mismatch in passage counts ({actual_passage_count} vs {len(passage_list)})")

        if not passage_list:
             logger.error("No passages generated after filtering. Cannot proceed with HyDE encoding.")
             return self.results


        logger.info(f"Encoding {len(passage_list)} HyDE passages for {num_valid_queries} queries.")

        all_hyde_embeddings: torch.Tensor = torch.tensor(self.model.encode_corpus(
            passage_list,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress_bar,
            convert_to_tensor=self.convert_to_tensor,
        ))

        query_embeddings_list = []
        start_idx = 0
        for idx in valid_query_indices:
            qid = query_ids[idx]
            query_text = queries[qid]
            num_passages_for_this_query = len(hyde_passages_map[query_text][:hyde_N])
            if num_passages_for_this_query > 0:
                end_idx = start_idx + num_passages_for_this_query
                query_avg_embedding = all_hyde_embeddings[start_idx:end_idx].mean(dim=0)
                query_embeddings_list.append(query_avg_embedding)
                start_idx = end_idx

        if not query_embeddings_list:
            logger.error("No query embeddings could be generated from HyDE passages.")
            return self.results

        query_embeddings = torch.stack(query_embeddings_list)
        valid_query_ids = [query_ids[i] for i in valid_query_indices] # IDs corresponding to embeddings


        logger.info(f"Generated HyDE Query embedding dimensions: {query_embeddings.shape} for {len(valid_query_ids)} queries.")
        logger.info("Sorting Corpus by document length (Longest first)...")

        corpus_ids = sorted(
            corpus,
            key=lambda k: len(corpus[k].get("title", "") + corpus[k].get("text", "")),
            reverse=True,
        )
        corpus_list = [corpus[cid] for cid in corpus_ids if corpus[cid].get("text") or corpus[cid].get("title")]
        corpus_ids = [cid for cid in corpus_ids if corpus[cid].get("text") or corpus[cid].get("title")]

        logger.info("Encoding Corpus in batches... Warning: This might take a while!")
        logger.info(
            f"Using corpus chunk size: {self.corpus_chunk_size}" # Log the chunk size being used
        )
        logger.info(
            f"Scoring Function: {self.score_function_desc[score_function]} ({score_function})"
        )

        itr = range(0, len(corpus_list), self.corpus_chunk_size)

        result_heaps = {qid: [] for qid in valid_query_ids}

        for batch_num, corpus_start_idx in enumerate(itr):
            logger.info(f"Encoding Batch {batch_num + 1}/{len(itr)}...")
            corpus_end_idx = min(
                corpus_start_idx + self.corpus_chunk_size, len(corpus_list)
            )

            # Encode chunk of corpus
            sub_corpus_embeddings = torch.tensor(self.model.encode_corpus(
                corpus_list[corpus_start_idx:corpus_end_idx],
                batch_size=self.batch_size, # Encoding batch size
                show_progress_bar=self.show_progress_bar,
                convert_to_tensor=self.convert_to_tensor,
            ))

            # Compute similarities
            if sub_corpus_embeddings.nelement() == 0: # Check if chunk is empty
                continue
            cos_scores = self.score_functions[score_function](
                query_embeddings, sub_corpus_embeddings
            )
            cos_scores[torch.isnan(cos_scores)] = -1

            # Get top-k values
            effective_top_k = min(top_k + 1, sub_corpus_embeddings.shape[0])
            if effective_top_k <= 0:
                continue

            cos_scores_top_k_values, cos_scores_top_k_idx = torch.topk(
                cos_scores,
                k=effective_top_k,
                dim=1,
                largest=True,
                sorted=return_sorted, # Use parameter
            )
            cos_scores_top_k_values = cos_scores_top_k_values.cpu().tolist()
            cos_scores_top_k_idx = cos_scores_top_k_idx.cpu().tolist()

            # Process results for the valid queries
            for query_itr in range(len(query_embeddings)): # Iterate through generated embeddings
                query_id = valid_query_ids[query_itr] # Get the corresponding original query ID
                for sub_corpus_id_idx, score in zip(
                    cos_scores_top_k_idx[query_itr], cos_scores_top_k_values[query_itr]
                ):
                    corpus_id = corpus_ids[corpus_start_idx + sub_corpus_id_idx]
                    score = float(score) # Ensure score is float
                    if corpus_id != query_id:
                        if len(result_heaps[query_id]) < top_k:
                            heapq.heappush(result_heaps[query_id], (score, corpus_id))
                        else:
                            heapq.heappushpop(result_heaps[query_id], (score, corpus_id))


        for qid in valid_query_ids:
            sorted_heap = sorted(result_heaps[qid], key=lambda x: x[0], reverse=True)
            for score, corpus_id in sorted_heap:
                 self.results[qid][corpus_id] = float(score) # Ensure score is float

        for qid in query_ids:
            if qid not in self.results:
                self.results[qid] = {}

        return self.results


class HybridSearcher(BaseSearch):
    def __init__(
        self,
        searcher1: BaseSearch,
        searcher2: BaseSearch,
        rrf_k: int = 60,
    ):
        self.searcher1 = searcher1
        self.searcher2 = searcher2
        self.rrf_k = rrf_k
        self.model = getattr(searcher1, 'model', None) or getattr(searcher2, 'model', None)


    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        score_function: Optional[str] = "cos_sim", # Added score_function, though RRF handles scores
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        logger.info("Performing search with Searcher 1...")
        s1_kwargs = kwargs.copy()
        if hasattr(self.searcher1, 'search') and 'score_function' in self.searcher1.search.__code__.co_varnames:
             s1_kwargs['score_function'] = score_function
        results1 = self.searcher1.search(corpus, queries, top_k, **s1_kwargs)

        logger.info("Performing search with Searcher 2...")
        s2_kwargs = kwargs.copy()
        if hasattr(self.searcher2, 'search') and 'score_function' in self.searcher2.search.__code__.co_varnames:
            s2_kwargs['score_function'] = score_function
        results2 = self.searcher2.search(corpus, queries, top_k, **s2_kwargs)

        logger.info(f"Fusing results using Reciprocal Rank Fusion (k={self.rrf_k})...")
        all_query_ids = set(results1.keys()) | set(results2.keys())
        final_results1 = {qid: results1.get(qid, {}) for qid in all_query_ids}
        final_results2 = {qid: results2.get(qid, {}) for qid in all_query_ids}


        fused_results = reciprocal_rank_fusion(
            [final_results1, final_results2], top_k=top_k, k=self.rrf_k
        )
        return fused_results


def perform_retrieval(
    searcher: BaseSearch,
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    top_k: int = 1000,
    score_function: str = "cos_sim", # Added score_function argument
) -> Dict[str, Dict[str, float]]:
    logger.info(f"Performing retrieval with top_k={top_k}...")

    search_kwargs = {}
    if hasattr(searcher, 'search') and 'score_function' in searcher.search.__code__.co_varnames:
         search_kwargs['score_function'] = score_function

    results = searcher.search(corpus, queries, top_k=top_k, **search_kwargs)
    logger.info("Retrieval complete.")
    return results


def evaluate_retrieval(
    results: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
    k_values: Optional[List[int]] = None, # Use List from typing
    score_function: str = "cos_sim", # Added score_function
) -> dict:
    if k_values is None:
        k_values = [1, 3, 4, 5, 10, 100, 300, 1000] # Added 100

    logger.info(f"Evaluating retrieval results. Score function used for DRES/cos_sim based models: {score_function}")
    logger.info(f"Evaluating with k values: {k_values}")

    valid_sf = ["cos_sim", "dot"]
    if score_function not in valid_sf:
         logger.warning(f"Invalid score_function '{score_function}' passed to evaluate_retrieval. Defaulting to 'cos_sim'.")
         score_function = "cos_sim"


    retriever = EvaluateRetrieval(k_values=k_values, score_function=score_function) # Pass score_function here

    ndcg, _map, recall, precision = retriever.evaluate(
        qrels, results, k_values, ignore_identical_ids=False # Ensure ignore_identical_ids is False if queries might be in corpus
    )
    mrr: dict[str, float] = cast(
        dict[str, float],
        EvaluateRetrieval.evaluate_custom(qrels, results, k_values, metric="mrr@k") # Use class method if available
    )

    metrics = {
        "NDCG": ndcg,
        "MAP": _map,
        "Recall": recall,
        "Precision": precision,
        "MRR": mrr, 
    }
    logger.info("Evaluation complete.")

    return metrics


def run_evaluation(
    searcher: BaseSearch,
    corpus: Dict[str, Dict[str, str]], # Pass corpus explicitly
    queries: Dict[str, str],        # Pass queries explicitly
    qrels: Dict[str, Dict[str, int]],          # Pass qrels explicitly
    top_k: int = 1000,
    score_function: str = "cos_sim", # Pass score_function
    reranker_model_name: Optional[str] = None,
    rerank_k: Optional[int] = None,
    reranker_batch_size: int = 64, # Add batch size for reranker
) -> dict:
    # 1. Initial Retrieval
    results = perform_retrieval(searcher, corpus, queries, top_k=top_k, score_function=score_function)

    eval_model = getattr(searcher, 'model', searcher) # Prioritize embedded model if exists
    del eval_model
    
    if reranker_model_name and rerank_k and rerank_k > 0:
        logger.info(f"Reranking top {rerank_k} results using {reranker_model_name}...")

        cross_encoder = CrossEncoder(reranker_model_name, max_length=1024, trust_remote_code=True, model_kwargs={"torch_dtype": torch.bfloat16}) # max_length is important for CE

        reranker = Rerank(cross_encoder, batch_size=reranker_batch_size) # Use configurable batch size
        reranked_results = reranker.rerank(corpus, queries, results, top_k=rerank_k)
        logger.info("Reranking complete.")
        final_results = reranked_results
    else:
        logger.info("No reranking performed.")
        final_results = results

    metrics = evaluate_retrieval(
        results=final_results,
        qrels=qrels,
        score_function=score_function, # Pass score function for evaluator setup
        k_values=list(filter(lambda x: x <= rerank_k if rerank_k else 1000, [1,2,3,4,5,10,25,50,100,200,300,1000]))

    )
    return metrics


def prepare_and_run(
    bm25: bool,
    sentence_transformers: Optional[str],
    query2doc_mode: Literal["both", "bm25", "dense"] | None,
    openai_model: str | None,
    dataset_path: str,
    dataset_name: str,
    output_dir: str,
    k: int, # RRF k
    hyde: Optional[str],
    hyde_N: Optional[int],
    query2doc: str | None,
    corpus_chunk_size: int,
    reranker_model: Optional[str],
    rerank_k: Optional[int],
    top_k_retrieval: int = 1000,
):
    corpus_path = os.path.join(dataset_path, "corpus.jsonl")
    query_path = os.path.join(dataset_path, "questions.jsonl")
    qrels_path = os.path.join(dataset_path, "qrel.tsv")

    # --- Data Loading ---
    # Check if files exist before loading
    if not Path(corpus_path).is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    if not Path(query_path).is_file():
         raise FileNotFoundError(f"Query file not found: {query_path}")
    # Qrels might be optional depending on the goal (e.g., just inference)
    qrels_exist = Path(qrels_path).is_file()
    if not qrels_exist:
        logger.warning(f"Qrels file not found: {qrels_path}. Evaluation will be skipped.")
        qrels = {} # Set qrels to empty if not found
        # Ensure evaluation code handles empty qrels gracefully or skip evaluation call


    logger.info("Loading data...")
    # BEIR GenericDataLoader requires qrels file path, handle case where it doesn't exist
    loader = GenericDataLoader(
        corpus_file=corpus_path,
        query_file=query_path,
        qrels_file=qrels_path
    )

    corpus, queries, qrels = loader.load_custom()

    logger.info(f"Loaded {len(corpus)} corpus documents, {len(queries)} queries.")
    if qrels:
        logger.info(f"Loaded {len(qrels)} query relevance sets.")


    bm25_index_name = f"{dataset_name.lower()}_bm25_index" # Make index name more specific

    searcher: BaseSearch
    dense_model: Optional[SentenceBERT | AzureOpenAIClientDEModel] = None # Store the dense model instance
    searcher_type = "" # Initialize searcher_type

    # --- Determine Dense Model ---
    if openai_model:
        logger.info(f"Using OpenAI model: {openai_model}")
        dense_model = AzureOpenAIClientDEModel(openai_model)
        model_name_part = f"openai-{openai_model}"
    elif sentence_transformers:
        logger.info(f"Using SentenceTransformer model: {sentence_transformers}")
        dense_model = SentenceBERT(sentence_transformers, prompts={"query": "query: ", "passage": "passage: "} if sentence_transformers == "intfloat/multilingual-e5-large" else {}, trust_remote_code=True, batch_size=32)
        # Sanitize model name for filename
        model_name_part = f"{sentence_transformers.replace('/', '|').replace('-','_')}"
    else:
        model_name_part = "NA" # No dense model


    # --- Configure Searcher ---
    if bm25 and dense_model:
        searcher_type ="hybrid"
        query2doc_passages_bm25 = None
        query2doc_passages_dense = None

        # Load query2doc passages if specified for bm25 or both
        if query2doc and (query2doc_mode == "both" or query2doc_mode == "bm25"):
            logger.info(f"Loading Query2Doc passages for BM25 from: {query2doc}")
            with open(query2doc, "rb") as fp:
                query2doc_passages_bm25 = pickle.load(fp)
            searcher_type += "_q2d_bm25"

        # Load query2doc passages if specified for dense or both
        if query2doc and (query2doc_mode == "both" or query2doc_mode == "dense"):
             logger.info(f"Loading Query2Doc passages for Dense from: {query2doc}")
             with open(query2doc, "rb") as fp:
                 query2doc_passages_dense = pickle.load(fp)
             # Adjust searcher_type if dense is also using q2d
             if searcher_type.endswith("hybrid_q2d_bm25"):
                  searcher_type = searcher_type.replace("q2d_bm25", "q2d_both")
             else:
                  searcher_type += f"_q2d_dense"


        logger.info("Initializing BM25 searcher for hybrid mode...")
        # Check hostname reachability? Add basic check/warning?
        try:
             bm25_searcher = BM25(
                 index_name=bm25_index_name,
                 hostname="http://localhost:9200", # Make configurable?
                 language=HUNGARIAN_ANALYZER, # Make configurable?
                 initialize=True, # Assume we need to initialize/check index
                 query2doc_passages=query2doc_passages_bm25,
             )
        except Exception as e:
             logger.error(f"Failed to initialize BM25 searcher: {e}")
             raise # Reraise the exception

        logger.info("Initializing Dense searcher for hybrid mode...")
        if query2doc_passages_dense:
            dense_searcher = DRESWithQuery2Doc(
                model=dense_model,
                batch_size=32, # Make configurable?
                corpus_chunk_size=corpus_chunk_size,
                query2doc_passages=query2doc_passages_dense
            )
        # Add HyDE handling for dense part of hybrid? (Currently not supported in this logic branch)
        # elif hyde: -> This needs to be added if HyDE should apply to dense in hybrid
        else:
            dense_searcher = DRES(
                model=dense_model,
                batch_size=32, # Make configurable?
                corpus_chunk_size=corpus_chunk_size,
            )
        searcher_type += f"_{model_name_part}".replace("-", "_")
        searcher = HybridSearcher(bm25_searcher, dense_searcher, rrf_k=k)

    elif bm25:
        searcher_type = "bm25"
        query2doc_passages = None
        if query2doc:
            logger.info(f"Loading Query2Doc passages for BM25 from: {query2doc}")
            with open(query2doc, "rb") as fp:
                query2doc_passages = pickle.load(fp)
            searcher_type = "bm25_query2doc"

        logger.info("Initializing BM25 searcher...")
        try:
             searcher = BM25(
                 index_name=bm25_index_name,
                 hostname="http://localhost:9200",
                 language=HUNGARIAN_ANALYZER,
                 initialize=True,
                 query2doc_passages=query2doc_passages,
             )
        except Exception as e:
             logger.error(f"Failed to initialize BM25 searcher: {e}")
             raise

    elif dense_model:
        searcher_type = f"dense_{model_name_part}" # Start with base dense type
        if hyde:
            logger.info(f"Loading HyDE passages from: {hyde}")
            with open(hyde, "rb") as fp:
                hyde_passages = pickle.load(fp)
            hyde_N = hyde_N if hyde_N else 7 # Default N for HyDE
            logger.info(f"Initializing Dense searcher with HyDE (N={hyde_N})...")
            searcher = DRESWithHyDE(
                hyde_passages=hyde_passages,
                hyde_N=hyde_N,
                model=dense_model,
                batch_size=32,
                corpus_chunk_size=corpus_chunk_size,
            )
            searcher_type = f"dense_hyde{hyde_N}_{model_name_part}"
        elif query2doc:
            # Query2Doc for dense only mode
            logger.info(f"Loading Query2Doc passages for Dense from: {query2doc}")
            with open(query2doc, "rb") as fp:
                query2doc_passages = pickle.load(fp)
            logger.info("Initializing Dense searcher with Query2Doc...")
            searcher = DRESWithQuery2Doc(
                query2doc_passages=query2doc_passages,
                model=dense_model,
                batch_size=32,
                corpus_chunk_size=corpus_chunk_size,
            )
            searcher_type = f"dense_query2doc_{model_name_part}"
        else:
            # Plain Dense searcher
            logger.info("Initializing Dense searcher...")
            searcher = DRES(
                model=dense_model,
                batch_size=32, # Make configurable?
                corpus_chunk_size=corpus_chunk_size,
            )
            # searcher_type remains f"dense-{model_name_part}"

    else:
        raise ValueError(
            "You must specify at least one searcher (BM25, SentenceTransformers, or OpenAI)"
        )

    # --- Append Reranker Info to searcher_type ---
    if reranker_model and rerank_k and rerank_k > 0:
        sanitized_reranker_name = reranker_model.replace('/', '|').replace("-", "_")
        searcher_type += f"_reranker_{sanitized_reranker_name}_top{rerank_k}"
        logger.info(f"Reranking enabled: {reranker_model} (top {rerank_k})")


    # --- Prepare Output Path ---
    os.makedirs(output_dir, exist_ok=True)
    # Construct filename using the final searcher_type
    output_file_name = f"{searcher_type}-{dataset_name}.json".replace(":", "_")
    output_path = Path(output_dir) / output_file_name


    # --- Check if results already exist ---
    if output_path.exists():
        logger.info(f"Evaluation results already exist: {output_path}")
        return # Skip computation


    # --- Run Evaluation if Qrels Exist ---
    if not qrels:
         logger.warning("Skipping evaluation run because qrels file was not found or loaded.")
         # Optionally, save empty metrics or just return
         metrics = {"Note": "Evaluation skipped due to missing qrels."}
    else:
         logger.info(f"Starting evaluation run for configuration: {searcher_type}")
         # Pass all necessary components to run_evaluation
         metrics = run_evaluation(
             searcher=searcher,
             corpus=corpus,
             queries=queries,
             qrels=qrels,
             top_k=top_k_retrieval, # Use the specified top_k for retrieval
             score_function="cos_sim", # Or make configurable, default cos_sim for dense
             reranker_model_name=reranker_model,
             rerank_k=rerank_k,
             # reranker_batch_size can be added if made configurable
         )


    # --- Save Metrics ---
    logger.info(f"Saving metrics to: {output_path}")
    with open(output_path, "w") as out_file:
        # Convert numpy types to native Python types for JSON serialization
        metrics_serializable = json.loads(json.dumps(metrics, default=lambda o: o.item() if isinstance(o, np.generic) else o.__dict__))
        json.dump(metrics_serializable, out_file, indent=4)


    # --- Save Hyperparameters ---
    hyperparams = {
        "searcher_type": searcher_type,
        "bm25_enabled": bm25,
        "sentence_transformer_model": sentence_transformers,
        "openai_model": openai_model,
        "dataset_name": dataset_name,
        "rrf_k": k if "hybrid" in searcher_type else None,
        "hyde_path": hyde,
        "hyde_N": hyde_N if hyde_N else None,
        "query2doc_path": query2doc,
        "query2doc_mode": query2doc_mode,
        "corpus_chunk_size": corpus_chunk_size,
        "reranker_model": reranker_model,
        "rerank_k": rerank_k,
        "top_k_retrieval": top_k_retrieval,
    }
    # Filter out None values for cleaner output
    hyperparams = {k: v for k, v in hyperparams.items() if v is not None}

    hyperparams_file_name = f"{searcher_type}-{dataset_name}-hyperparams.json".replace(
        "/", "|"
    ).replace(":", "_")
    hyperparams_path = Path(output_dir) / hyperparams_file_name

    logger.info(f"Saving hyperparameters to: {hyperparams_path}")
    with open(hyperparams_path, "w") as hp_file:
        json.dump(hyperparams, hp_file, indent=4)

    logger.info("Finished processing configuration.")


def main():
    parser = argparse.ArgumentParser(description="Run BEIR retrieval evaluation with various configurations.")

    # Searcher Selection
    parser.add_argument("--bm25", action="store_true", help="Use BM25 searcher (requires running OpenSearch/Elasticsearch).")
    parser.add_argument("--sentence_transformers", type=str, default=None, metavar="MODEL_NAME", help="SentenceTransformers bi-encoder model name or path.")
    parser.add_argument("--openai", type=str, default=None, metavar="DEPLOYMENT_NAME", help="Azure OpenAI deployment name for embeddings.")

    # Dataset Arguments
    parser.add_argument("--dataset_path", type=str, required=True, metavar="PATH", help="Path to the directory containing corpus.jsonl, questions.jsonl, qrel.tsv.")
    parser.add_argument("--dataset_name", type=str, required=True, metavar="NAME", help="Name of the dataset (used for index names and output files).")
    parser.add_argument("--output_dir", type=str, required=True, metavar="PATH", help="Directory to save evaluation results and hyperparameters.")

    # Retrieval & Fusion Parameters
    parser.add_argument("--top_k_retrieval", type=int, default=1000, metavar="K", help="Number of documents to retrieve in the initial search step.")
    parser.add_argument("--k", type=int, default=60, metavar="RRF_K", help="Reciprocal Rank Fusion parameter 'k' for hybrid search.")
    parser.add_argument("--corpus_chunk_size", type=int, default=50000, metavar="SIZE", help="Batch size for encoding corpus chunks during dense search.")

    # Query Augmentation: HyDE
    parser.add_argument("--hyde", type=str, default=None, metavar="PICKLE_PATH", help="Path to HyDE generated passages dictionary (pickle file).")
    parser.add_argument("--hyde_N", type=int, default=None, metavar="N", help="Number of HyDE passages to use per query (default: 7 if --hyde is used).")

    # Query Augmentation: Query2Doc
    parser.add_argument("--query2doc", type=str, default=None, metavar="PICKLE_PATH", help="Path to Query2Doc passages dictionary (pickle file). Applies to *both* BM25 and Dense if --query2doc_mode is 'both' or not specified.")
    parser.add_argument("--query2doc_bm25", action='store_true', help="Apply Query2Doc *only* to BM25 searcher (requires --query2doc path).")
    parser.add_argument("--query2doc_dense", action='store_true', help="Apply Query2Doc *only* to Dense searcher (requires --query2doc path).")

    # Reranking Parameters
    parser.add_argument("--reranker_model", type=str, default=None, metavar="MODEL_NAME", help="CrossEncoder model name or path for reranking (e.g., 'cross-encoder/ms-marco-MiniLM-L-6-v2').")
    parser.add_argument("--rerank_k", type=int, default=None, metavar="K", help="Number of top results from initial retrieval to rerank with the cross-encoder.")

    args = parser.parse_args()

    # --- Argument Validation and Logic ---
    if not args.bm25 and not args.sentence_transformers and not args.openai:
        parser.error("No searcher specified. Please enable --bm25 or provide --sentence_transformers or --openai.")

    if args.hyde and args.query2doc:
        parser.error("Cannot use both --hyde and --query2doc simultaneously for dense searcher.")
    if args.query2doc and not (args.query2doc_bm25 or args.query2doc_dense):
         query2doc_mode = "both" # Default to both if path provided but no specific mode
         query2doc_path = args.query2doc
    elif args.query2doc_bm25 and args.query2doc_dense:
         parser.error("Cannot specify both --query2doc_bm25 and --query2doc_dense. Use --query2doc for both or neither specific flag.")
    elif args.query2doc_bm25:
         if not args.query2doc: parser.error("--query2doc_bm25 requires --query2doc path.")
         if not args.bm25: parser.error("--query2doc_bm25 requires --bm25 to be enabled.")
         query2doc_mode = "bm25"
         query2doc_path = args.query2doc
    elif args.query2doc_dense:
         if not args.query2doc: parser.error("--query2doc_dense requires --query2doc path.")
         if not (args.sentence_transformers or args.openai): parser.error("--query2doc_dense requires a dense model (--sentence_transformers or --openai).")
         query2doc_mode = "dense"
         query2doc_path = args.query2doc
    else:
         # No query2doc specified or only --query2doc path without mode flags (handled by default 'both')
         query2doc_mode = None
         query2doc_path = None # Ensure path is None if mode is None

    if args.reranker_model and not args.rerank_k:
        parser.error("--reranker_model requires --rerank_k to be specified.")
    if args.rerank_k and not args.reranker_model:
        logger.warning("--rerank_k specified without --reranker_model. Reranking will not be performed.")
        # Set rerank_k to None to disable reranking if model is missing
        args.rerank_k = None


    # --- Call the main processing function ---
    prepare_and_run(
        bm25=args.bm25,
        sentence_transformers=args.sentence_transformers,
        openai_model=args.openai,
        dataset_path=args.dataset_path,
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        k=args.k, # RRF k
        hyde=args.hyde,
        hyde_N=args.hyde_N,
        query2doc=query2doc_path, # Pass the determined path
        query2doc_mode=query2doc_mode, # Pass the determined mode
        corpus_chunk_size=args.corpus_chunk_size,
        reranker_model=args.reranker_model,
        rerank_k=args.rerank_k,
        top_k_retrieval=args.top_k_retrieval
    )


if __name__ == "__main__":
    main()
