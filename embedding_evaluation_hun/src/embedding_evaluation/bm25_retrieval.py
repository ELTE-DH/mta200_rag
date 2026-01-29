from time import sleep
from typing import Dict, Union
import logging


from beir.retrieval.search.lexical import BM25Search
from beir.retrieval.search.lexical.elastic_search import ElasticSearch
import tqdm


class ElasticSearchCustomAnalyzer(ElasticSearch):
    def create_index(self):
        """Create Elasticsearch Index"""
        logging.info(f"Creating fresh Elasticsearch-Index named - {self.index_name}")
        if isinstance(self.language, dict):
            self.analysis = self.language
            self.language = list(self.analysis["settings"]["analysis"]["analyzer"].keys())[0]
        try:
            if self.number_of_shards == "default":
                mapping = {
                    "mappings": {
                        "properties": {
                            self.title_key: {"type": "text", "analyzer": self.language},
                            self.text_key: {"type": "text", "analyzer": self.language},
                        }
                    }
                }
                if hasattr(self, "analysis"):
                    mapping["settings"] = self.analysis["settings"] #type: ignore
            else:
                mapping = {
                    "settings": {"number_of_shards": self.number_of_shards},
                    "mappings": {
                        "properties": {
                            self.title_key: {"type": "text", "analyzer": self.language},
                            self.text_key: {"type": "text", "analyzer": self.language},
                        }
                    },
                }
                if hasattr(self, "analysis"):
                    mapping["settings"]["analysis"] = self.analysis["settings"]["analysis"] #type: ignore
            self.es.indices.create(
                index=self.index_name, body=mapping, ignore=[400]
            )  # 400: IndexAlreadyExistsException

        except Exception as e:
            logging.error(f"Unable to create Index in Elastic Search. Reason: {e}")
            
    def check_language_supported(self):
        """Check Language Supported in Elasticsearch"""
        if isinstance(self.language, str):
            if self.language.lower() not in self.languages:
                raise ValueError(
                    f"Invalid Language: {self.language}, not supported by Elasticsearch. Languages Supported: \
                {self.languages}"
                )


class BM25(BM25Search):
    def __init__(
        self,
        index_name: str,
        hostname: str = "localhost",
        keys: Dict[str, str] = {"title": "title", "body": "txt"},
        language: Union[str, dict] = "english",
        batch_size: int = 128,
        timeout: int = 100,
        retry_on_timeout: bool = True,
        maxsize: int = 24,
        number_of_shards: Union[int, str] = "default",
        initialize: bool = True,
        sleep_for: int = 2,
        query2doc_passages: dict[str, list[str]] | None = None
    ):
        self.query2doc_passages = query2doc_passages
        self.results = {}
        self.batch_size = batch_size
        self.initialize = initialize
        self.sleep_for = sleep_for
        self.config = {
            "hostname": hostname,
            "index_name": index_name,
            "keys": keys,
            "timeout": timeout,
            "retry_on_timeout": retry_on_timeout,
            "maxsize": maxsize,
            "number_of_shards": number_of_shards,
            "language": language,
        }
        self.es = ElasticSearchCustomAnalyzer(self.config)
        if self.initialize:
            self.initialise()
    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        *args,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        if self.initialize:
            self.index(corpus)
            sleep(self.sleep_for)

        query_ids = list(queries.keys())
        queries_list = [queries[qid] for qid in query_ids]
        logging.info(f"Encoding {'Query2Doc' if self.query2doc_passages else ''} passages with batch size {self.batch_size}")
        if self.query2doc_passages:
            query2doc_passages: dict[str, list[str]] = self.query2doc_passages

            queries_list: list[str] = [
                queries[qid] * 5 + passage # n= 5 on the paper, don't optimize
                for qid in query_ids
                for passage in query2doc_passages[queries[qid]][:1]
            ]

        for start_idx in tqdm.trange(0, len(queries_list), self.batch_size, desc="que"):
            query_ids_batch = query_ids[start_idx : start_idx + self.batch_size]
            results = self.es.lexical_multisearch(
                texts=queries_list[start_idx : start_idx + self.batch_size],
                top_hits=top_k + 1,
            )  # Add 1 extra if query is present with documents

            for query_id, hit in zip(query_ids_batch, results):
                scores = {}
                for corpus_id, score in hit["hits"]:
                    if corpus_id != query_id:  # query doesnt return in results
                        scores[corpus_id] = score
                    self.results[query_id] = scores

        return self.results

HUNGARIAN_ANALYZER = {
  "settings": {
    "analysis": {
      "filter": {
        "hungarian_stop": {
          "type":       "stop",
          "stopwords":  "_hungarian_" 
        },
        "hungarian_keywords": {
          "type":       "keyword_marker",
          "keywords":   ["példa"] 
        },
        "hungarian_stemmer": {
          "type":       "stemmer",
          "language":   "hungarian"
        },
        "lemmagen_filter_hu": {
          "type": "lemmagen",
          "lexicon": "hu"
          }
        }
      ,
      "analyzer": {
        "rebuilt_hungarian": {
          "tokenizer":  "standard",
          "filter": [
            "lowercase",
            "hungarian_stop",
            "hungarian_keywords",
#            "hungarian_stemmer"
            "lemmagen_filter_hu"
          ]
        }
      }
    }
  }
}

