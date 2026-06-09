# 知识图谱查询节点

from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING

from shopkeeper_brain.knowledge.processor.import_process.nodes.base import BaseNode
from shopkeeper_brain.knowledge.utils.llm_util import get_llm_client
from shopkeeper_brain.knowledge.utils.embedding_util import get_bge_m3_model, generate_hybrid_embeddings
from shopkeeper_brain.knowledge.prompts.prompt import KNOWLEDGE_GRAPH_SYSTEM_PROMPT
from langchain_core.messages import SystemMessage, HumanMessage

if TYPE_CHECKING:
    from shopkeeper_brain.knowledge.processor.query_process.main_graph import QueryGraphState


# =============================================================================
# 异常类
# =============================================================================

class StateFieldError(Exception):
    def __init__(self, node_name: str, field_name: str, expected_type: str):
        msg = f"[{node_name}] 字段 '{field_name}' 类型错误，期望 {expected_type}"
        super().__init__(msg)
        self.node_name = node_name
        self.field_name = field_name
        self.expected_type = expected_type


# =============================================================================
# 数据结构
# =============================================================================

class ItemEntityPair:
    def __init__(self, item_name: str, entity_name: str, description: str = ""):
        self.item_name = item_name
        self.entity_name = entity_name
        self.description = description

    def __repr__(self):
        return f"ItemEntityPair({self.item_name}, {self.entity_name})"


class EntitySeedNode:
    def __init__(
        self,
        node_id: str,
        name: str,
        label: str,
        item_name: str,
        source_chunk_id: str = "",
        weight: float = 1.0,
    ):
        self.node_id = node_id
        self.name = name
        self.label = label
        self.item_name = item_name
        self.source_chunk_id = source_chunk_id
        self.weight = weight

    def __repr__(self):
        return f"EntitySeedNode({self.name}, label={self.label}, weight={self.weight})"


class OneHopRelation:
    def __init__(
        self,
        head_name: str,
        head_label: str,
        rel_type: str,
        tail_name: str,
        tail_label: str,
        item_name: str,
        chunk_ids: List[str],
    ):
        self.head_name = head_name
        self.head_label = head_label
        self.rel_type = rel_type
        self.tail_name = tail_name
        self.tail_label = tail_label
        self.item_name = item_name
        self.chunk_ids = chunk_ids

    def __repr__(self):
        return f"OneHopRelation({self.head_name} -[{self.rel_type}]-> {self.tail_name})"


# =============================================================================
# KG 配置
# =============================================================================

class _KgQueryConfig:
    DEFAULT_ENTITY_MATCH_THRESHOLD = 0.5
    DEFAULT_KG_MAX_SEED_CANDIDATES = 5
    DEFAULT_KG_MAX_TOTAL_SEEDS = 20
    DEFAULT_KG_MAX_TRIPLES_PER_SEED = 10
    DEFAULT_KG_MAX_TOTAL_TRIPLES = 100
    DEFAULT_KG_MAX_TOTAL_CHUNKS = 20

    def __init__(self, **kwargs):
        import os
        self.milvus_url = kwargs.get("milvus_url") or os.getenv("MILVUS_URL", "http://localhost:19530")
        self.entity_name_collection = kwargs.get("entity_name_collection") or os.getenv("ENTITY_NAME_COLLECTION", "entity_name_collection")
        self.chunks_collection = kwargs.get("chunks_collection") or os.getenv("CHUNKS_COLLECTION", "chunks_collection")
        self.neo4j_database = kwargs.get("neo4j_database") or os.getenv("NEO4J_DATABASE", "neo4j")
        self.entity_match_threshold = float(kwargs.get("entity_match_threshold") or os.getenv("ENTITY_MATCH_THRESHOLD", "0.5"))
        self.kg_max_seed_candidates = int(kwargs.get("kg_max_seed_candidates") or os.getenv("KG_MAX_SEED_CANDIDATES", "5"))
        self.kg_max_total_seeds = int(kwargs.get("kg_max_total_seeds") or os.getenv("KG_MAX_TOTAL_SEEDS", "20"))
        self.kg_max_triples_per_seed = int(kwargs.get("kg_max_triples_per_seed") or os.getenv("KG_MAX_TRIPLES_PER_SEED", "10"))
        self.kg_max_total_triples = int(kwargs.get("kg_max_total_triples") or os.getenv("KG_MAX_TOTAL_TRIPLES", "100"))
        self.kg_max_total_chunks = int(kwargs.get("kg_max_total_chunks") or os.getenv("KG_MAX_TOTAL_CHUNKS", "20"))

    def get(self, key, default=None):
        return getattr(self, key, default)


def _get_kg_config() -> _KgQueryConfig:
    return _KgQueryConfig()


# =============================================================================
# KG 提示词
# =============================================================================

ENTITY_EXTRACT_SYSTEM_PROMPT = """从用户问题中提取与商品/设备相关的关键实体名称。

要求：
- 只提取产品名称、型号、部件、功能、操作步骤、注意事项等实体
- 实体名称不超过15个字
- 只返回实体名称列表，不要解释

返回 JSON 格式：
{{"entities": ["实体1", "实体2", ...]}}
"""

_ENTITY_ALIGN_SYSTEM_PROMPT = """你是实体对齐专家。给定商品名和候选实体列表，请判断每个实体是否与该商品相关。

相关性判断标准：
- 相关：实体与商品的功能、操作、部件、注意事项等相关
- 不相关：实体与商品无关或过于宽泛

返回 JSON 格式：
[
    {{"entity": "实体名", "relevant": true/false, "reason": "简短原因"}}
]
"""


# =============================================================================
# 辅助函数
# =============================================================================

def _clean_parse_llm_content(raw: str) -> List[str]:
    """解析 LLM 返回的 JSON，提取实体名称列表"""
    if not raw:
        return []
    text = raw.strip()
    # 去掉 markdown 代码围栏
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(e).strip() for e in parsed if e]
        if isinstance(parsed, dict) and "entities" in parsed:
            entities = parsed["entities"]
            if isinstance(entities, list):
                result = []
                for e in entities:
                    if isinstance(e, str):
                        result.append(e.strip())
                    elif isinstance(e, dict) and e.get("name"):
                        result.append(str(e.get("name", "")).strip())
                return result
    except json.JSONDecodeError:
        pass
    # 降级：按换行/逗号分隔
    items = re.split(r"[\n,，]", text)
    return [s.strip() for s in items if s.strip()]


def _build_item_entity_pairs(aligned_entities_info: List[Dict]) -> List[ItemEntityPair]:
    pairs = []
    for el in aligned_entities_info:
        pairs.append(ItemEntityPair(
            item_name=str(el.get("item_name", "")),
            entity_name=str(el.get("entity", "")),
            description=str(el.get("description", "")),
        ))
    return pairs


def _one_hop_relations_to_texts(relations: List[OneHopRelation]) -> List[str]:
    return [
        f"【{rel.head_name}】——[{rel.rel_type}]——>【{rel.tail_name}】"
        for rel in relations
    ]


# =============================================================================
# 组件 1：实体抽取器
# =============================================================================

class _EntityExtractor:
    """使用 LLM 从用户问题中提取实体名称"""

    def __init__(self):
        self.logger = logging.getLogger("kg.extractor")

    def extract(self, user_query: str) -> List[str]:
        if not user_query or not user_query.strip():
            return []

        try:
            llm_client = get_llm_client(json_mode=True)
            system_prompt = ENTITY_EXTRACT_SYSTEM_PROMPT.format(MAX_ENTITY_NAME_LENGTH=15)
            response = llm_client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"用户问题:{user_query}")
            ])
            raw_content = response.content
            self.logger.info(f"[诊断-实体抽取] LLM响应内容: {raw_content}")
            self.logger.info(f"LLM 原始返回长度: {len(raw_content)}")
            entities = _clean_parse_llm_content(raw_content)
            if not entities:
                self.logger.warning(
                    f"[诊断-实体抽取] 未能从查询中提取到任何实体。"
                    f"原始返回内容: {raw_content[:200]}..."
                )
            else:
                self.logger.info(f"[诊断-实体抽取] 成功提取 {len(entities)} 个实体: {entities}")
            return entities
        except Exception as e:
            logging.getLogger("kg.extractor").warning(f"LLM 实体抽取失败: {e}")
            return []


# =============================================================================
# 组件 2：实体对齐器
# =============================================================================

class _EntityAligner:
    """将 LLM 提取的实体名与 Milvus 中存储的真实实体名对齐"""

    def __init__(self, collection_name: str = ""):
        import os
        self.collection_name = collection_name or os.getenv("ENTITY_NAME_COLLECTION", "entity_name_collection")
        self.milvus_url = os.getenv("MILVUS_URL", "http://localhost:19530")
        self.logger = logging.getLogger("kg.aligner")

    def align(self, entity_names: List[str], item_names: List[str]) -> Dict[str, Any]:
        if not entity_names or not item_names:
            self.logger.warning(
                f"[诊断-实体对齐] 输入为空 - entity_names: {entity_names}, item_names: {item_names}"
            )
            return {"entities_aligned_name": [], "entities_aligned_elements": []}

        self.logger.info(f"[诊断-实体对齐] 开始对齐 {len(entity_names)} 个实体 x {len(item_names)} 个商品")

        aligned_name: List[str] = []
        aligned_elements: List[Dict[str, Any]] = []

        embedding_model = get_bge_m3_model()

        all_search_results: List[Dict] = []  # 收集所有搜索结果用于诊断

        for entity_name in entity_names:
            # 向量化当前实体
            embeddings = generate_hybrid_embeddings([entity_name])
            dense_vec = embeddings.get("dense", [None])[0]
            sparse_vec = embeddings.get("sparse", [{}])[0]

            if dense_vec is None:
                self.logger.warning(f"[诊断-实体对齐] 实体 '{entity_name}' 向量化失败，跳过")
                all_search_results.append({
                    "entity_name": entity_name,
                    "status": "embedding_failed",
                    "item_results": []
                })
                continue

            # 混合搜索：对每个 item_name 分别搜索
            item_best: List[Tuple[float, str, str]] = []  # (score, aligned_name, item_name)
            entity_item_results: List[Dict] = []  # 当前实体在各个 item 下的搜索结果

            for item_name in item_names:
                hits = self._hybrid_search(dense_vec, sparse_vec, item_name, limit=5)
                item_search_record = {
                    "item_name": item_name,
                    "hits_count": len(hits),
                    "top_hit": hits[0] if hits else None,
                }
                entity_item_results.append(item_search_record)

                if hits:
                    self.logger.info(
                        f"[诊断-实体对齐] 实体 '{entity_name}' 在商品 '{item_name}' 中搜索到 "
                        f"{len(hits)} 个候选"
                    )
                    # 收集所有通过阈值的候选
                    for score, aligned in hits:
                        if score >= 0.5:
                            item_best.append((score, aligned, item_name))
                            self.logger.info(
                                f"[诊断-实体对齐] ✓ 实体 '{entity_name}' 通过阈值 (score={score:.3f} >= 0.5), "
                                f"对齐为 '{aligned}' (商品: {item_name})"
                            )
                        else:
                            self.logger.debug(
                                f"[诊断-实体对齐] ✗ 实体 '{entity_name}' 未通过阈值 "
                                f"(score={score:.3f} < 0.5), 候选: {aligned}"
                            )
                else:
                    self.logger.warning(
                        f"[诊断-实体对齐] ✗ 实体 '{entity_name}' 在商品 '{item_name}' 中无搜索结果"
                    )

            all_search_results.append({
                "entity_name": entity_name,
                "status": "success",
                "item_results": entity_item_results
            })

            # 收集对齐结果（去重）
            for score, aligned, item_name in item_best:
                if aligned not in aligned_name:
                    aligned_name.append(aligned)
                    aligned_elements.append({
                        "entity": aligned,
                        "item_name": item_name,
                        "description": f"score={score:.3f}",
                    })

        # 诊断日志汇总
        if not aligned_name:
            self.logger.warning(
                f"[诊断-实体对齐] 警告：对齐后没有找到任何匹配的实体！"
                f"输入实体: {entity_names}, 商品列表: {item_names}, "
                f"搜索详情: {json.dumps(all_search_results, ensure_ascii=False, indent=2)}"
            )
        else:
            self.logger.info(
                f"[诊断-实体对齐] 对齐完成：{len(aligned_name)}/{len(entity_names)} 个实体成功对齐，"
                f"对齐结果: {aligned_name}"
            )

        return {
            "entities_aligned_name": aligned_name,
            "entities_aligned_elements": aligned_elements,
        }

    def _hybrid_search(
        self,
        dense_vec: List[float],
        sparse_vec: Dict[int, float],
        item_name: str,
        limit: int = 5,
    ) -> List[Tuple[float, str]]:
        """在 Milvus 中执行混合搜索"""
        try:
            from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker

            client = MilvusClient(uri=self.milvus_url)
            if not client.has_collection(self.collection_name):
                self.logger.warning(
                    f"[诊断-Milvus对齐] Milvus 实体集合 '{self.collection_name}' 不存在！"
                    f"请检查 ENTITY_NAME_COLLECTION 环境变量配置"
                )
                return []

            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            sparse_normalized = {int(k): float(v) for k, v in sparse_vec.items()}

            dense_req = AnnSearchRequest(
                data=[dense_vec],
                anns_field="dense_vector",
                param=search_params,
                limit=limit,
                expr=f'item_name == "{item_name}"',
            )
            sparse_req = AnnSearchRequest(
                data=[sparse_normalized],
                anns_field="sparse_vector",
                param={"metric_type": "IP", "params": {}},
                limit=limit,
                expr=f'item_name == "{item_name}"',
            )
            ranker = WeightedRanker(0.4, 0.6)
            results = client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[dense_req, sparse_req],
                ranker=ranker,
                output_fields=["entity_name"],
            )

            hits = []
            if results and results[0]:
                for hit in results[0]:
                    self.logger.debug(f"[诊断-Milvus搜索] 原始命中: {hit}")
                    entity_name = hit.get("entity_name") or (hit.get("entity") or {}).get("entity_name")
                    hits.append((hit.get("distance", 0.0), entity_name))
            return hits

        except Exception as e:
            self.logger.warning(f"混合搜索失败: {e}")
            return []


# =============================================================================
# 组件 3：Neo4j 图读取器
# =============================================================================

_CYPHER_EXACT_SEEDS = """
MATCH (n:Entity {name: $entity, item_name: $item_name})
RETURN n.name AS name, n.types AS label, n.item_name AS item_name,
       n.source_chunk_id AS source_chunk_id, ID(n) AS node_id
LIMIT $limit
"""

_CYPHER_FUZZY_SEEDS = """
MATCH (n:Entity)
WHERE n.item_name = $item_name
  AND toLower(n.name) CONTAINS toLower($entity)
RETURN n.name AS name, n.types AS label, n.item_name AS item_name,
       n.source_chunk_id AS source_chunk_id, ID(n) AS node_id
LIMIT $limit
"""

_CYPHER_ONE_HOP_BOTH = """
MATCH (h:Entity {name: $head, item_name: $item_name})-[r]-(t:Entity)
WHERE t.item_name = $item_name
RETURN h.name AS head_name, h.types AS head_label,
       type(r) AS rel_type,
       t.name AS tail_name, t.types AS tail_label,
       t.item_name AS item_name, t.source_chunk_id AS chunk_id
LIMIT $limit
"""


class _Neo4jGraphReader:
    def __init__(
        self,
        database: str = "neo4j",
        kg_max_seed_candidates: int = 5,
        kg_max_total_seeds: int = 20,
        kg_max_triples_per_seed: int = 10,
        kg_max_total_triples: int = 100,
        kg_max_total_chunks: int = 20,
    ):
        import os
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.kg_max_seed_candidates = kg_max_seed_candidates
        self.kg_max_total_seeds = kg_max_total_seeds
        self.kg_max_triples_per_seed = kg_max_triples_per_seed
        self.kg_max_total_triples = kg_max_total_triples
        self.kg_max_total_chunks = kg_max_total_chunks
        self.logger = logging.getLogger("kg.neo4j_reader")

    def _driver(self):
        from shopkeeper_brain.knowledge.utils.neo4j_utils import get_neo4j_driver
        return get_neo4j_driver()

    # --- 3.1 查询种子节点 ---
    def find_seed_nodes(self, pairs: List[ItemEntityPair]) -> List[EntitySeedNode]:
        driver = self._driver()
        if not driver:
            self.logger.warning(
                f"[诊断-Neo4j种子查询] 无法获取 Neo4j 驱动，返回空列表"
            )
            return []

        results: List[EntitySeedNode] = []
        pair_query_details: List[Dict] = []  # 诊断用

        for pair in pairs:
            exact_rows = self._run_cypher(
                driver, _CYPHER_EXACT_SEEDS,
                entity=pair.entity_name, item_name=pair.item_name,
                limit=self.kg_max_seed_candidates
            )
            rows = exact_rows if exact_rows else self._run_cypher(
                driver, _CYPHER_FUZZY_SEEDS,
                entity=pair.entity_name, item_name=pair.item_name,
                limit=self.kg_max_seed_candidates
            )
            query_type = "exact" if exact_rows else ("fuzzy" if rows else "none")
            pair_query_details.append({
                "entity_name": pair.entity_name,
                "item_name": pair.item_name,
                "query_type": query_type,
                "exact_matches": len(exact_rows),
                "fuzzy_matches": len(rows) if not exact_rows else 0,
                "matched_nodes": [r.get("name", "") for r in rows]
            })
            for r in rows:
                results.append(EntitySeedNode(
                    node_id=str(r.get("node_id", "")),
                    name=r.get("name", ""),
                    label=(r.get("label", ["Entity"])[0] if r.get("label") else "Entity"),
                    item_name=r.get("item_name", ""),
                    source_chunk_id=r.get("source_chunk_id") or "",
                    weight=1.0,
                ))

        seen, unique = set(), []
        for n in results:
            key = (n.name, n.item_name)
            if key not in seen:
                seen.add(key)
                unique.append(n)

        final = unique[: self.kg_max_total_seeds]

        # 诊断日志
        if not final:
            self.logger.warning(
                f"[诊断-Neo4j种子查询] 警告：从 {len(pairs)} 个 item-entity pairs 中未找到任何种子节点！"
                f"查询详情: {json.dumps(pair_query_details, ensure_ascii=False, indent=2)}"
            )
        else:
            self.logger.info(
                f"[诊断-Neo4j种子查询] 种子节点查询完成：{len(final)}/{len(unique)} 个节点 "
                f"(查询了 {len(pairs)} 个 pairs)"
            )
            self.logger.debug(f"[诊断-Neo4j种子查询] 最终种子节点: {[n.name for n in final]}")

        return final

    def _run_cypher(self, driver, cypher: str, **params):
        try:
            with driver.session(database=self.database) as session:
                result = session.run(cypher, **params)
                return [dict(record) for record in result]
        except Exception as e:
            self.logger.warning(f"Cypher 执行失败: {e}")
            return []

    # --- 3.2 查询一跳关系 ---
    def find_one_hop_relations(self, seed_nodes: List[EntitySeedNode]) -> List[OneHopRelation]:
        driver = self._driver()
        if not driver:
            self.logger.warning(
                f"[诊断-Neo4j关系查询] 无法获取 Neo4j 驱动，返回空列表"
            )
            return []

        if not seed_nodes:
            self.logger.warning(
                f"[诊断-Neo4j关系查询] 种子节点列表为空，无法查询一跳关系"
            )
            return []

        results: List[OneHopRelation] = []
        seen_edges: set = set()
        seed_query_details: List[Dict] = []  # 诊断用

        for seed in seed_nodes:
            rows = self._run_cypher(
                driver, _CYPHER_ONE_HOP_BOTH,
                head=seed.name, item_name=seed.item_name,
                limit=self.kg_max_triples_per_seed
            )
            seed_query_details.append({
                "seed_node": seed.name,
                "item_name": seed.item_name,
                "relations_found": len(rows),
                "relation_types": list(set(r.get("rel_type", "") for r in rows))
            })
            for r in rows:
                edge_key = (r.get("head_name", ""), r.get("rel_type", ""), r.get("tail_name", ""))
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                results.append(OneHopRelation(
                    head_name=r.get("head_name", ""),
                    head_label=(r.get("head_label", ["Entity"])[0] if r.get("head_label") else "Entity"),
                    rel_type=r.get("rel_type", "RELATED_TO"),
                    tail_name=r.get("tail_name", ""),
                    tail_label=(r.get("tail_label", ["Entity"])[0] if r.get("tail_label") else "Entity"),
                    item_name=r.get("item_name", ""),
                    chunk_ids=[r["chunk_id"]] if r.get("chunk_id") else [],
                ))

        final = results[: self.kg_max_total_triples]

        # 诊断日志
        if not final:
            self.logger.warning(
                f"[诊断-Neo4j关系查询] 警告：从 {len(seed_nodes)} 个种子节点中未找到任何一跳关系！"
                f"查询详情: {json.dumps(seed_query_details, ensure_ascii=False, indent=2)}"
            )
        else:
            self.logger.info(
                f"[诊断-Neo4j关系查询] 一跳关系查询完成：{len(final)} 条关系 "
                f"(查询了 {len(seed_nodes)} 个种子节点)"
            )

        return final

    # --- 3.3 为节点分配权重 ---
    def collect_node_weight(
        self,
        seed_nodes: List[EntitySeedNode],
        one_hop_relations: List[OneHopRelation],
    ) -> List[Dict[str, Any]]:
        weight_map: Dict[tuple, Dict[str, Any]] = {}

        for seed in seed_nodes:
            key = (seed.name, seed.item_name)
            if key not in weight_map:
                weight_map[key] = {
                    "name": seed.name,
                    "item_name": seed.item_name,
                    "label": seed.label,
                    "weight_sum": 0.0,
                    "count": 0,
                    "chunk_ids": set(),
                }
            weight_map[key]["weight_sum"] += seed.weight
            weight_map[key]["count"] += 1
            if seed.source_chunk_id:
                weight_map[key]["chunk_ids"].add(seed.source_chunk_id)

        for rel in one_hop_relations:
            for node_name, node_label, chunk_id in [
                (rel.head_name, rel.head_label, rel.chunk_ids),
                (rel.tail_name, rel.tail_label, rel.chunk_ids),
            ]:
                key = (node_name, rel.item_name)
                if key not in weight_map:
                    weight_map[key] = {
                        "name": node_name,
                        "item_name": rel.item_name,
                        "label": node_label,
                        "weight_sum": 0.0,
                        "count": 0,
                        "chunk_ids": set(),
                    }
                weight_map[key]["weight_sum"] += 1.0
                weight_map[key]["count"] += 1
                for cid in chunk_id:
                    weight_map[key]["chunk_ids"].add(cid)

        weighted = []
        for info in weight_map.values():
            weighted.append({
                "name": info["name"],
                "item_name": info["item_name"],
                "label": info["label"],
                "weight_sum": info["weight_sum"],
                "count": info["count"],
                "chunk_ids": list(info["chunk_ids"]),
            })
        return weighted

    # --- 3.4 基于权重排序并反查 chunk_id ---
    def find_nodes_chunk_id(self, weighted_nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(
            weighted_nodes,
            key=lambda x: (-x["weight_sum"], -x["count"], x["name"]),
        )[: self.kg_max_total_chunks]


# =============================================================================
# 组件 4：Chunk 回填器
# =============================================================================

class _ChunkBackFiller:
    def __init__(self, collection_name: str = ""):
        import os
        self.collection_name = collection_name or os.getenv("CHUNKS_COLLECTION", "chunks_collection")
        self.milvus_url = os.getenv("MILVUS_URL", "http://localhost:19530")
        self.logger = logging.getLogger("kg.chunk_backfiller")

    def back_fill(self, chunk_nodes_sorted: List[Dict]) -> List[Dict]:
        if not chunk_nodes_sorted:
            self.logger.warning(
                f"[诊断-Chunk回填] 输入的排序节点列表为空，无法回填 chunk 内容"
            )
            return []

        chunk_ids = self._collect_chunk_ids(chunk_nodes_sorted)
        self.logger.info(f"[诊断-Chunk回填] 从 {len(chunk_nodes_sorted)} 个节点中提取到 {len(chunk_ids)} 个 chunk_id")

        chunks = self._fetch_chunks_by_chunk_ids(chunk_ids)

        chunk_id_map = {str(c["chunk_id"]): c for c in chunks}
        result = []
        for cid in chunk_ids:
            if cid in chunk_id_map and chunk_id_map[cid] not in result:
                result.append(chunk_id_map[cid])

        # 诊断日志
        if not result:
            self.logger.warning(
                f"[诊断-Chunk回填] 警告：未能从 Milvus 集合 '{self.collection_name}' 中回填任何 chunk。"
                f"尝试查询的 chunk_id 数量: {len(chunk_ids)}, "
                f"chunk_ids 样例: {chunk_ids[:5] if chunk_ids else []}"
            )
        else:
            self.logger.info(
                f"[诊断-Chunk回填] 回填完成：从 {len(chunk_ids)} 个 chunk_id 中成功回填 {len(result)} 个 chunk"
            )

        return result

    def _collect_chunk_ids(self, chunk_nodes_sorted: List[Dict]) -> List[str]:
        seen, ids = set(), []
        for node in chunk_nodes_sorted:
            for cid in node.get("chunk_ids", []):
                if cid and cid not in seen:
                    seen.add(cid)
                    ids.append(cid)
        return ids

    def _fetch_chunks_by_chunk_ids(self, chunk_ids: List[str]) -> List[Dict]:
        if not chunk_ids or not self.milvus_url:
            self.logger.warning(
                f"[诊断-Milvus查询] chunk_ids 为空或 milvus_url 未配置，放弃查询"
            )
            return []

        try:
            from pymilvus import MilvusClient

            client = MilvusClient(uri=self.milvus_url)
            if not client.has_collection(self.collection_name):
                self.logger.warning(
                    f"[诊断-Milvus查询] Milvus 集合 '{self.collection_name}' 不存在！"
                    f"请检查 CHUNKS_COLLECTION 环境变量配置"
                )
                return []

            id_list = [int(cid) for cid in chunk_ids]
            id_list_str = json.dumps(id_list)
            expr = f"chunk_id in {id_list_str}"
            results = client.query(
                collection_name=self.collection_name,
                filter=expr,
                output_fields=["chunk_id", "content", "title", "item_name"],
                limit=len(chunk_ids),
            )
            if not results:
                self.logger.warning(
                    f"[诊断-Milvus查询] 查询成功但在集合 '{self.collection_name}' 中未找到匹配的 chunk_id"
                )
            return results or []

        except Exception as e:
            self.logger.warning(f"Chunk 回填查询失败: {e}")
            return []


# =============================================================================
# 主编排器
# =============================================================================
class KnowledgeGraphSearchNode(BaseNode):
    def process(self, state: QueryGraphState) -> Dict[str, Any]:
        # 1. 参数校验
        validated_query, validated_item_names = self._validate_inputs(state)

        # 2. 执行流水线
        kg_result:Dict[str,Any] = self._run_pipeline(validated_query, validated_item_names)

        # 3. 更新所有 KG 相关字段
        return {
            "kg_entities": kg_result.get('kg_entities', []),
            "kg_aligned_entities": kg_result.get('kg_aligned_entities', []),
            "kg_seed_nodes": kg_result.get('kg_seed_nodes', []),
            "kg_chunks": kg_result.get('kg_chunks', []),
            "kg_triples": kg_result.get('kg_triples', [])
        }

    def _validate_inputs(self, state: QueryGraphState) -> Tuple[str, List[str]]:
        # 1. 获取参数
        rewritten_query = state.get('rewritten_query', "")
        item_names = state.get('item_names', "")

        # 2. 校验
        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name="rewritten_query", expected_type=str)

        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name="item_names", expected_type=list)

        # 3. 从重写的问题中踢掉商品名(降噪以及无异议的查询)选择

        user_query = rewritten_query
        for name in item_names:
            if not name:
                continue
            pattern = r"\s*".join(re.escape(ch) for ch in name.replace(" ", ""))
            user_query = re.sub(pattern, "", user_query, flags=re.IGNORECASE)

        user_query = " ".join(user_query.split()).strip()
        # 4. 返回
        return user_query, item_names
    
    def _run_pipeline(self, query, item_names):
        import time
        t0 = time.perf_counter()

        # 诊断信息收集
        pipeline_diagnostics = {
            "query": query,
            "item_names": item_names,
            "step1_extracted_entities": [],
            "step2_aligned_entities": [],
            "step3_seed_nodes": [],
            "step3_relations": [],
            "step3_weighted_nodes": [],
            "step4_chunks": [],
            "step4_triples": [],
            "final_kg_chunks_count": 0,
            "final_kg_triples_count": 0,
            "failure_point": None,
        }

        # Step 1: LLM 提取实体
        self.logger.info("[KG Pipeline] Step 1/4 - LLM 实体抽取开始")
        entities = _EntityExtractor().extract(query)
        pipeline_diagnostics["step1_extracted_entities"] = entities
        self.logger.info(f"[KG Pipeline] Step 1/4 完成 - 提取到 {len(entities)} 个实体: {entities}")

        # Step 2: Milvus 对齐实体
        self.logger.info("[KG Pipeline] Step 2/4 - Milvus 实体对齐开始")
        aligned = _EntityAligner().align(entities, item_names)
        aligned_names = aligned.get("entities_aligned_name", [])
        pipeline_diagnostics["step2_aligned_entities"] = aligned_names
        self.logger.info(f"[KG Pipeline] Step 2/4 完成 - 对齐后 {len(aligned_names)} 个实体: {aligned_names}")

        # 构建 pairs（供 Step 3 使用）
        aligned_elements = aligned.get("entities_aligned_elements", [])
        pairs = _build_item_entity_pairs(aligned_elements)
        self.logger.info(f"[KG Pipeline] 构建 item-entity pairs: {pairs}")

        # 检查对齐结果
        if not aligned_names:
            self.logger.warning(
                f"[诊断-汇总] ★★★ 失败点：实体对齐阶段没有找到任何匹配的实体 ★★★\n"
                f"可能原因：\n"
                f"  1. LLM 未能从查询中提取到实体 (entities={entities})\n"
                f"  2. 嵌入匹配得分低于阈值 0.5\n"
                f"  3. Milvus entity_name_collection 中没有对应的实体数据\n"
                f"  4. 商品名 '{item_names}' 与知识图谱中的 item_name 不匹配\n"
                f"诊断信息: {json.dumps(pipeline_diagnostics, ensure_ascii=False, indent=2)}"
            )

        # Step 3: Neo4j 图查询
        self.logger.info("[KG Pipeline] Step 3/4 - Neo4j 图查询开始")
        neo4j_reader = _Neo4jGraphReader()
        seed_nodes = neo4j_reader.find_seed_nodes(pairs)
        pipeline_diagnostics["step3_seed_nodes"] = [n.name for n in seed_nodes]
        self.logger.info(f"[KG Pipeline]   种子节点: {len(seed_nodes)} 个")

        # 检查种子节点
        if not seed_nodes and aligned_names:
            self.logger.warning(
                f"[诊断-汇总] ★★★ 失败点：Neo4j 中没有找到对应的种子节点 ★★★\n"
                f"可能原因：\n"
                f"  1. 知识图谱中尚未导入商品 '{item_names}' 的实体数据\n"
                f"  2. 实体名称 '{aligned_names}' 在 Neo4j 中的格式与 Milvus 不一致\n"
                f"  3. Neo4j 数据库连接异常或数据为空\n"
            )

        relations = neo4j_reader.find_one_hop_relations(seed_nodes)
        pipeline_diagnostics["step3_relations"] = len(relations)
        self.logger.info(f"[KG Pipeline]   一跳关系: {len(relations)} 条")

        weighted = neo4j_reader.collect_node_weight(seed_nodes, relations)
        pipeline_diagnostics["step3_weighted_nodes"] = len(weighted)
        self.logger.info(f"[KG Pipeline]   带权节点: {len(weighted)} 个")

        chunks = neo4j_reader.find_nodes_chunk_id(weighted)
        self.logger.info(f"[KG Pipeline] Step 3/4 完成 - 返回 {len(chunks)} 个排序节点")

        # 检查图查询结果
        if not chunks and seed_nodes:
            self.logger.warning(
                f"[诊断-汇总] ★★★ 失败点：种子节点存在但没有一跳关系 ★★★\n"
                f"可能原因：\n"
                f"  1. 种子节点 '{[n.name for n in seed_nodes]}' 没有连接到其他实体\n"
                f"  2. 知识图谱中该实体的关系数据尚未导入\n"
            )

        # Step 4: Milvus 回填 Chunk 内容
        import os
        chunks_col = os.getenv("CHUNKS_COLLECTION", "chunks_collection")
        self.logger.info("[KG Pipeline] Step 4/4 - Milvus Chunk 回填开始")
        kg_chunks = _ChunkBackFiller(collection_name=chunks_col).back_fill(chunks)
        triples_docs = _one_hop_relations_to_texts(relations)

        pipeline_diagnostics["step4_chunks"] = kg_chunks
        pipeline_diagnostics["step4_triples"] = triples_docs
        pipeline_diagnostics["final_kg_chunks_count"] = len(kg_chunks)
        pipeline_diagnostics["final_kg_triples_count"] = len(triples_docs)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.logger.info(
            f"[KG Pipeline] Step 4/4 完成 - 回填 {len(kg_chunks)} 个 chunk, "
            f"{len(triples_docs)} 条三元组, 耗时 {elapsed_ms:.1f}ms"
        )

        return {
            "kg_entities": entities,
            "kg_aligned_entities": aligned_names,
            "kg_seed_nodes": [{"name": n.name, "item_name": n.item_name} for n in seed_nodes],
            "kg_chunks": kg_chunks,
            "kg_triples": triples_docs
        }


def node_query_kg(state: Dict[str, Any]) -> Dict[str, Any]:
    node = KnowledgeGraphSearchNode()
    return node.process(state)


if __name__ == "__main__":
    from dotenv import load_dotenv
    import json

    load_dotenv()

    try:
        from shopkeeper_brain.knowledge.processor.query_process.base import setup_logging
        setup_logging()
    except ImportError:
        import logging
        logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("知识图谱查询节点测试")
    print("=" * 60)

    # 构造测试状态
    test_state = {
        "original_query": "RS-12数字万用表怎么测电压？",
        "rewritten_query": "RS-12数字万用表怎么测电压？",
        "item_names": ["RS-12数字万用表"]
    }

    print("【输入状态】:")
    print(f"   rewritten_query: '{test_state.get('rewritten_query')}'")
    print(f"   item_names: {test_state.get('item_names')}")
    print(json.dumps(test_state, ensure_ascii=False, indent=2))
    print("-" * 60)

    try:
        result = node_query_kg(test_state)

        print("\n执行完成！全链路输出如下:\n")

        # 第1步: LLM 实体抽取
        print("[第1步] LLM 原始抽取实体 (kg_entities):")
        print(f"   {result.get('kg_entities', [])}")

        # 第2步: Milvus 对齐
        print("\n[第2步] Milvus 对齐后实体 (kg_aligned_entities):")
        print(f"   {result.get('kg_aligned_entities', [])}")

        # 第3步: Neo4j 种子节点
        print("\n[第3步] Neo4j 命中的种子节点 (kg_seed_nodes):")
        for seed in result.get("kg_seed_nodes", []):
            print(f"   - {seed}")

        # 第4步: 三元组
        triples = result.get("kg_triples", [])
        print(f"\n[第4步] 扩展的一跳知识三元组 (共 {len(triples)} 条):")
        for t in triples[:5]:
            print(f"   - {t}")
        if len(triples) > 5:
            print(f"   - ... (省略其余 {len(triples) - 5} 条)")

        # 第5步: 切片
        chunks = result.get("kg_chunks", [])
        print(f"\n[第5步] 最终召回的切片 (共 {len(chunks)} 条):")
        for i, chunk in enumerate(chunks[:3], 1):
            print(f"   [{i}] ID: {chunk.get('chunk_id')}")
            print(f"       商品: {chunk.get('item_name')}")
            print(f"       内容: {chunk.get('content', '')[:80]}...")

    except Exception as e:
        print(f"\n执行失败: {e}")
        import traceback
        traceback.print_exc()