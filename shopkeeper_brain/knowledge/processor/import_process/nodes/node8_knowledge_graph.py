import re
import json
from typing import List, Dict, Any, TypeAlias, Set

from pymilvus import MilvusClient, DataType
from knowledge.processor.import_process.nodes.base import BaseNode
from knowledge.processor.import_process.config import get_import_config

from knowledge.utils.embedding_util import get_bge_m3_model
from knowledge.utils.milvus_util import normalize_sparse_vector
from knowledge.utils.llm_util import get_llm_client
from knowledge.prompts.prompt import KNOWLEDGE_GRAPH_SYSTEM_PROMPT, KNOWLEDGE_GRAPH_USER_PROMPT
from knowledge.utils.task_util import add_running_task, add_done_task

ImportGraphState: TypeAlias = Dict[str, str | bool | list | dict | None]


class KnowledgeGraphNode(BaseNode):
    """知识图谱构建节点。

    对每个文本切片执行：LLM 实体/关系提取 → JSON 清洗 → Milvus 写入 → Neo4j 写入。
    """

    name = "knowledge_graph"

    # 实体名最大长度（超过则触发截断）
    MAX_ENTITY_NAME_LENGTH = 20

    # ================================================================== #
    #                        2. 主流程                                     #
    # ================================================================== #
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """执行知识图谱构建。"""

        # 1. 从state中读取chunks列表
        chunks = state.get("chunks", [])
        if not chunks:
            self.logger.info("chunks 为空，跳过知识图谱构建")
            return state
        
        self.log_step("start", f"开始处理 {len(chunks)} 个切片")

        # 2. 遍历切片并校验
        for i, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                continue

            content = chunk.get("content", "")
            chunk_id = str(chunk.get("chunk_id", f"temp_{i}"))
            item_name = chunk.get("item_name") or state.get("item_name", "")

            if not content or not item_name:
                continue

            self.logger.debug(f"处理切片 {i + 1}/{len(chunks)}: {chunk_id}")
            self._process_single_chunk(content, chunk_id, item_name)

        self.log_step("end", "知识图谱构建完成")
        return state
    
    def _process_single_chunk(self, content: str, chunk_id: str, item_name: str):
        """处理单个切片：提取 → 清洗 → 写入。"""
        config = get_import_config()

        # 提取
        raw_response = self._llm_extract(content)
        if not raw_response:
            return
        
        # 清洗
        graph_data = self._parse_and_clean(raw_response)
        if not graph_data.get("entities"):
            return

        self.logger.info(
            f"切片 {chunk_id}: "
            f"提取到 {len(graph_data['entities'])} 个实体, "
            f"{len(graph_data['relations'])} 条关系"
        )

        # 写入
        self._save_entities_to_milvus(
            graph_data.get("entities", []), chunk_id, content, item_name, config,
        )
        self._save_graph_to_neo4j(graph_data, chunk_id, item_name, config)
    
    # ================================================================== #
    #                      3. LLM 提取                                    #
    # ================================================================== #
    def _llm_extract(self, content: str) -> str:
        """调用 LLM 提取实体和关系。"""
        try:
            llm = get_llm_client()
            response = llm.invoke([
                SystemMessage(content=KNOWLEDGE_GRAPH_SYSTEM_PROMPT),
                HumanMessage(content=KNOWLEDGE_GRAPH_USER_PROMPT.format(content=content)),
            ])
            return (response.content or "").strip()
        except Exception as e:
            self.logger.warning(f"LLM 提取失败: {e}")
            return ""
    
    # ================================================================== #
    #                   4. JSON 解析与清洗                                 #
    # ================================================================== #
    # 关系类型白名单
    ALLOWED_RELATION_TYPES = {
        "HAS_OPERATION", "HAS_PART", "HAS_STEP", "USES_TOOL",
        "HAS_WARNING", "NEXT_STEP", "AFFECTS", "REQUIRES",
        "MENTIONED_IN", "RELATED_TO",
    }

    def _parse_and_clean(self, raw_text: str) -> Dict[str, Any]:
        """解析 LLM 返回的 JSON 并执行清洗。"""
        if not raw_text:
            return {"entities": [], "relations": []}

        
        # 去除 Markdown 代码围栏
        cleaned_text = re.sub(r"^```(?:json)?\s*", "", raw_text.strip())
        cleaned_text = re.sub(r"\s*```$", "", cleaned_text)

        try:
            data = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            self.logger.warning(f"JSON 解析失败: {e}, 原文前200字: {raw_text[:200]}")
            return {"entities": [], "relations": []}

        cleaned_entities = self._clean_entities(data.get("entities", []))
        valid_names = {e["name"] for e in cleaned_entities}
        cleaned_relations = self._clean_relations(data.get("relations", []), valid_names)

        return {"entities": cleaned_entities, "relations": cleaned_relations}
    
    # ---------- 实体清洗 ----------
    def _clean_entities(self, entities: List[Dict]) -> List[Dict]:
        """清洗实体：过滤无效项、截断过长名称、去重。"""
        seen: Set[tuple] = set()
        cleaned: List[Dict] = []

        for entity in entities:
            name = str(entity.get("name", "")).strip()
            label = str(entity.get("label", "")).strip()
            description = str(entity.get("description", "")).strip()

            if not name or not label:
                continue

            dedup_key = (name, label)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            result = {"name": name, "label": label}
            if description:
                result["description"] = description
            cleaned.append(result)

        return cleaned
    
    # ---------- 关系清洗 ----------
    def _clean_relations(
        self,
        relations: List[Dict],
        valid_entity_names: Set[str],
    ) -> List[Dict]:
        """清洗关系：修正字段、白名单校验、过滤悬空引用。"""
        cleaned: List[Dict] = []

        for rel in relations:
            head = str(rel.get("head", "")).strip()
            tail = str(rel.get("tail", "")).strip()
            if not head or not tail:
                continue

            rel_type = str(rel.get("type") or rel.get("label") or "RELATED_TO").strip()
            if rel_type not in self.ALLOWED_RELATION_TYPES:
                rel_type = "RELATED_TO"

            if head not in valid_entity_names or tail not in valid_entity_names:
                self.logger.debug(f"悬空关系已跳过: {head} -[{rel_type}]-> {tail}")
                continue

            cleaned.append({"head": head, "tail": tail, "type": rel_type})

        return cleaned
    
    # ================================================================== #
    #                     5. Milvus 写入                                  #
    # ================================================================== #
    def _save_entities_to_milvus(
        self,
        entities: List[Dict],
        chunk_id: str,
        content: str,
        item_name: str,
        config,
    ):
        """将实体向量化并写入 Milvus（稠密 + 稀疏双向量）。"""
        if not entities or not config.entity_name_collection:
            return

        dedup_map = self._dedup_entities_by_name(entities)
        if not dedup_map:
            return
        
        try:
            bge_ef = get_bge_m3_model()
            milvus_client = MilvusClient(uri=config.milvus_url)
            collection_name = config.entity_name_collection

            self._ensure_entity_collection(milvus_client, collection_name)

            names = list(dedup_map.keys())

            vectors = bge_ef.encode(names, return_dense=True, return_sparse=True)
            insert_data = self._build_milvus_records(
                names, vectors, chunk_id, content, item_name,
            )
            if insert_data:
                milvus_client.insert(collection_name=collection_name, data=insert_data)
                milvus_client.load_collection(collection_name=collection_name)
                self.logger.debug(f"写入 {len(insert_data)} 个实体到 Milvus")

        except Exception as e:
            self.logger.warning(f"Milvus 写入失败: {e}")
    
    @staticmethod
    def _dedup_entities_by_name(entities: List[Dict]) -> Dict[str, Dict]:
        """按 name 去重，合并同名不同类型的 label。"""
        dedup: Dict[str, Dict] = {}
        for entity in entities:
            name = str(entity.get("name", "")).strip()
            if not name:
                continue
            label = str(entity.get("label", "")).strip()
            description = str(entity.get("description", "")).strip()

            if name not in dedup:
                dedup[name] = {"labels": set(), "description": description}
            if label:
                dedup[name]["labels"].add(label)
        return dedup
    
    @staticmethod
    def _ensure_entity_collection(client: MilvusClient, collection_name: str):
        """确保实体集合存在，不存在则创建完整 schema 和索引。"""
        if client.has_collection(collection_name):
            return
            
        schema = client.create_schema(enable_dynamic_field=True)
        schema.add_field(field_name="pk",              datatype=DataType.INT64,
                         is_primary=True, auto_id=True)
        schema.add_field(field_name="entity_name",     datatype=DataType.VARCHAR,
                         max_length=65535)
        schema.add_field(field_name="dense_vector",    datatype=DataType.FLOAT_VECTOR,
                         dim=1024)
        schema.add_field(field_name="sparse_vector",   datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="source_chunk_id", datatype=DataType.VARCHAR,
                         max_length=65535)
        schema.add_field(field_name="context",         datatype=DataType.VARCHAR,
                         max_length=65535)
        schema.add_field(field_name="item_name",       datatype=DataType.VARCHAR,
                         max_length=65535)
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 128},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
        )

        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )
    
    @staticmethod
    def _build_milvus_records(
        names: List[str],
        vectors: Dict[str, Any],
        chunk_id: str,
        content: str,
        item_name: str,
    ) -> List[Dict]:
        """组装 Milvus 插入记录（稠密 + 稀疏双向量）。"""
        from knowledge.utils.milvus_util import normalize_sparse_vector

        dense_list = vectors.get("dense_vecs", [])
        lexical_weights = vectors.get("lexical_weights", [])

        records = []
        for idx, name in enumerate(names):
            if idx >= len(dense_list):
                break

            dense_vector = dense_list[idx]
            if hasattr(dense_vector, "tolist"):
                dense_vector = dense_vector.tolist()

            record = {
                "entity_name": name,
                "dense_vector": dense_vector,
                "source_chunk_id": chunk_id,
                "context": content[:200],
                "item_name": item_name,
            }

            if idx < len(lexical_weights) and lexical_weights[idx]:
                record["sparse_vector"] = normalize_sparse_vector(lexical_weights[idx])

            records.append(record)

        return records
    # ================================================================== #
    #                      6. Neo4j 写入                                  #
    # ================================================================== #
    
    # ---------- Cypher 常量 ----------
    CYPHER_MERGE_CHUNK = """
        MERGE (c:Chunk {id: $chunk_id, item_name: $item_name})
    """

    CYPHER_MERGE_ENTITY = """
        MERGE (n:Entity {name: $name, item_name: $item_name})
        ON CREATE SET
            n.source_chunk_id = $chunk_id,
            n.description     = $description,
            n.types           = CASE
                                    WHEN $label = "" THEN []
                                    ELSE [$label]
                                END
        ON MATCH SET
            n.description = CASE
                                WHEN $description <> "" THEN $description
                                ELSE coalesce(n.description, "")
                            END,
            n.types       = CASE
                                WHEN $label = ""                       THEN coalesce(n.types, [])
                                WHEN $label IN coalesce(n.types, [])   THEN n.types
                                ELSE coalesce(n.types, []) + $label
                            END
    """

    CYPHER_LINK_ENTITY_TO_CHUNK = """
        MATCH (n:Entity {name: $name, item_name: $item_name})
        MATCH (c:Chunk  {id: $chunk_id, item_name: $item_name})
        MERGE (n)-[:MENTIONED_IN]->(c)
    """

    CYPHER_MERGE_RELATION_TEMPLATE = """
        MATCH (h:Entity {{name: $head, item_name: $item_name}})
        MATCH (t:Entity {{name: $tail, item_name: $item_name}})
        MERGE (h)-[:{rel_type}]->(t)
    """

    # ---------- 入口 ----------
    def _save_graph_to_neo4j(self, graph_data, chunk_id, item_name, config):
        """将图数据保存到 Neo4j。"""
        entities = graph_data.get("entities", [])
        relations = graph_data.get("relations", [])

        if not entities:
            return
        
        try:
            from knowledge.utils.neo4j_utils import get_neo4j_driver
            driver = get_neo4j_driver()

            with driver.session(database=config.neo4j_database) as session:
                session.execute_write(
                    self._write_graph_in_tx,
                    entities, relations, chunk_id, item_name,
                )

            self.logger.debug(
                f"写入 {len(entities)} 个实体, {len(relations)} 条关系到 Neo4j"
            )
        except Exception as e:
            self.logger.warning(f"Neo4j 写入失败: {e}")

    # ---------- 事务总控 ----------
    @staticmethod
    def _write_graph_in_tx(tx, entities, relations, chunk_id, item_name):
        """在单个事务内完成所有写入。"""
        cls = KnowledgeGraphNode

        # 1. 创建 Chunk 节点
        cls._tx_merge_chunk(tx, chunk_id, item_name)

        # 2. 创建实体节点 + 关联 Chunk
        for entity in entities:
            name = str(entity.get("name", "")).strip()
            if not name:
                continue
            label = str(entity.get("label", "")).strip()
            description = str(entity.get("description", "")).strip()

            cls._tx_merge_entity(tx, name, label, description, chunk_id, item_name)
            cls._tx_link_entity_to_chunk(tx, name, chunk_id, item_name)

        # 3. 创建实体间关系
        for rel in relations:
            head = str(rel.get("head", "")).strip()
            tail = str(rel.get("tail", "")).strip()
            if not head or not tail:
                continue
            rel_type = str(rel.get("type", "RELATED_TO")).strip() or "RELATED_TO"
            cls._tx_merge_relation(tx, head, tail, rel_type, item_name)

    # ---------- Neo4j 原子操作 ----------
    @staticmethod
    def _tx_merge_chunk(tx, chunk_id, item_name):
        # 用 chunk_id + item_name 唯一标识，确保同一个切片只创建一个 Chunk 节点
        tx.run(KnowledgeGraphNode.CYPHER_MERGE_CHUNK,
               chunk_id=chunk_id, item_name=item_name)

    @staticmethod
    def _tx_merge_entity(tx, name, label, description, chunk_id, item_name):
        # 创建或合并实体节点（如 Device、Part、Step 等），并附加 chunk_id 和 item_name 属性
        tx.run(KnowledgeGraphNode.CYPHER_MERGE_ENTITY,
               name=name, label=label, description=description,
               chunk_id=chunk_id, item_name=item_name)

    @staticmethod
    def _tx_link_entity_to_chunk(tx, name, chunk_id, item_name):
        # 将实体节点与所属 Chunk 节点建立关联关系
        tx.run(KnowledgeGraphNode.CYPHER_LINK_ENTITY_TO_CHUNK,
               name=name, chunk_id=chunk_id, item_name=item_name)

    @staticmethod
    def _tx_merge_relation(tx, head, tail, rel_type, item_name):
        # 在两个实体间创建关系，可动态适配不同关系类型
        if rel_type not in KnowledgeGraphNode.ALLOWED_RELATION_TYPES:
            rel_type = "RELATED_TO"
        cypher = KnowledgeGraphNode.CYPHER_MERGE_RELATION_TEMPLATE.format(
            rel_type=rel_type
        )
        tx.run(cypher, head=head, tail=tail, item_name=item_name)
