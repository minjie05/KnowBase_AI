from typing import Tuple, List, Optional, Dict, TypeAlias

from knowledge.processor.import_process.nodes.base import BaseNode
from knowledge.processor.import_process.exceptions import ValidationError
from knowledge.processor.import_process.config import get_import_config
from knowledge.utils.llm_util import get_llm_client
from knowledge.prompts.prompt import (
    ITEM_NAME_RECOGNITION_PROMPT,
    ITEM_NAME_SYSTEM_PROMPT,
)
from langchain_core.messages import SystemMessage, HumanMessage
from knowledge.utils.embedding_util import get_bge_m3_model, generate_hybrid_embeddings
from knowledge.utils.milvus_util import get_milvus_client, normalize_sparse_vector, query_by_item_name, delete_by_item_name
from pymilvus import DataType

ImportGraphState: TypeAlias = Dict[str, str | bool | list | dict | None]


class ItemNameRecognitionNode(BaseNode):
    """
    商品名称识别节点

    处理流程：
    1. 接收输入验证
    2. 从前几个切片构造识别上下文
    3. 调用 LLM 识别商品名称
    4. 回填 item_name 到 state 和 chunks
    5. 生成商品名称的向量
    6. 保存到 Milvus
    """

    name = "item_name_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """执行商品名称识别"""
        config = get_import_config()

        # Step 1: 验证输入
        validation = self._validate_inputs(state)
        if validation is None:
            return state  # 验证失败，提前返回
        file_title, chunks = validation

        # Step 2: 构造识别上下文
        context = self._build_context(chunks, config.item_name_chunk_k)

        # Step 3: 调用 LLM 识别
        item_name = self._recognize_item_name(file_title, context, config)

        # Step 4: 回填到 state 和 chunks
        self._backfill_item_name(state, chunks, item_name)

        # Step 5: 生成向量
        dense_vector, sparse_vector = self._generate_vectors(item_name)

        # Step 6: 保存到 Milvus
        self._save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector, config)

        return state
    
    def _validate_inputs(self, state: ImportGraphState) -> Optional[Tuple[str, List[dict]]]:
        """验证输入"""
        self.log_step("step_1", "验证输入")

        file_title = state.get("file_title", "")
        chunks = state.get("chunks", [])

        if not file_title:
            self.logger.warning("file_title 为空，跳过商品名称识别")
            return None

        if not isinstance(chunks, list) or not chunks:
            self.logger.warning("chunks 为空或无效，跳过商品名称识别")
            return None

        self.logger.info(f"文件标题: {file_title}, 切片数: {len(chunks)}")
        return file_title, chunks

    
    def _build_context(self, chunks: List[dict], k: int, max_chars: int = 2500) -> str:
        """构造识别上下文"""
        self.log_step("step_2", "构造识别上下文")

        parts = []
        total = 0

        for i, chunk in enumerate(chunks[:k]):
            if not isinstance(chunk, dict):
                continue

            title = (chunk.get("title") or "").strip()
            content = (chunk.get("content") or "").strip()

            if not (title or content):
                continue

            # 截断过长内容
            if len(content) > 800:
                content = content[:800] + "..."

            piece = f"【切片{i + 1}】\n标题：{title}\n内容：{content}"
            parts.append(piece)
            total += len(piece)

            if total >= max_chars:
                break
        
        return "\n\n".join(parts)[:max_chars]

    
    def _recognize_item_name(self, file_title: str, context: str, config) -> str:
        """调用 LLM 识别商品名称"""
        self.log_step("step_3", "调用 LLM 识别")

        prompt = ITEM_NAME_RECOGNITION_PROMPT.format(
            file_title=file_title, context=context
        )
        try:
            llm = get_llm_client(model=config.item_model, json_mode=False)
            resp = llm.invoke([
                SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])

            item_name = getattr(resp, "content", "").strip()

            if not item_name:
                self.logger.warning("LLM 未能识别商品名称，使用文件标题")
                item_name = file_title

            self.logger.info(f"识别结果: {item_name}")
            return item_name

        except Exception as e:
            self.logger.warning(f"LLM 调用失败: {e}，使用文件标题作为商品名称")
            return file_title
    
    def _backfill_item_name(self, state: ImportGraphState, chunks: List[dict], item_name: str):
        """回填 item_name 到 state 和 chunks"""
        self.log_step("step_4", "回填 item_name")

        state["item_name"] = item_name

        for chunk in chunks:
            chunk["item_name"] = item_name

        state["chunks"] = chunks

    
    def _generate_vectors(self, item_name: str) -> Tuple[Optional[List[float]], Optional[dict]]:
        """生成向量"""
        self.log_step("step_5", "生成向量")

        try:
            embeddings = generate_hybrid_embeddings([item_name])

            dense_vector = embeddings["dense"][0]
            sparse_vector = embeddings["sparse"][0]

            self.logger.info("向量生成成功")
            return dense_vector, sparse_vector

        except Exception as e:
            self.logger.warning(f"向量生成失败: {e}")

        return None, None

    def _save_to_milvus(
            self,
            state: ImportGraphState,
            file_title: str,
            item_name: str,
            dense_vector: Optional[List[float]],
            sparse_vector: Optional[dict],
            config
    ):
        """保存到 Milvus，存在同名商品则覆盖"""
        self.log_step("step_6", "保存到 Milvus")

        if not config.milvus_url or not config.item_name_collection:
            self.logger.warning("Milvus 配置不完整，跳过保存")
            return

        try:
            # 1. 获取 Milvus 客户端
            client = get_milvus_client()

            # 2. 获取集合名字
            collection_name = "item_name_collection_test"

            # 3. 检查并创建集合
            if not client.has_collection(collection_name=collection_name):
                self._create_item_name_collection(client, collection_name)

            # 4. 先检查是否存在相同的 item_name
            existing = query_by_item_name(client, collection_name, item_name, output_fields=["pk"])
            if existing:
                self.logger.info(f"Milvus 中已存在相同商品名称 '{item_name}'，执行覆盖")
                delete_by_item_name(client, collection_name, item_name)

            # 5. 准备数据
            data = {
                "file_title": file_title,
                "item_name": item_name
            }

            # 6. 构建稠密向量
            if dense_vector is not None:
                data["dense_vector"] = dense_vector

            # 7. 构建稀疏向量，需要归一化处理
            if sparse_vector is not None:
                data["sparse_vector"] = normalize_sparse_vector(sparse_vector)

            # 8. 插入数据
            result = client.insert(collection_name=collection_name, data=[data])
            self.logger.info(f"已保存到 Milvus，ID: {result['ids'][0]}")

            state["item_name"] = item_name

        except Exception as e:
            self.logger.warning(f"Milvus 保存失败: {e}")

    def _create_item_name_collection(self, client, collection_name: str):
        """创建集合"""
        self.logger.info(f"创建集合: {collection_name}")

        # 1. 定义字段
        schema = client.create_schema(enable_dynamic_fields=True)

        schema.add_field(field_name="pk", datatype=DataType.VARCHAR,
                         is_primary=True, auto_id=True, max_length=100)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 2. 创建索引
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="IP"
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP"
        )

        # 3. 创建集合
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params
        )
        self.logger.info(f"集合 {collection_name} 创建成功")