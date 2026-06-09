from typing import List, Dict, TypedDict, Any
from pymilvus import DataType
from knowledge.processor.import_process.nodes.base import BaseNode, setup_logging
from knowledge.utils.milvus_util import get_milvus_client
from knowledge.processor.import_process.config import get_import_config
from knowledge.processor.import_process.exceptions import MilvusError


class ImportGraphState(TypedDict, total=False):
    import_file_path: str
    file_dir: str
    is_pdf_read_enabled: bool
    is_md_read_enabled: bool
    pdf_path: str
    md_path: str
    md_content: str
    file_title: str
    item_name: str
    chunks: List[Dict[str, Any]]
    task_id: str


class ImportMilvusNode(BaseNode):
    """Milvus 导入节点。

    将包含稠密/稀疏向量的切片数据批量导入 Milvus，
    集合不存在时自动创建 schema 和索引。
    """

    name = "import_milvus"
    # ================================================================== #
    #                        1. 主流程                                     #
    # ================================================================== #
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """执行 Milvus 导入。

        流程：校验数据 → 连接 Milvus → 创建集合（如需） → 插入数据 → 回填 chunk_id。

        Args:
            state: 图状态，需包含带向量的 chunks 列表。

        Returns:
            更新后的状态（chunks 中包含 chunk_id）。

        Raises:
            MilvusError: 数据无效或 Milvus 操作失败时抛出。
        """
        config = get_import_config()
        chunks = state.get("chunks", [])

        # 1. 校验
        if not chunks:
            self.logger.warning("chunks 为空，跳过导入")
            return state

        vector_dim = self._get_vector_dim(chunks)
        self.log_step("step_1", f"准备导入 {len(chunks)} 条数据，向量维度: {vector_dim}")

        # 2. 连接 & 操作
        try:
            client = get_milvus_client()
            collection_name = "chunks"  # TODO: 从配置获取 chunks_collection

            # 3. 创建集合（如不存在）
            if not client.has_collection(collection_name=collection_name):
                self.log_step("step_2", f"创建集合: {collection_name}")
                self._create_collection(client, collection_name, vector_dim)

            # 4. 过滤重复数据
            self.log_step("step_3", "去重检查")
            chunks_to_insert = self._filter_duplicates(client, collection_name, chunks)

            # 5. 全部重复则跳过插入
            if not chunks_to_insert:
                self.logger.info("所有 chunks 均已存在，跳过插入")
                return state

            # 6. 插入数据
            self.log_step("step_4", f"执行插入 {len(chunks_to_insert)} 条")
            self._insert_and_backfill_ids(client, collection_name, chunks_to_insert)

            # 7. 更新 chunks 状态
            state["chunks"] = chunks_to_insert

        except MilvusError as e:
            self.logger.error(f"MilvusError: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Milvus 操作失败: {e}")
            raise MilvusError(f"Milvus 操作失败: {e}", node_name=self.name, cause=e)

        return state

    # ================================================================== #
    #                     2. 集合创建                                      #
    # ================================================================== #
    def _create_collection(self, client, collection_name: str, vector_dim: int):
        """创建 Milvus 集合（schema + 索引）。

        Args:
            client: MilvusClient 实例。
            collection_name: 集合名称。
            vector_dim: 稠密向量维度。
        """
        # 1. 构建 schema
        schema = self._build_schema(client, vector_dim)

        # 2. 构建索引
        index_params = self._build_index_params(client)

        # 3. 创建集合
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )

        self.logger.info(f"集合 {collection_name} 创建成功")
    
    def _build_schema(self, client, vector_dim: int):
        """构建集合 Schema。

        Args:
            client: MilvusClient 实例。
            vector_dim: 稠密向量维度。

        Returns:
            CollectionSchema 对象。
        """
        # 1. 定义 schema
        schema = client.create_schema(enable_dynamic_fields=True)

        # 2. 添加主键(自增)
        schema.add_field(
            field_name="chunk_id",
            datatype=DataType.INT64,
            is_primary=True,
            auto_id=True,
        )

        # 3. 添加标量字段
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="part", datatype=DataType.INT8)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)

        # 4. 添加向量字段
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dim)

        # 5. 返回 schema
        return schema
    
    def _build_index_params(self, client):
        """构建索引参数。

        Args:
            client: MilvusClient 实例。

        Returns:
            IndexParams 对象。
        """
        # 1. 获取索引对象
        index_params = client.prepare_index_params()

        # 2. 稠密向量添加索引
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="IP",
        )

        # 3. 稀疏向量添加索引
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"inverted_index_algo": "DAAT_MAXSCORE"},
        )

        return index_params

    # ================================================================== #
    #                       3. 去重检查                                     #
    # ================================================================== #
    def _check_exists(
        self,
        client,
        collection_name: str,
        chunk: Dict,
    ) -> bool:
        """检查 chunk 是否已存在于 Milvus。

        通过 content + item_name + file_title 组合查询判断是否重复。

        Args:
            client: MilvusClient 实例。
            collection_name: 集合名称。
            chunk: 待检查的 chunk。

        Returns:
            True 表示已存在，False 表示不存在。
        """
        content = chunk.get("content", "")
        item_name = chunk.get("item_name", "")
        file_title = chunk.get("file_title", "")

        if not content:
            return False

        try:
            result = client.query(
                collection_name=collection_name,
                filter=f'content == "{content}" and item_name == "{item_name}" and file_title == "{file_title}"',
                output_fields=["chunk_id"],
                limit=1,
            )
            return len(result) > 0
        except Exception:
            return False

    def _filter_duplicates(
        self,
        client,
        collection_name: str,
        chunks: List[Dict],
    ) -> List[Dict]:
        """过滤掉已存在于 Milvus 的 chunks。

        Args:
            client: MilvusClient 实例。
            collection_name: 集合名称。
            chunks: 待过滤的 chunks 列表。

        Returns:
            过滤后的新列表（只保留不重复的 chunks）。
        """
        unique_chunks = []
        duplicate_count = 0

        for chunk in chunks:
            if self._check_exists(client, collection_name, chunk):
                duplicate_count += 1
                self.logger.debug(
                    f"跳过重复 chunk: content={chunk.get('content', '')[:50]}..."
                )
            else:
                unique_chunks.append(chunk)

        if duplicate_count > 0:
            self.logger.info(f"过滤重复数据: 跳过 {duplicate_count} 条，保留 {len(unique_chunks)} 条")

        return unique_chunks

    # ================================================================== #
    #                  4. 数据插入与 chunk_id 回填                         #
    # ================================================================== #
    @staticmethod
    def _get_vector_dim(chunks: List[Dict]) -> int:
        """从首条 chunk 中获取稠密向量维度。

        Args:
            chunks: 切片数据列表。

        Returns:
            向量维度。

        Raises:
            MilvusError: 首条 chunk 不包含 dense_vector 时抛出。
        """
        dim = len(chunks[0].get("dense_vector", []))
        if dim == 0:
            raise MilvusError("切片数据不包含 dense_vector", node_name="import_milvus")
        return dim
    
    def _insert_and_backfill_ids(
            self,
            client,
            collection_name: str,
            chunks: List[Dict],
    ):
        """插入数据并将 Milvus 返回的主键回填到每条 chunk。

        Args:
            client: MilvusClient 实例。
            collection_name: 目标集合名称。
            chunks: 切片数据列表（会被原地修改，添加 chunk_id 字段）。
        """
        result = client.insert(collection_name=collection_name, data=chunks)

        insert_count = result.get("insert_count", 0)
        self.logger.info(f"成功插入 {insert_count} 条数据")

        # 回填 chunk_id
        inserted_ids = result.get("ids", [])
        if inserted_ids and len(inserted_ids) == len(chunks):
            for chunk, chunk_id in zip(chunks, inserted_ids):
                chunk["chunk_id"] = str(chunk_id)
        else:
            self.logger.warning(
                f"回填 chunk_id 失败: 返回 {len(inserted_ids)} 个 ID，"
                f"期望 {len(chunks)} 个"
            )