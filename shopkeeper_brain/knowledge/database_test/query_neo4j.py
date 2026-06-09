import os
import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# .env 文件在 knowledge 目录下
ENV_PATH = PROJECT_ROOT / "knowledge" / ".env"

from dotenv import load_dotenv
load_dotenv(ENV_PATH)
from neo4j import GraphDatabase
from pyvis.network import Network


# 节点颜色映射
NODE_COLORS = {
    "Chunk": "#FF6B6B",
    "Entity": "#4ECDC4",
    "Document": "#45B7D1",
    "Item": "#96CEB4",
    "Category": "#FFEAA7",
    "Brand": "#DDA0DD",
    "default": "#888888",
}


def get_driver():
    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    return GraphDatabase.driver(uri, auth=(username, password))


def query_all():
    driver = get_driver()
    with driver.session() as session:
        # 统计
        node_count = session.run("MATCH (n) RETURN count(n) as count").single()["count"]
        rel_count = session.run("MATCH ()-[r]->() RETURN count(r) as count").single()["count"]
        print(f"节点总数: {node_count}")
        print(f"关系总数: {rel_count}")

        # 标签分布
        print("\n=== 节点标签分布 ===")
        labels = session.run("""
            MATCH (n)
            UNWIND labels(n) as label
            RETURN label, count(*) as count
            ORDER BY count DESC
            LIMIT 20
        """)
        for row in labels:
            print(f"  {row['label']}: {row['count']}")

        # 关系类型分布
        print("\n=== 关系类型分布 ===")
        rels = session.run("""
            MATCH ()-[r]->()
            RETURN type(r) as type, count(*) as count
            ORDER BY count DESC
            LIMIT 20
        """)
        for row in rels:
            print(f"  {row['type']}: {row['count']}")

        # Chunk 节点示例
        print("\n=== Chunk 节点示例 (前10条) ===")
        chunks = session.run("""
            MATCH (c:Chunk)
            RETURN c.id as id, c.item_name as item_name
            LIMIT 10
        """)
        for row in chunks:
            print(f"  {row['id']} ({row['item_name']})")

        # 实体节点示例
        print("\n=== 实体节点示例 (前10条) ===")
        entities = session.run("""
            MATCH (e:Entity)
            RETURN e.name as name, e.label as label, e.description as description
            LIMIT 10
        """)
        for row in entities:
            print(f"  [{row['label']}] {row['name']}: {row['description'][:50]}...")

        # 关系示例
        print("\n=== 关系示例 (前10条) ===")
        rels = session.run("""
            MATCH (a)-[r]->(b)
            RETURN head(labels(a)) as head_label, a.name as head,
                   type(r) as rel_type,
                   b.name as tail, head(labels(b)) as tail_label
            LIMIT 10
        """)
        for row in rels:
            print(f"  ({row['head_label']}){row['head']} --[{row['rel_type']}]--> {row['tail']}({row['tail_label']})")

    driver.close()


def visualize(output_path: str = None, node_limit: int = 200, edge_limit: int = 500):
    """生成 Neo4j 知识图谱的交互式可视化 HTML"""
    if output_path is None:
        output_path = PROJECT_ROOT / "knowledge" / "knowledge_graph.html"

    driver = get_driver()
    net = Network(
        height="900px",
        width="100%",
        bgcolor="#1a1a2e",
        font_color="white",
        notebook=False,
        cdn_resources="remote",
    )
    net.force_atlas_2based(gravity=-50, central_gravity=0.01)

    with driver.session() as session:
        # 查询节点
        print("正在查询节点...")
        nodes = session.run("""
            MATCH (n)
            RETURN id(n) as neo_id,
                   coalesce(n.name, n.id, 'Unknown') as label,
                   labels(n)[0] as category,
                   properties(n) as props
            LIMIT $limit
        """, limit=node_limit)

        node_map = {}
        for node in nodes:
            neo_id = node["neo_id"]
            category = node["category"] or "default"
            label = node["label"]

            color = NODE_COLORS.get(category, NODE_COLORS["default"])
            title = "\n".join(f"{k}: {v}" for k, v in (node["props"] or {}).items() if k not in ["embedding"])

            net.add_node(
                neo_id,
                label=label[:50],
                title=title,
                color=color,
                category=category,
            )
            node_map[neo_id] = label

        # 查询关系（只查询两端节点都在 node_map 中的关系）
        print("正在查询关系...")
        if node_map:
            rels = session.run("""
                MATCH (a)-[r]->(b)
                WHERE id(a) IN $node_ids AND id(b) IN $node_ids
                RETURN id(a) as source, id(b) as target,
                       type(r) as rel_type,
                       head(labels(a)) as head_label,
                       head(labels(b)) as tail_label
                LIMIT $limit
            """, node_ids=list(node_map.keys()), limit=edge_limit)

            for rel in rels:
                source, target = rel["source"], rel["target"]
                rel_type = rel["rel_type"]
                head_label, tail_label = rel["head_label"], rel["tail_label"]

                edge_label = f"{rel_type}"
                edge_title = f"({head_label}) -> ({tail_label})"

                net.add_edge(
                    source, target,
                    title=edge_title,
                    label=edge_label[:20],
                )

    driver.close()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))
    print(f"\n可视化已保存到: {output_path}")
    print(f"用浏览器打开查看交互式图谱")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Neo4j 知识图谱查询与可视化")
    parser.add_argument("--visualize", "-v", action="store_true", help="生成可视化 HTML")
    parser.add_argument("--output", "-o", default=None, help="可视化输出路径")
    parser.add_argument("--node-limit", "-n", type=int, default=200, help="节点数量限制")
    parser.add_argument("--edge-limit", "-e", type=int, default=500, help="边数量限制")
    args = parser.parse_args()

    if args.visualize:
        visualize(
            output_path=args.output,
            node_limit=args.node_limit,
            edge_limit=args.edge_limit,
        )
    else:
        query_all()
