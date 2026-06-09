from neo4j import GraphDatabase

# 正确配置
uri = "bolt://localhost:7687"
user = "neo4j"
password = "12345678"  # 这里必须是你设置的密码

driver = GraphDatabase.driver(uri, auth=(user, password))

# 测试连接
try:
    driver.verify_connectivity()
    print("✅ Neo4j 连接成功！")
except Exception as e:
    print("❌ 连接失败：", e)
finally:
    driver.close()