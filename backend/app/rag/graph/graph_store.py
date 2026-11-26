"""
基于 NetworkX 的用户级轻量知识图谱存储（GraphRAG）。
- 严格按 user_id 隔离存储目录：{base_dir}/{user_id}/graph.json 与 graph.graphml
- 每个节点和边记录 source_md5s / source_files，支持按文档粒度精确回滚与删除
- 提供子图检索接口（query_subgraph），供后续阶段双源检索复用
"""

import json
import os
import threading
from typing import Any

import networkx as nx

from app.core.logger_handler import logger
from app.utils.path_tool import get_abstract_path


class UserGraphStore:
    """用户级 NetworkX 知识图谱持久化管理器"""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = base_dir or get_abstract_path("data/knowledge_graph")
        self._lock = threading.RLock()

    def _user_dir(self, user_id: str) -> str:
        safe_uid = str(user_id).replace("/", "_").replace("\\", "_").replace("..", "_")
        return os.path.join(self.base_dir, safe_uid)

    def _json_path(self, user_id: str) -> str:
        return os.path.join(self._user_dir(user_id), "graph.json")

    def _graphml_path(self, user_id: str) -> str:
        return os.path.join(self._user_dir(user_id), "graph.graphml")

    def load_graph(self, user_id: str) -> nx.DiGraph:
        """加载指定用户的知识图谱，不存在则返回空图"""
        with self._lock:
            json_path = self._json_path(user_id)
            if not os.path.exists(json_path):
                return nx.DiGraph()
            try:
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
                return nx.node_link_graph(data, directed=True, multigraph=False)
            except Exception as e:
                logger.error(f"【GraphRAG】加载用户 {user_id} 图谱失败: {e}")
                return nx.DiGraph()

    def save_graph(self, user_id: str, graph: nx.DiGraph) -> None:
        """持久化用户图谱为 JSON（主格式）与 GraphML（标准图格式）"""
        with self._lock:
            user_dir = self._user_dir(user_id)
            os.makedirs(user_dir, exist_ok=True)

            json_path = self._json_path(user_id)
            data = nx.node_link_data(graph)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            # GraphML 不直接支持 list/dict 属性，导出副本时将列表序列化为逗号分隔字符串
            gml_graph = nx.DiGraph()
            for node_id, attrs in graph.nodes(data=True):
                flat_attrs = {
                    k: (",".join(map(str, v)) if isinstance(v, list) else str(v or ""))
                    for k, v in attrs.items()
                }
                gml_graph.add_node(str(node_id), **flat_attrs)
            for u, v, attrs in graph.edges(data=True):
                flat_attrs = {
                    k: (",".join(map(str, val)) if isinstance(val, list) else str(val or ""))
                    for k, val in attrs.items()
                }
                gml_graph.add_edge(str(u), str(v), **flat_attrs)

            nx.write_graphml(gml_graph, self._graphml_path(user_id))

    def add_document_graph(
        self,
        user_id: str,
        md5: str,
        filename: str,
        entities: list[dict[str, str]],
        relations: list[dict[str, str]],
    ) -> tuple[int, int]:
        """
        将单个文档抽取的实体与关系合并写入用户图谱。
        :return: (本次写入/更新的节点数, 本次写入/更新的边数)
        """
        with self._lock:
            graph = self.load_graph(user_id)
            touched_nodes = 0
            touched_edges = 0

            for ent in entities:
                name = str(ent.get("name", "")).strip()
                if not name:
                    continue
                if graph.has_node(name):
                    node_attrs = graph.nodes[name]
                    md5s = set(node_attrs.get("source_md5s", []))
                    files = set(node_attrs.get("source_files", []))
                    md5s.add(md5)
                    files.add(filename)
                    node_attrs["source_md5s"] = sorted(md5s)
                    node_attrs["source_files"] = sorted(files)
                    if not node_attrs.get("description") and ent.get("description"):
                        node_attrs["description"] = ent["description"]
                else:
                    graph.add_node(
                        name,
                        entity_type=ent.get("type", "concept"),
                        description=ent.get("description", ""),
                        source_md5s=[md5],
                        source_files=[filename],
                    )
                touched_nodes += 1

            for rel in relations:
                src = str(rel.get("source", "")).strip()
                tgt = str(rel.get("target", "")).strip()
                rel_label = str(rel.get("relation", "关联")).strip() or "关联"
                if not src or not tgt or src == tgt:
                    continue
                for endpoint in (src, tgt):
                    if not graph.has_node(endpoint):
                        graph.add_node(
                            endpoint,
                            entity_type="concept",
                            description="",
                            source_md5s=[md5],
                            source_files=[filename],
                        )
                        touched_nodes += 1

                if graph.has_edge(src, tgt):
                    edge_attrs = graph.edges[src, tgt]
                    rels = set(edge_attrs.get("relations", []))
                    rels.add(rel_label)
                    md5s = set(edge_attrs.get("source_md5s", []))
                    md5s.add(md5)
                    edge_attrs["relations"] = sorted(rels)
                    edge_attrs["relation"] = "/".join(sorted(rels))
                    edge_attrs["source_md5s"] = sorted(md5s)
                    edge_attrs["weight"] = int(edge_attrs.get("weight", 1)) + 1
                else:
                    graph.add_edge(
                        src,
                        tgt,
                        relation=rel_label,
                        relations=[rel_label],
                        source_md5s=[md5],
                        weight=1,
                    )
                touched_edges += 1

            self.save_graph(user_id, graph)
            logger.info(
                f"【GraphRAG】用户 {user_id} 文档 {filename}({md5[:8]}) 图谱构建完成: "
                f"写入节点 {touched_nodes}, 边 {touched_edges}, 总规模({graph.number_of_nodes()}N/{graph.number_of_edges()}E)"
            )
            return touched_nodes, touched_edges

    def remove_document(self, user_id: str, md5: str) -> tuple[int, int]:
        """
        按文档 MD5 精确回滚/清理用户图谱中的节点与边。
        仅删除完全由该文档引入的孤立节点和边，不影响其他文档共享的实体。
        """
        with self._lock:
            graph = self.load_graph(user_id)
            if graph.number_of_nodes() == 0:
                return 0, 0

            edges_to_remove = []
            for u, v, attrs in graph.edges(data=True):
                md5s = [m for m in attrs.get("source_md5s", []) if m != md5]
                if not md5s:
                    edges_to_remove.append((u, v))
                else:
                    attrs["source_md5s"] = md5s

            graph.remove_edges_from(edges_to_remove)

            nodes_to_remove = []
            for node_id, attrs in graph.nodes(data=True):
                md5s = [m for m in attrs.get("source_md5s", []) if m != md5]
                if not md5s:
                    nodes_to_remove.append(node_id)
                else:
                    attrs["source_md5s"] = md5s

            graph.remove_nodes_from(nodes_to_remove)
            self.save_graph(user_id, graph)
            logger.info(
                f"【GraphRAG】用户 {user_id} 回滚/移除文档 {md5[:8]} 图谱数据: "
                f"删除节点 {len(nodes_to_remove)}, 边 {len(edges_to_remove)}"
            )
            return len(nodes_to_remove), len(edges_to_remove)

    def clear_user_graph(self, user_id: str) -> None:
        """清空用户整个图谱文件"""
        with self._lock:
            for path in (self._json_path(user_id), self._graphml_path(user_id)):
                if os.path.exists(path):
                    os.remove(path)

    def query_subgraph(
        self, user_id: str, query: str, hops: int = 1, max_nodes: int = 20
    ) -> dict[str, Any]:
        """
        根据查询文本匹配用户图谱中的实体并扩展 k-hop 子图，供后续双源检索使用。
        """
        graph = self.load_graph(user_id)
        if graph.number_of_nodes() == 0:
            return {"nodes": [], "edges": [], "triples": []}

        q_lower = (query or "").lower()
        seed_nodes = [
            n for n in graph.nodes() if str(n).lower() in q_lower or q_lower in str(n).lower()
        ]
        if not seed_nodes:
            return {"nodes": [], "edges": [], "triples": []}

        undirected = graph.to_undirected()
        visited = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(hops):
            next_frontier = set()
            for node in frontier:
                for neighbor in undirected.neighbors(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
                        if len(visited) >= max_nodes:
                            break
                if len(visited) >= max_nodes:
                    break
            frontier = next_frontier
            if not frontier or len(visited) >= max_nodes:
                break

        sub = graph.subgraph(visited)
        nodes = [
            {
                "id": n,
                "type": attrs.get("entity_type", "concept"),
                "description": attrs.get("description", ""),
                "source_files": attrs.get("source_files", []),
            }
            for n, attrs in sub.nodes(data=True)
        ]
        edges = []
        triples = []
        for u, v, attrs in sub.edges(data=True):
            rel = attrs.get("relation", "关联")
            edges.append({"source": u, "target": v, "relation": rel, "weight": attrs.get("weight", 1)})
            triples.append(f"{u} -[{rel}]-> {v}")

        return {"nodes": nodes, "edges": edges, "triples": triples}

    def get_stats(self, user_id: str) -> dict[str, Any]:
        """返回用户图谱统计概览"""
        graph = self.load_graph(user_id)
        degrees = sorted(graph.degree(), key=lambda item: item[1], reverse=True)
        top_entities = [
            {
                "name": name,
                "degree": deg,
                "type": graph.nodes[name].get("entity_type", "concept"),
            }
            for name, deg in degrees[:10]
        ]
        return {
            "user_id": user_id,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "top_entities": top_entities,
            "graph_json_exists": os.path.exists(self._json_path(user_id)),
            "graphml_exists": os.path.exists(self._graphml_path(user_id)),
        }


user_graph_store = UserGraphStore()
