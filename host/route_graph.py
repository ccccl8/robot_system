import math


CORE_ROUTE_NODE_IDS = (
    47,
    55,
    60,
    61,
    62,
    53,
    56,
    46,
    45,
    59,
    58,
)

# 这些坐标不是直接取 tag 中心，而是手工吸附到道路中心线上。
# 这样一条走廊上的相邻节点会严格落在同一条横线/竖线上，
# 执行层看到的是正交边，而不是被测量误差扰动出来的斜边。
CORE_ROUTE_NODE_COORDS = {
    47: {"x": 120.0, "y": 60.0},
    55: {"x": 80.0, "y": 150.0},
    60: {"x": 80.0, "y": 240.0},
    61: {"x": 120.0, "y": 150.0},
    62: {"x": 205.0, "y": 200.0},
    53: {"x": 120.0, "y": 240.0},
    56: {"x": 170.0, "y": 60.0},
    46: {"x": 215.0, "y": 60.0},
    45: {"x": 215.0, "y": 100.0},
    59: {"x": 210.0, "y": 150.0},
    58: {"x": 205.0, "y": 240.0},
}

# 这是一张手工约束的道路骨架图。机器人进入场地内部后，优先沿这些节点和边规划，
# 把转向限制在路口附近，而不是在通道中间做任意角度对齐。
CORE_ROUTE_EDGE_SPECS = (
    {"a": 47, "b": 61},
    {"a": 55, "b": 61},
    {"a": 61, "b": 53},
    {"a": 53, "b": 60},
    {"a": 47, "b": 56},
    {"a": 56, "b": 46},
    {"a": 61, "b": 59},
    {"a": 59, "b": 45},
    {"a": 45, "b": 46},
    {"a": 59, "b": 62},
    {"a": 62, "b": 58},
    {"a": 53, "b": 58},
)


def build_core_route_graph() -> dict:
    nodes = {}
    adjacency = {}

    for tag_id in CORE_ROUTE_NODE_IDS:
        center_x = float(CORE_ROUTE_NODE_COORDS[tag_id]["x"])
        center_y = float(CORE_ROUTE_NODE_COORDS[tag_id]["y"])
        nodes[tag_id] = {
            "id": tag_id,
            "tag_id": tag_id,
            "x": center_x,
            "y": center_y,
            "kind": "floor_route_tag",
        }
        adjacency[tag_id] = []

    for spec in CORE_ROUTE_EDGE_SPECS:
        node_a = spec["a"]
        node_b = spec["b"]
        via = [
            {
                "x": float(point["x"]),
                "y": float(point["y"]),
            }
            for point in spec.get("via", [])
        ]
        adjacency[node_a].append(
            {
                "to": node_b,
                "via": via,
                "length": _polyline_length([_node_point(nodes[node_a])] + via + [_node_point(nodes[node_b])]),
            }
        )
        adjacency[node_b].append(
            {
                "to": node_a,
                "via": list(reversed(via)),
                "length": _polyline_length([_node_point(nodes[node_b])] + list(reversed(via)) + [_node_point(nodes[node_a])]),
            }
        )

    return {
        "nodes": nodes,
        "adjacency": adjacency,
    }


def _node_point(node: dict) -> dict:
    return {
        "x": float(node["x"]),
        "y": float(node["y"]),
    }


def _polyline_length(points: list[dict]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for start, end in zip(points[:-1], points[1:]):
        total += math.hypot(end["x"] - start["x"], end["y"] - start["y"])
    return total
