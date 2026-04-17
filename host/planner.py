import heapq
import math
import random

from system_2.host.route_graph import build_core_route_graph


class _Node:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.parent = None


class RRTStarPlanner:
    def __init__(self, environment):
        self.environment = environment
        self.step_len = 5.0
        self.goal_sample_rate = 0.1
        self.search_radius = 20.0
        self.iter_max = 3000
        self.graph_robot_radius = 20.0
        self.graph_neighbor_radius = 95.0
        self.route_candidate_limit = 4
        self.route_connector_waypoint_penalty = 15.0
        self.route_connector_max_length = 120.0
        self.route_graph = build_core_route_graph()

    def plan(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        required_waypoints: list[dict] | None = None,
        allowed_route_node_ids: set[int] | None = None,
    ) -> list[dict]:
        return self.plan_with_metadata(
            start,
            goal,
            required_waypoints=required_waypoints,
            allowed_route_node_ids=allowed_route_node_ids,
        )["path"]

    def plan_with_metadata(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        required_waypoints: list[dict] | None = None,
        allowed_route_node_ids: set[int] | None = None,
    ) -> dict:
        route_graph_result = self._plan_via_route_graph(
            start,
            goal,
            required_waypoints=required_waypoints,
            allowed_route_node_ids=allowed_route_node_ids,
        )
        if route_graph_result["path"]:
            return {
                "path": route_graph_result["path"],
                "used_route_graph": True,
                "route_graph_node_ids": route_graph_result["route_node_ids"],
                "route_graph_restricted": allowed_route_node_ids is not None,
            }

        direct_path = self._plan_direct_route(start, goal, required_waypoints=required_waypoints)
        if direct_path:
            return {
                "path": self.simplify_path(direct_path, tolerance=self.graph_robot_radius),
                "used_route_graph": False,
                "route_graph_node_ids": [],
                "route_graph_restricted": allowed_route_node_ids is not None,
            }
        return {
            "path": [],
            "used_route_graph": False,
            "route_graph_node_ids": [],
            "route_graph_restricted": allowed_route_node_ids is not None,
        }

    def _plan_via_route_graph(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        required_waypoints: list[dict] | None = None,
        allowed_route_node_ids: set[int] | None = None,
    ) -> dict:
        leg_points = [
            {
                "x": float(start[0]),
                "y": float(start[1]),
            }
        ]
        for waypoint in required_waypoints or []:
            leg_points.append(
                {
                    "x": float(waypoint["x"]),
                    "y": float(waypoint["y"]),
                }
            )
        leg_points.append(
            {
                "x": float(goal[0]),
                "y": float(goal[1]),
            }
        )

        route = []
        route_node_ids = []
        for leg_start, leg_goal in zip(leg_points[:-1], leg_points[1:]):
            segment = self._plan_route_graph_leg(
                leg_start,
                leg_goal,
                allowed_route_node_ids=allowed_route_node_ids,
            )
            if not segment["path"]:
                return {
                    "path": [],
                    "route_node_ids": [],
                }
            route = self._append_path(route, segment["path"])
            route_node_ids = self._append_node_ids(route_node_ids, segment["route_node_ids"])
        return {
            "path": route,
            "route_node_ids": route_node_ids,
        }

    def _plan_route_graph_leg(
        self,
        start_point: dict,
        goal_point: dict,
        allowed_route_node_ids: set[int] | None = None,
    ) -> dict:
        start_candidates = self._route_graph_candidates(start_point, allowed_route_node_ids=allowed_route_node_ids)
        goal_candidates = self._route_graph_candidates(goal_point, allowed_route_node_ids=allowed_route_node_ids)
        if not start_candidates or not goal_candidates:
            return {
                "path": [],
                "route_node_ids": [],
            }

        best_path = []
        best_route_node_ids = []
        best_cost = float("inf")
        for start_candidate in start_candidates:
            for goal_candidate in goal_candidates:
                graph_path = self._route_graph_shortest_path(
                    start_candidate["node_id"],
                    goal_candidate["node_id"],
                    allowed_route_node_ids=allowed_route_node_ids,
                )
                if not graph_path["path"]:
                    continue

                merged = []
                merged = self._append_path(merged, start_candidate["path"])
                merged = self._append_path(merged, graph_path["path"])
                merged = self._append_path(
                    merged,
                    list(reversed(goal_candidate["path"])),
                )
                total_cost = (
                    self._path_length(merged)
                    + self._route_connector_penalty(start_candidate["path"])
                    + self._route_connector_penalty(goal_candidate["path"])
                )
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_path = merged
                    best_route_node_ids = graph_path["route_node_ids"]
        return {
            "path": best_path,
            "route_node_ids": best_route_node_ids,
        }

    def _route_graph_candidates(
        self,
        point: dict,
        allowed_route_node_ids: set[int] | None = None,
    ) -> list[dict]:
        candidates = []
        for node_id, node in self.route_graph["nodes"].items():
            if allowed_route_node_ids is not None and node_id not in allowed_route_node_ids:
                continue
            connector = self._plan_direct_route(
                (point["x"], point["y"]),
                (node["x"], node["y"]),
            )
            if not connector:
                continue
            connector_length = self._path_length(connector)
            if connector_length > self.route_connector_max_length:
                continue
            candidates.append(
                {
                    "node_id": node_id,
                    "path": connector,
                    "length": connector_length,
                }
            )
        candidates.sort(key=lambda item: item["length"])
        return candidates[: self.route_candidate_limit]

    def _route_graph_shortest_path(
        self,
        start_node_id: int,
        goal_node_id: int,
        allowed_route_node_ids: set[int] | None = None,
    ) -> dict:
        if (
            allowed_route_node_ids is not None
            and (start_node_id not in allowed_route_node_ids or goal_node_id not in allowed_route_node_ids)
        ):
            return {
                "path": [],
                "route_node_ids": [],
            }
        if start_node_id == goal_node_id:
            node = self.route_graph["nodes"][start_node_id]
            return {
                "path": [
                    {
                        "x": float(node["x"]),
                        "y": float(node["y"]),
                    }
                ],
                "route_node_ids": [start_node_id],
            }

        distances = {start_node_id: 0.0}
        parents: dict[int, int] = {}
        queue = [(0.0, start_node_id)]

        while queue:
            current_cost, current_id = heapq.heappop(queue)
            if current_id == goal_node_id:
                break
            if current_cost > distances.get(current_id, float("inf")):
                continue
            for edge in self.route_graph["adjacency"][current_id]:
                next_id = edge["to"]
                if allowed_route_node_ids is not None and next_id not in allowed_route_node_ids:
                    continue
                candidate_cost = current_cost + edge["length"]
                if candidate_cost >= distances.get(next_id, float("inf")):
                    continue
                distances[next_id] = candidate_cost
                parents[next_id] = current_id
                heapq.heappush(queue, (candidate_cost, next_id))

        if goal_node_id not in distances:
            return {
                "path": [],
                "route_node_ids": [],
            }

        node_ids = [goal_node_id]
        current_id = goal_node_id
        while current_id != start_node_id:
            current_id = parents[current_id]
            node_ids.append(current_id)
        node_ids.reverse()

        path = []
        for current_id, next_id in zip(node_ids[:-1], node_ids[1:]):
            edge = self._route_graph_edge(current_id, next_id)
            if edge is None:
                return {
                    "path": [],
                    "route_node_ids": [],
                }
            current_node = self.route_graph["nodes"][current_id]
            next_node = self.route_graph["nodes"][next_id]
            edge_points = [
                {
                    "x": float(current_node["x"]),
                    "y": float(current_node["y"]),
                }
            ]
            edge_points.extend(
                {
                    "x": float(point["x"]),
                    "y": float(point["y"]),
                }
                for point in edge["via"]
            )
            edge_points.append(
                {
                    "x": float(next_node["x"]),
                    "y": float(next_node["y"]),
                }
            )
            path = self._append_path(path, edge_points)
        return {
            "path": path,
            "route_node_ids": node_ids,
        }

    def _route_graph_edge(self, start_node_id: int, goal_node_id: int) -> dict | None:
        for edge in self.route_graph["adjacency"][start_node_id]:
            if edge["to"] == goal_node_id:
                return edge
        return None

    def _plan_direct_route(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        required_waypoints: list[dict] | None = None,
    ) -> list[dict]:
        leg_points = [
            {
                "x": float(start[0]),
                "y": float(start[1]),
            }
        ]
        for waypoint in required_waypoints or []:
            leg_points.append(
                {
                    "x": float(waypoint["x"]),
                    "y": float(waypoint["y"]),
                }
            )
        leg_points.append(
            {
                "x": float(goal[0]),
                "y": float(goal[1]),
            }
        )

        path = []
        for leg_start, leg_goal in zip(leg_points[:-1], leg_points[1:]):
            segment = self._plan_direct_leg(
                (leg_start["x"], leg_start["y"]),
                (leg_goal["x"], leg_goal["y"]),
            )
            if not segment:
                return []
            path = self._append_path(path, segment)
        return path

    def _plan_direct_leg(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
    ) -> list[dict]:
        graph_path = self._plan_with_checkpoints(start, goal)
        if graph_path:
            return self.simplify_path(graph_path, tolerance=self.graph_robot_radius)

        start_node = _Node(*start)
        goal_node = _Node(*goal)
        vertices = [start_node]

        for _ in range(self.iter_max):
            rand_node = self._sample(goal_node)
            near_node = self._nearest(vertices, rand_node)
            new_node = self._steer(near_node, rand_node)
            if new_node is None or self.environment.is_collision(new_node.x, new_node.y):
                continue

            near_indices = self._near(vertices, new_node)
            vertices.append(new_node)
            if near_indices:
                self._choose_parent(vertices, new_node, near_indices)
                self._rewire(vertices, new_node, near_indices)

            if self._distance((new_node.x, new_node.y), (goal_node.x, goal_node.y)) <= self.step_len:
                goal_node.parent = new_node
                return self._extract_path(goal_node)

        return []

    def _plan_with_checkpoints(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
    ) -> list[dict]:
        nodes = [
            {
                "id": "start",
                "x": float(start[0]),
                "y": float(start[1]),
                "kind": "endpoint",
            }
        ]
        nodes.extend(self.environment.navigation_checkpoints)
        nodes.append(
            {
                "id": "goal",
                "x": float(goal[0]),
                "y": float(goal[1]),
                "kind": "endpoint",
            }
        )

        edges = {node["id"]: [] for node in nodes}
        for idx, node in enumerate(nodes):
            for other in nodes[idx + 1 :]:
                dist = self._distance((node["x"], node["y"]), (other["x"], other["y"]))
                if dist > self.graph_neighbor_radius and "endpoint" not in {node["kind"], other["kind"]}:
                    continue
                if not self.environment.is_segment_collision_free(
                    (node["x"], node["y"]),
                    (other["x"], other["y"]),
                    robot_radius=self.graph_robot_radius,
                ):
                    continue
                edges[node["id"]].append((other["id"], dist))
                edges[other["id"]].append((node["id"], dist))

        route = self._shortest_path(nodes, edges, "start", "goal")
        if not route:
            return []
        return [{"x": node["x"], "y": node["y"]} for node in route]

    @staticmethod
    def _shortest_path(nodes, edges, start_id: str, goal_id: str):
        node_map = {node["id"]: node for node in nodes}
        distances = {start_id: 0.0}
        parents = {}
        queue = [(0.0, start_id)]

        while queue:
            current_cost, current_id = heapq.heappop(queue)
            if current_id == goal_id:
                break
            if current_cost > distances.get(current_id, float("inf")):
                continue
            for next_id, edge_cost in edges[current_id]:
                candidate_cost = current_cost + edge_cost
                if candidate_cost >= distances.get(next_id, float("inf")):
                    continue
                distances[next_id] = candidate_cost
                parents[next_id] = current_id
                heapq.heappush(queue, (candidate_cost, next_id))

        if goal_id not in distances:
            return []

        route = [node_map[goal_id]]
        current_id = goal_id
        while current_id != start_id:
            current_id = parents[current_id]
            route.append(node_map[current_id])
        route.reverse()
        return route

    def _sample(self, goal_node):
        if random.random() < self.goal_sample_rate:
            return goal_node
        return _Node(
            random.uniform(self.environment.x_range[0] + 10.0, self.environment.x_range[1] - 10.0),
            random.uniform(self.environment.y_range[0] + 10.0, self.environment.y_range[1] - 10.0),
        )

    def _nearest(self, vertices, node):
        return min(vertices, key=lambda item: self._distance((item.x, item.y), (node.x, node.y)))

    def _steer(self, node_start, node_goal):
        dx = node_goal.x - node_start.x
        dy = node_goal.y - node_start.y
        dist = math.hypot(dx, dy)
        if dist == 0:
            return None
        if dist <= self.step_len:
            node_new = _Node(node_goal.x, node_goal.y)
        else:
            theta = math.atan2(dy, dx)
            node_new = _Node(
                node_start.x + self.step_len * math.cos(theta),
                node_start.y + self.step_len * math.sin(theta),
            )
        node_new.parent = node_start
        return node_new

    def _near(self, vertices, node_new):
        n = len(vertices) + 1
        radius = min(self.search_radius * math.sqrt(math.log(n) / n), self.step_len * 2)
        return [
            idx for idx, node in enumerate(vertices)
            if self._distance((node.x, node.y), (node_new.x, node_new.y)) <= radius
            and not self.environment.is_collision(node.x, node.y)
        ]

    def _choose_parent(self, vertices, node_new, near_indices):
        costs = [
            self._cost(vertices[idx]) + self._distance((vertices[idx].x, vertices[idx].y), (node_new.x, node_new.y))
            for idx in near_indices
        ]
        node_new.parent = vertices[near_indices[costs.index(min(costs))]]

    def _rewire(self, vertices, node_new, near_indices):
        new_cost = self._cost(node_new)
        for idx in near_indices:
            node = vertices[idx]
            candidate_cost = new_cost + self._distance((node.x, node.y), (node_new.x, node_new.y))
            if candidate_cost < self._cost(node):
                node.parent = node_new

    def _cost(self, node):
        total = 0.0
        current = node
        while current.parent is not None:
            total += self._distance((current.x, current.y), (current.parent.x, current.parent.y))
            current = current.parent
        return total

    def _extract_path(self, node_end):
        path = []
        current = node_end
        while current is not None:
            path.append({"x": float(current.x), "y": float(current.y)})
            current = current.parent
        path.reverse()
        return self.simplify_path(path)

    def simplify_path(self, path: list[dict], tolerance: float = 18.0) -> list[dict]:
        if len(path) <= 2:
            return path
        simplified = [path[0]]
        current_idx = 0
        while current_idx < len(path) - 1:
            furthest_idx = current_idx + 1
            for idx in range(current_idx + 2, len(path)):
                if self._line_is_free(path[current_idx], path[idx], tolerance):
                    furthest_idx = idx
            simplified.append(path[furthest_idx])
            current_idx = furthest_idx
        return simplified

    def _line_is_free(self, p1, p2, tolerance):
        return self.environment.is_segment_collision_free(
            (p1["x"], p1["y"]),
            (p2["x"], p2["y"]),
            robot_radius=tolerance,
        )

    @staticmethod
    def _append_path(path: list[dict], segment: list[dict]) -> list[dict]:
        if not segment:
            return path
        if not path:
            return [
                {
                    "x": float(point["x"]),
                    "y": float(point["y"]),
                }
                for point in segment
            ]
        merged = list(path)
        start_index = 1 if (
            abs(path[-1]["x"] - segment[0]["x"]) < 1e-6
            and abs(path[-1]["y"] - segment[0]["y"]) < 1e-6
        ) else 0
        for point in segment[start_index:]:
            merged.append(
                {
                    "x": float(point["x"]),
                    "y": float(point["y"]),
                }
            )
        return merged

    @staticmethod
    def _append_node_ids(node_ids: list[int], segment_node_ids: list[int]) -> list[int]:
        if not segment_node_ids:
            return node_ids
        if not node_ids:
            return [int(node_id) for node_id in segment_node_ids]
        merged = list(node_ids)
        start_index = 1 if node_ids[-1] == segment_node_ids[0] else 0
        merged.extend(int(node_id) for node_id in segment_node_ids[start_index:])
        return merged

    @staticmethod
    def _path_length(path: list[dict]) -> float:
        if len(path) < 2:
            return 0.0
        total = 0.0
        for start, end in zip(path[:-1], path[1:]):
            total += math.hypot(end["x"] - start["x"], end["y"] - start["y"])
        return total

    def _route_connector_penalty(self, path: list[dict]) -> float:
        return max(0, len(path) - 2) * self.route_connector_waypoint_penalty

    @staticmethod
    def _distance(p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])
