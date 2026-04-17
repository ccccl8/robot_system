import math

from tag_odometry.tag_map import load_obstacle_rects, load_obstacle_tag_navigation_specs


class FieldEnvironment:
    def __init__(self):
        self.x_range = (0.0, 300.0)
        self.y_range = (0.0, 300.0)
        # 矩形障碍物：(x_min, y_min, x_max, y_max)
        # 数据来自 tag_map.load_obstacle_rects()，即从 4 个 Tag 角点计算得出的障碍物实际包围盒
        raw_rects = load_obstacle_rects()
        self.obstacles: list[tuple[float, float, float, float]] = [
            (
                float(raw_rects[k]["lower_right"][0]),  # x_min
                float(raw_rects[k]["lower_right"][1]),  # y_min
                float(raw_rects[k]["upper_left"][0]),   # x_max
                float(raw_rects[k]["upper_left"][1]),   # y_max
            )
            for k in raw_rects
        ]
        self.boundary_margin = 5.0
        self.navigation_checkpoints = self._build_navigation_checkpoints()
        self.tag_navigation_checkpoints = self._build_tag_navigation_checkpoints()

    def is_in_bounds(self, x: float, y: float, margin: float | None = None) -> bool:
        bound = self.boundary_margin if margin is None else margin
        return (
            self.x_range[0] + bound <= x <= self.x_range[1] - bound
            and self.y_range[0] + bound <= y <= self.y_range[1] - bound
        )

    def is_collision(self, x: float, y: float, robot_radius: float = 20.0) -> bool:
        """点是否与任意矩形障碍物碰撞（圆形机器人膨胀模型）。"""
        if not self.is_in_bounds(x, y):
            return True
        for x_min, y_min, x_max, y_max in self.obstacles:
            # 将矩形按 robot_radius 膨胀后做 AABB 检测
            if x_min - robot_radius <= x <= x_max + robot_radius and y_min - robot_radius <= y <= y_max + robot_radius:
                return True
        return False

    def is_segment_collision_free(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        robot_radius: float = 20.0,
        sample_step: float = 5.0,
    ) -> bool:
        """线段是否与矩形障碍物碰撞（圆形机器人膨胀模型）。"""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return not self.is_collision(start[0], start[1], robot_radius=robot_radius)
        steps = max(int(dist / sample_step), 1)
        for step in range(steps + 1):
            t = step / steps
            x = start[0] + t * dx
            y = start[1] + t * dy
            if self.is_collision(x, y, robot_radius=robot_radius):
                return False
        return True

    def _build_navigation_checkpoints(self) -> list[dict]:
        checkpoints = []
        checkpoint_id = 0
        for x in (40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 260.0):
            for y in (40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 260.0):
                if self.is_collision(x, y, robot_radius=20.0):
                    continue
                checkpoint_id += 1
                checkpoints.append(
                    {
                        "id": f"grid-{checkpoint_id:02d}",
                        "x": x,
                        "y": y,
                        "kind": "grid",
                    }
                )

        obstacle_rects = load_obstacle_rects()
        for tag_id, rect in obstacle_rects.items():
            center = rect["center"]
            size_xy = rect["size_xy"]
            half_w = float(size_xy[0]) / 2.0
            half_h = float(size_xy[1]) / 2.0
            ring_points = [
                (float(center[0]), float(center[1] - half_h - 28.0)),
                (float(center[0] + half_w + 28.0), float(center[1])),
                (float(center[0]), float(center[1] + half_h + 28.0)),
                (float(center[0] - half_w - 28.0), float(center[1])),
            ]
            for idx, (x, y) in enumerate(ring_points, start=1):
                if self.is_collision(x, y, robot_radius=20.0):
                    continue
                checkpoints.append(
                    {
                        "id": f"obs-{tag_id}-{idx}",
                        "x": x,
                        "y": y,
                        "kind": "obstacle_ring",
                    }
                )
        return checkpoints

    def _build_tag_navigation_checkpoints(self) -> dict:
        tag_specs = load_obstacle_tag_navigation_specs()
        tag_checkpoints = {}
        for tag_id, spec in tag_specs.items():
            center = spec["tag_center_xy"]
            outward = spec["outward_normal_xy"]
            candidates = []
            for distance_cm in (42.0, 48.0, 56.0):
                point = center + outward * distance_cm
                x = float(point[0])
                y = float(point[1])
                if self.is_collision(x, y, robot_radius=20.0):
                    continue
                candidates.append(
                    {
                        "id": f"tag-{tag_id}-approach-{int(distance_cm)}",
                        "x": x,
                        "y": y,
                        "kind": "tag_approach",
                        "tag_id": int(tag_id),
                    }
                )
            tag_checkpoints[tag_id] = candidates
        return tag_checkpoints
