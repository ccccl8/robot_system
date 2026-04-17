import numpy as np


OBSTACLE_ORIGINS = {
    "1": [196, 10],
    "4": [216, 5],
    "3": [221, 25],
    "2": [201, 30],
    "7": [116.5, 11.5],
    "6": [136.5, 6.5],
    "5": [141.5, 26.5],
    "8": [121.5, 31.5],
    "10": [14.5, 59.5],
    "9": [34.5, 54.5],
    "12": [39.5, 74.5],
    "11": [19.5, 79.5],
    "13": [69.5, 186],
    "14": [89.5, 181],
    "16": [94.5, 201],
    "15": [74.5, 206],
    "19": [92, 268],
    "18": [112, 263],
    "17": [117, 283],
    "20": [97, 288],
    "21": [154.5, 189],
    "22": [174.5, 184],
    "23": [179.5, 204],
    "24": [159.5, 209],
    "26": [235.0, 251.5],
    "28": [255.0, 246.5],
    "27": [260.0, 266.5],
    "25": [240.0, 271.5],
    "29": [235.5, 150.8],
    "32": [255.5, 145.8],
    "31": [260.5, 165.8],
    "30": [240.5, 170.8],
    "35": [158, 90],
    "36": [178, 85],
    "33": [183, 105],
    "34": [163, 110],
}

OBSTACLE_GROUPS = [
    ("1", "4", "3", "2"),
    ("7", "6", "5", "8"),
    ("10", "9", "12", "11"),
    ("13", "14", "16", "15"),
    ("19", "18", "17", "20"),
    ("21", "22", "23", "24"),
    ("26", "28", "27", "25"),
    ("29", "32", "31", "30"),
    ("35", "36", "33", "34"),
]

X_NEGATIVE_TAGS = {"1", "7", "10", "13", "19", "21", "26", "29", "35"}
Y_NEGATIVE_TAGS = {"4", "6", "9", "14", "18", "22", "28", "32", "36"}
X_POSITIVE_TAGS = {"3", "5", "12", "16", "17", "23", "27", "31", "33"}
Y_POSITIVE_TAGS = {"2", "8", "11", "15", "20", "24", "25", "30", "34"}


def load_obstacle_rects() -> dict[str, dict[str, object]]:
    obstacle_rects = {}
    for group in OBSTACLE_GROUPS:
        x_neg_id, y_neg_id, x_pos_id, y_pos_id = group
        lower_right = np.array(
            [
                OBSTACLE_ORIGINS[x_neg_id][0],
                OBSTACLE_ORIGINS[y_neg_id][1],
            ],
            dtype=np.float64,
        )
        upper_left = np.array(
            [
                OBSTACLE_ORIGINS[x_pos_id][0],
                OBSTACLE_ORIGINS[y_pos_id][1],
            ],
            dtype=np.float64,
        )
        obstacle_rects[x_neg_id] = {
            "tag_ids": group,
            "lower_right": lower_right,
            "upper_left": upper_left,
            "center": (lower_right + upper_left) / 2.0,
            "size_xy": upper_left - lower_right,
        }
    return obstacle_rects


def load_tag_pos() -> dict[str, np.ndarray]:
    def expand(origin_xy):
        origin = np.array([origin_xy[0], origin_xy[1], 0.0], dtype=np.float64)
        corners = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [5.0, 5.0, 0.0],
                [5.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return corners + origin

    def expand_obstacle(tag_id, origin_xy):
        origin = np.array([origin_xy[0], origin_xy[1], 39.8], dtype=np.float64)
        x_neg_shift = np.array(
            [[0.0, 0.0, 0.0], [0.0, -5.0, 0.0], [0.0, -5.0, -5.0], [0.0, 0.0, -5.0]],
            dtype=np.float64,
        )
        y_neg_shift = np.array(
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, -5.0], [0.0, 0.0, -5.0]],
            dtype=np.float64,
        )
        x_pos_shift = np.array(
            [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 5.0, -5.0], [0.0, 0.0, -5.0]],
            dtype=np.float64,
        )
        y_pos_shift = np.array(
            [[0.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [-5.0, 0.0, -5.0], [0.0, 0.0, -5.0]],
            dtype=np.float64,
        )

        if tag_id in X_NEGATIVE_TAGS:
            shift = x_neg_shift
        elif tag_id in Y_NEGATIVE_TAGS:
            shift = y_neg_shift
        elif tag_id in X_POSITIVE_TAGS:
            shift = x_pos_shift
        elif tag_id in Y_POSITIVE_TAGS:
            shift = y_pos_shift
        else:
            raise KeyError(f"Unknown obstacle tag id: {tag_id}")
        return shift + origin

    tag_poses = {}
    tag_poses["37"] = expand([166, 287])
    tag_poses["38"] = expand([231.3, 287.5])
    tag_poses["39"] = expand([9.5, 250])
    tag_poses["40"] = expand([48.7, 266])
    tag_poses["41"] = expand([279.5, 255])
    tag_poses["42"] = expand([278, 182])
    tag_poses["43"] = expand([271.5, 36])
    tag_poses["44"] = expand([263, 108])
    tag_poses["45"] = expand([225, 126])
    tag_poses["46"] = expand([226.1, 62])
    tag_poses["47"] = expand([114.2, 60])
    tag_poses["48"] = expand([65.5, 23])
    tag_poses["49"] = expand([22.5, 24.5])
    tag_poses["50"] = expand([80, 95])
    tag_poses["51"] = expand([12.4, 142])
    tag_poses["52"] = expand([12.5, 187])
    tag_poses["53"] = expand([126, 237])
    tag_poses["54"] = expand([143, 141])
    tag_poses["55"] = expand([80.5, 148])
    tag_poses["56"] = expand([164, 54.4])
    tag_poses["57"] = expand([239, 213.5])
    tag_poses["58"] = expand([205, 241])
    tag_poses["59"] = expand([199.5, 141.5])
    tag_poses["60"] = expand([78.5, 236.5])
    tag_poses["61"] = expand([122, 156.5])

    for tag_id, origin_xy in OBSTACLE_ORIGINS.items():
        tag_poses[tag_id] = expand_obstacle(tag_id, origin_xy)

    return tag_poses


def load_obstacle_tag_navigation_specs() -> dict[str, dict[str, np.ndarray | float]]:
    tag_poses = load_tag_pos()
    specs = {}
    for tag_id in OBSTACLE_ORIGINS:
        corners = tag_poses[tag_id]
        center_xy = np.mean(corners[:, :2], axis=0)
        if tag_id in X_NEGATIVE_TAGS:
            outward_normal = np.array([-1.0, 0.0], dtype=np.float64)
        elif tag_id in X_POSITIVE_TAGS:
            outward_normal = np.array([1.0, 0.0], dtype=np.float64)
        elif tag_id in Y_NEGATIVE_TAGS:
            outward_normal = np.array([0.0, -1.0], dtype=np.float64)
        elif tag_id in Y_POSITIVE_TAGS:
            outward_normal = np.array([0.0, 1.0], dtype=np.float64)
        else:
            raise KeyError(f"Unknown obstacle tag id: {tag_id}")

        desired_forward = -outward_normal
        desired_yaw_deg = float(np.degrees(np.arctan2(desired_forward[1], desired_forward[0])))
        specs[tag_id] = {
            "tag_center_xy": center_xy,
            "outward_normal_xy": outward_normal,
            "desired_yaw_deg": desired_yaw_deg,
        }
    return specs
