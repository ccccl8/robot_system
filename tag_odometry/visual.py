# -------------------- 相机标定参数 --------------------
import numpy as np

# Robot 22
# 内参矩阵 (3x3)
camera_matrix = np.array([
    [198.8909,        0, 320.5474],
    [       0, 198.6104, 243.9289],
    [       0,        0,        1]
], dtype=np.float64)

# 畸变系数
dist_coeffs = np.array([0.126475, -0.047222, 0, 0], dtype=np.float64)



# # Robot 13
# # 内参矩阵 (3x3)
# camera_matrix = np.array([
#     [198.9736,        0, 288.0851],
#     [       0, 198.9669, 217.5484],
#     [       0,        0,        1]
# ], dtype=np.float64)

# # 畸变系数
# dist_coeffs = np.array([0.212731, -0.145725, 0, 0], dtype=np.float64)