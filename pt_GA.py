# import numpy as np

# class pt_GA:
#     def __init__(self, x, y, z, oz, ow, ll_id):
#         self.x = x
#         self.y = y
#         self.z = z
#         self.ox = 0.0
#         self.oy = 0.0
#         self.oz = oz
#         self.ow = ow
#         self.ll_id = ll_id

#     def xyz(self):
#         return np.array([self.x, self.y, self.z])

#     def id(self):
#         return self.ll_id

#     def pt(self):
#         return [self.x, self.y, self.z, self.oz, self.ow]


import numpy as np

class pt_GA:
    def __init__(self, x, y, z, oz, ow, ll_id):
        self.x = x
        self.y = y
        self.z = z
        self.ox = 0.0
        self.oy = 0.0
        self.oz = oz
        self.ow = ow
        self.ll_id = ll_id
        self.s_val = None
        self.d_val = None

    def xyz(self):
        return np.array([self.x, self.y, self.z])

    def id(self):
        return self.ll_id

    def pt(self):
        return [self.x, self.y, self.z, self.oz, self.ow]

    def orientation(self):
        """
        oz, ow를 이용해 yaw(θ)를 구한 뒤,
        XY 평면에서 [cosθ, sinθ, 0] 형태의 방향 벡터를 반환.
        """
        theta = 2.0 * np.arctan2(self.oz, self.ow)  # quaternion -> yaw
        return np.array([np.cos(theta), np.sin(theta), 0.0])