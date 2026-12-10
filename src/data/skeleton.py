"""Skeleton definitions shared by UI-PRMD (Kinect v2) and MediaPipe Pose.

Source for the Kinect joint order: Vakanski et al. (2018), Data 3(1):2, Table 2.
Indices below are 0-based (paper uses 1-based).

ASSUMPTIONS TO VERIFY ON THE REAL FILES (run src/data/inspect_uiprmd.py):
  1. KINECT_PARENTS (the parent of each joint) follows the standard Brekel/Kinect tree.
     The paper names the joints but does not print the tree.
  2. A joint named after a bone ("Left upper arm") sits at the START of that bone
     (i.e. at the shoulder). Confirm with the skeleton plot.
"""

KINECT_JOINTS = [
    "waist", "spine", "chest", "neck", "head", "head_tip",
    "l_collar", "l_upper_arm", "l_forearm", "l_hand",
    "r_collar", "r_upper_arm", "r_forearm", "r_hand",
    "l_upper_leg", "l_lower_leg", "l_foot", "l_toes",
    "r_upper_leg", "r_lower_leg", "r_foot", "r_toes",
]
N_KINECT = len(KINECT_JOINTS)  # 22

# Parent index for each joint (-1 = root). ASSUMPTION 1.
KINECT_PARENTS = [
    -1, 0, 1, 2, 3, 4,      # waist -> spine -> chest -> neck -> head -> head_tip
    2, 6, 7, 8,             # chest -> l_collar -> l_upper_arm -> l_forearm -> l_hand
    2, 10, 11, 12,          # chest -> r_collar -> r_upper_arm -> r_forearm -> r_hand
    0, 14, 15, 16,          # waist -> l_upper_leg -> l_lower_leg -> l_foot -> l_toes
    0, 18, 19, 20,          # waist -> r_upper_leg -> r_lower_leg -> r_foot -> r_toes
]

# The common skeleton used by every model: name -> (Kinect index, MediaPipe landmark index)
COMMON_JOINTS = {
    "l_shoulder": (7, 11),
    "r_shoulder": (11, 12),
    "l_elbow":    (8, 13),
    "r_elbow":    (12, 14),
    "l_wrist":    (9, 15),
    "r_wrist":    (13, 16),
    "l_hip":      (14, 23),
    "r_hip":      (18, 24),
    "l_knee":     (15, 25),
    "r_knee":     (19, 26),
    "l_ankle":    (16, 27),
    "r_ankle":    (20, 28),
}
OPTIONAL_TOES = {"l_toe": (17, 31), "r_toe": (21, 32)}

COMMON_NAMES = list(COMMON_JOINTS)
KINECT_COMMON_IDX = [v[0] for v in COMMON_JOINTS.values()]
MEDIAPIPE_COMMON_IDX = [v[1] for v in COMMON_JOINTS.values()]

# Bones of the common skeleton, for plotting and sanity checks
COMMON_BONES = [
    ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
]

MOVEMENTS = {
    1: "deep_squat", 2: "hurdle_step", 3: "inline_lunge", 4: "side_lunge",
    5: "sit_to_stand", 6: "standing_active_straight_leg_raise",
    7: "standing_shoulder_abduction", 8: "standing_shoulder_extension",
    9: "standing_shoulder_internal_external_rotation", 10: "standing_shoulder_scaption",
}
MOVEMENTS_IN_SCOPE = [1, 3]  # deep squat, inline lunge (side lunge m04 optional)
