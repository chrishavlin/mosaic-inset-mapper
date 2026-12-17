import math

# Lengths are in mosaic pixels unless a name says otherwise.
NORM_SIGMA = 20.0
BORDER_MARGIN = 8
SIFT_TILE = 2048
SIFT_TILE_OVERLAP = 128
DEFAULT_SCALE_RANGE = (0.1, 1.5)
SCALE_STEP = math.sqrt(2)
RATIO_TEST = 0.85
RANSAC_TOL = 4.0
RANSAC_ITERS = 20000
MIN_FIT_MATCHES = 5
MAX_CANDIDATES = 5

GROUP_POSE = (4.0, 1.06)  # rotation in degrees, scale ratio
SAME_PLACE_POSE = (15.0, 1.25)
GROUP_SHIFT_FRACTION = 0.25  # of the outline's diagonal

BLOCK_GRID = (6, 5)  # columns, rows
BLOCK_SEARCH = 6
BLOCK_MIN_STD = 0.25  # in normalized units; flatter blocks are not scored
BLOCK_MIN_CORR = 0.5
MIN_USABLE_BLOCKS = 10
SPREAD_GRID = (4, 4)

# Provisional: set from two samples and their mismatched pairs.
MATCHED = {"features": 20, "spread": 0.4, "blocks": 0.6, "margin": 2.0}
REVIEW = {"features": 8, "spread": 0.2, "blocks": 0.3, "margin": 1.2}
