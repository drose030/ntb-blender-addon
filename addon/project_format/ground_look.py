"""How the multilayer ground looks; shared by the ground near the road and the far belt, so the two match."""
from __future__ import annotations

# In the order of the mask's channels.
KINDS = ("ground_grass", "ground_grass_dry", "ground_wild_grass", "ground_bare")
DETAIL_NORMAL = "ground_grass"
# The detail textures average 0.5; this brings their brightness back after the multiplication.
MAGIC_MULT = 2.0
# Tint at the extremes of the noise.
GREENER = (0.93, 1.05, 0.92)
BROWNER = (1.07, 0.98, 0.86)
TINT_CELL_M, SHADE_CELL_M = 90.0, 18.0
# Cell size of the noise in metres, the noise value from which the patch shows, and its largest share.
DRY_CELL_M, DRY_FROM, DRY_MAX = 35.0, 0.12, 0.75
WILD_CELL_M, WILD_FROM, WILD_MAX = 22.0, 0.30, 0.55
# A ground material's name ends in its place, except for "open".
PLACES = ("open", "town", "bank")
