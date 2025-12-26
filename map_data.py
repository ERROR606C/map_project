from enum import IntEnum

import numpy as np
from pydantic import BaseModel

class Terrain(IntEnum):
    WATER = 0
    PLAINS = 1
    MOUNTAIN = 2
    SNOWY_TOP = 3

class Pixel:
    def __init__(self, x: int, y: int, terrain: Terrain, z: float):
        self.x = x
        self.y = y
        self.terrain = terrain
        self.z = z
        self.parent: Pixel | None = None
        self.f = np.inf
        self.g = np.inf
        self.h = np.inf

    def __repr__(self):
        return f"Pixel(x={self.x}, y={self.y}, z={self.z:.2f}, terrain={self.terrain.name})"


class TerrainMap:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.heights = np.zeros((height, width), dtype=np.float32)
        self.terrain = np.zeros((height, width), dtype=np.int32)
        self.water_frequency = 0
        self.mountain_frequency = 0
        self.plain_frequency = 0

        # persistent Pixel grid
        self.pixels = [[Pixel(x, y, Terrain(self.terrain[y, x]), float(self.heights[y, x]))
                        for x in range(width)] for y in range(height)]

    def reset_pathfinding_fields(self):

        for row in self.pixels:
            for px in row:
                px.f = np.inf
                px.g = np.inf
                px.h = np.inf
                px.parent = None

    def set_pixel_terrain(self, x: int, y: int, terrain: Terrain):
        self.terrain[y, x] = terrain
        self.pixels[y][x].terrain = terrain  # keep in sync

    def set_pixel_height(self, x: int, y: int, z: float):
        self.heights[y, x] = z
        self.pixels[y][x].z = z  # keep in sync

    def get_pixel(self, x: int, y: int) -> Pixel:
        return self.pixels[y][x]

    def neighbors(self, x: int, y: int, diag: bool = True):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if diag:
            directions += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                yield self.get_pixel(nx, ny)