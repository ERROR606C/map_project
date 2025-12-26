import heapq
import itertools
from collections import deque
from typing import List

import numpy as np

from map_data import Pixel, TerrainMap, Terrain


def a_star_search(start: Pixel, destination: Pixel, map: TerrainMap) -> List[Pixel] | None:
    """
        A variation of a* heuristic search for efficient path finding.

        Takes as input the two pixels representing the starting and destination points.

        Returns a sequence of paths to represent a path connecting the two, or None if such a path does not exist.

        GENERAL CONSIDERATIONS:
        - We consider that the agent may move on the diagonals and on the sides: Up/Down/Left/Right (Like a King in Chess)
        - The agent is constrained by the bounds of the map.
        - The agent may not cross water bodies or hills that are way too steep (atan(dz/sqrt(dx^2 + dy^2)) > limit angle)
        - We consider a road too steep if the slope angle is higher than pi/4 (for now)

        PROCEDURE:
        - First we need to determine if the destination is _reachable_ from the starting point.
            -> We do this by starting a _Breadth-First Search_ algorithm.
        - When doing this initial traversal, we can pre-compute? Distances between adjacent pixels and diagonals.
        - We need to use the following formulas for distances:
           -> Distance between two adjacent pixels: d = sqrt(dx**2 + dy**2 + dz**2)
           -> Distance between pixel and destination: combine z axis distance with _diagonal_ distance:
               -> d' = sqrt(h**2 + dz**2) where h = (dx+dy) + (sqrt2 - 2) * min(dx+dy)

        - Now we need to compose the actual a* search. We wish to minimize _time_ to reach the destination
          -> We move fast in plains, but mountains are risky so we will be slower. Snowy tops make us even slower!
          -> Introduce the terrain factor k which reads: k(plains) = 1, k(mountains) = 2, k(snowy_tops) = 3

        - We have all the variables. Now we need to estimate total time given a path taken to reach destination.
         -> f(pixel) = g(start, pixel) + h(pixel, destination)
         -> g(a,b) = time taken to reach b from a | h(c,d) time _estimated_ to reach d from c
         -> Compute g iteratively: g(a_1, a_n) = g(a_1, a_2) + g(a_2, a_n) where a_2 is on path from a_2 to a_n
         -> g(a_1, a_n) = g(a_1, a_n-1) + d(a_n-1, a_n) * k(a_n)
         -> The heuristic function h should take into account the position where we are and make an assumption about the path
         -> If we are in a mountain, the vicinity is also likely mountainous, same for the plains...
         -> we cannot make an assumption of the terrain we will encounter (even if we knew the distribution) all the way to the goal
         -> though we should introduce a penalty: h(a_n, d) = d(a_n, d) ((1-percentage) + k(a_n))

         Reasoning: If we enter a mountain, and 16% of traversable tiles are mountains, MLE for distance traversing mountains
         to destination is 16% (if we found a plains path we would have avoided the mountain)
         The rest of 84% is non-mountainous (we can look to fine tune this). The idea is to discourage taking disadvantageous terrains.

         If we enter a snowy top, then out of that 16%, take 10% as mountains and 90% as snowy tops.
    """
    # FOR DEBUGGING
    # is_destination_reachable = check_connectivity(start, destination, map)
    #if not is_destination_reachable:
    #    return None
    counter = itertools.count() # something to ensure uniqueness
    # Immediately exit if we have selected an invalid start point or destination
    if start.terrain == Terrain.WATER or destination.terrain == Terrain.WATER:
        return None

    if start == destination:
        return [start]

    visited_nodes = set()
    mountain_to_plains_ratio = map.mountain_frequency / (map.plain_frequency+map.mountain_frequency)
    open_list = [] # Open list keeps a priority queue of the nodes to visit ordered by the f value
    heapq.heappush(open_list, (0, next(counter), start))
    start.g, start.h, start.f = 0, 0, 0 # init the start with no values
    found_dest = False
    while len(open_list) > 0:
        current_pixel: Pixel = heapq.heappop(open_list)[2]
        #if current_pixel in visited_nodes:
        #    continue # ensure we dont re-enter via duplicate entries
        visited_nodes.add(current_pixel)
        neighbors = map.neighbors(current_pixel.x, current_pixel.y, diag=True)

        for n in neighbors:
            if n not in visited_nodes:
                distance_to_n = compute_distance_adjacent_pixels(current_pixel, n)
                # check that it is not water / to steep of an ascent or descent
                if distance_to_n != np.inf:
                    if n == destination:
                        destination.parent = current_pixel
                        found_dest = True
                        path = trace_path(start, destination, [])
                        return path
                    else:
                        new_g = current_pixel.g + distance_to_n
                        new_h = compute_distance_to_goal(n, destination)
                        if n.terrain == Terrain.MOUNTAIN:
                            new_g += distance_to_n
                            new_h *= (1 + mountain_to_plains_ratio) # multiply by a factor to include 2x difficulty while in the mountains
                        elif n.terrain == Terrain.SNOWY_TOP:
                            new_g += distance_to_n * 2
                            new_h *= ((1-mountain_to_plains_ratio) + mountain_to_plains_ratio*(2*0.9 + 3*0.1))
                            # estimate that we will cross about 10% of the mountains in snow via that path, of the overall mountain percentage
                        new_f = new_g + new_h

                        if n.f == np.inf or n.f > new_f:
                            n.parent = current_pixel
                            n.g, n.h, n.f = new_g, new_h, new_f
                            heapq.heappush(open_list, (new_f, next(counter), n)) # add n to the queue with priority n.f

    if not found_dest:
        return None


def trace_path(start: Pixel, destination: Pixel, current_list: List[Pixel]) -> List[Pixel]:

    if start == destination:
        current_list.append(start)
        return current_list
    else:
        current_list.append(destination)
        new_node = destination.parent
        return trace_path(start, new_node, current_list)


def check_connectivity(start: Pixel, destination: Pixel, map: TerrainMap) -> bool:
    """
    Checks whether the start and destination pixel belong to the same connected component
    :param start: the start pixel
    :param destination: the end pixel
    :param map: the map storing the heights and terrain types
    :return: A boolean value
    """
    visited_nodes = set()
    queue_of_nodes_to_visit = deque()
    queue_of_nodes_to_visit.append(start)
    while queue_of_nodes_to_visit:
        current_node = queue_of_nodes_to_visit.popleft()
        # We've found the destination
        if current_node == destination:
            return True
        visited_nodes.add(current_node)
        list_of_neighbors = map.neighbors(current_node.x, current_node.y, diag=True)
        for neighbor in list_of_neighbors:
            # We may not cross over water or to neighbors which are too steep a climb or descent
            # Also check that we were not there yet
            if (neighbor not in visited_nodes) and (compute_distance_adjacent_pixels(current_node, neighbor) != np.inf):
                queue_of_nodes_to_visit.append(neighbor)
    return False

def compute_distance_adjacent_pixels(p1: Pixel, p2: Pixel) -> float:
    """"
    Computes the distance between two adjacent pixels
    Returns none if the angle of ascent or descent is steeper than 45 degrees (un-crossable)
    """
    x1, y1, z1 = p1.x, p1.y, p1.z
    x2, y2, z2 = p2.x, p2.y, p2.z
    dx, dy, dz = x1-x2, y1-y2, z1-z2

    terrain_slope = dz/np.sqrt((dx**2 + dy**2))
    angle_of_ascent = np.arctan(terrain_slope)

    # If the angle of ascent or descent is larger than pi over 4 then the hill is too step and we cannot go down that path
    # we also cannot go down that path if it is water
    if np.abs(angle_of_ascent) > np.pi/4 or p2.terrain == Terrain.WATER:
        return np.inf

    return np.sqrt(dx**2 + dy**2 + dz**2)


def compute_distance_to_goal(current_pixel: Pixel, goal: Pixel) -> float:
    x1, y1, z1 = current_pixel.x, current_pixel.y, current_pixel.z
    x2, y2, z2 = goal.x, goal.y, goal.z
    dx,dy,dz = x1-x2, y1-y2, z1-z2
    x_y_plane_distance = (dx+dy) + (np.sqrt(2) - 2) * min(dx,dy)
    total_distance = np.sqrt(dz**2 + x_y_plane_distance**2)
    return total_distance

