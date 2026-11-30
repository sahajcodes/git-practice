"""
astar.py
========
A* ("A-star") is a smarter search. It works like BFS and DFS, but it uses a
hint about which direction the end is in, so it often explores fewer cells.

THE THREE SCORES
----------------
For every cell A* looks at, it keeps track of three numbers:

  g_score  = the number of steps it took to get from S to this cell,
             along the route A* has found so far.
             ("g" just means "cost so far".)

  h_score  = the HEURISTIC: an estimate of how many steps are still needed
             to get from this cell to E. It is only a guess, but a useful one.

  f_score  = g_score + h_score
             = the estimated TOTAL length of a route that goes through this cell.

HOW A* DECIDES WHERE TO GO NEXT
-------------------------------
A* keeps an "open list" of cells it has found but not explored yet.
At every step it picks the cell with the LOWEST f_score from that list.
That cell looks most promising: it is already fairly close to S (small g)
and it also seems close to E (small h).
A* explores that cell, adds its neighbours to the open list, and repeats
until it explores E.

THE HEURISTIC: MANHATTAN DISTANCE
---------------------------------
We estimate h_score with Manhattan distance: count the up/down steps plus the
left/right steps needed to get from a cell to E, ignoring walls.

    h = |row difference| + |column difference|

When you can only move up, down, left and right, you can never need FEWER
steps than this. Walls can only make the real route longer, never shorter,
so the estimate never overestimates. That honesty is what lets A* still
find the SHORTEST path.

WHY IT IS OFTEN FASTER
----------------------
BFS spreads out in every direction equally. A* leans towards the end, so it
ignores cells that point away from E. On many mazes it explores far fewer
cells, yet still finds the shortest path.

This version is kept simple on purpose. The open list is an ordinary Python
list, and we search it for the lowest f_score each time. Faster versions
usually use a "priority queue" (the heapq module), but the logic is the same.
"""

from maze import find_start, find_end, get_neighbors, SAMPLE_MAZE, show_path


def h_score(cell, end):
    """Estimate how many steps are still needed from 'cell' to 'end'.

    This uses Manhattan distance (see the explanation at the top of this file).
    """
    row_distance = abs(cell[0] - end[0])
    col_distance = abs(cell[1] - end[1])
    return row_distance + col_distance


def f_score(cell, g_score, end):
    """Return the total estimated cost of a route that goes through 'cell'.

    f_score = g_score (steps so far) + h_score (estimated steps remaining)
    """
    return g_score[cell] + h_score(cell, end)


def reconstruct_path(came_from, end):
    """Rebuild the path from the start to 'end' using the came_from notes.

    came_from[cell] tells us which cell we stepped FROM to reach 'cell'.
    Starting at the end, we follow these notes backwards until we reach the
    start. The start has no note, so the loop stops there.
    """
    path = [end]
    current = end
    while current in came_from:
        current = came_from[current]
        path.append(current)

    # We built the path from END back to START, so flip it around.
    path.reverse()
    return path


def astar(maze):
    """Find the shortest path from S to E using A*.

    Returns a list of (row, col) cells from the start to the end.
    Returns None if E cannot be reached.
    """
    start = find_start(maze)
    end = find_end(maze)

    # g_score[cell] = steps needed to reach 'cell' from the start (so far).
    # The start is 0 steps away from itself.
    g_score = {start: 0}

    # came_from[cell] = the cell we stepped FROM to reach 'cell'.
    # We use these notes at the end to rebuild the path.
    came_from = {}

    # open_list = cells we have discovered but not explored yet ("to do").
    open_list = [start]

    # closed_set = cells we have already explored ("done").
    closed_set = set()

    while open_list:
        # Step 1: pick the cell in the open list with the LOWEST f_score.
        current = open_list[0]
        for cell in open_list:
            if f_score(cell, g_score, end) < f_score(current, g_score, end):
                current = cell
        open_list.remove(current)

        # Step 2: have we reached the end?
        if current == end:
            return reconstruct_path(came_from, current)

        # Step 3: mark the current cell as explored.
        closed_set.add(current)

        # Step 4: check each neighbour of the current cell.
        for neighbour in get_neighbors(maze, current[0], current[1]):
            # Skip neighbours we have already fully explored.
            if neighbour in closed_set:
                continue

            # Cost to reach this neighbour by going through 'current':
            # the cost to reach 'current', plus ONE step.
            new_g = g_score[current] + 1

            # Only accept this route if it is NEW, or BETTER than any route
            # we had found to this neighbour before.
            if neighbour not in g_score or new_g < g_score[neighbour]:
                g_score[neighbour] = new_g
                came_from[neighbour] = current

                # Make sure the neighbour is on the open list so it gets explored.
                if neighbour not in open_list:
                    open_list.append(neighbour)

    # The open list is empty and E was never reached: there is no path.
    return None


# ----------------------------------------------------------------------
# Demonstration: runs only when you start astar.py directly.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Running A* on the sample maze...")
    result = astar(SAMPLE_MAZE)
    show_path(SAMPLE_MAZE, result, "A*")
