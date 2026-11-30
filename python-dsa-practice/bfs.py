"""
bfs.py
======
BREADTH-FIRST SEARCH (BFS): find a path from S to E by exploring the maze
LEVEL BY LEVEL, like ripples spreading out from a stone dropped in water.

HOW BFS WORKS
-------------
Level 0: the start cell S.
Level 1: every open cell exactly ONE step away from S.
Level 2: every open cell exactly TWO steps away from S.
...and so on.
BFS finishes checking every cell of one level before it moves on to the next.
It never runs far down one route while cells nearer the start are still waiting.

WHY BFS USES A QUEUE
--------------------
BFS must handle cells in the same order they were discovered: the cells found
first (closest to the start) must be handled first. A queue does exactly that
(First In, First Out):
  - New cells are ADDED at the back of the queue.
  - The next cell to explore is TAKEN from the front of the queue.
Cells discovered earlier always sit nearer the front, so the queue keeps the
levels in order automatically.

WHY BFS FINDS THE SHORTEST PATH (in an unweighted maze)
-------------------------------------------------------
"Unweighted" means every move costs the same: one step. Because BFS handles
cells in level order, the first time it reaches E, it has done so after the
smallest possible number of steps. Every shorter route would already have
been explored, and would have reached E first.

(A weighted maze, where some steps cost more than others, needs a different
algorithm such as Dijkstra's algorithm or A*.)
"""

from queue import Queue   # Our own queue.py file (it is in the same folder).
from maze import find_start, find_end, get_neighbors, SAMPLE_MAZE, show_path


def bfs(maze):
    """Find the shortest path from S to E using Breadth-First Search.

    Returns a list of (row, col) cells from the start to the end.
    Returns None if E cannot be reached.
    """
    start = find_start(maze)
    end = find_end(maze)

    # The queue holds PATHS, just like the DFS stack did.
    queue = Queue()
    queue.enqueue([start])

    # BFS marks a cell as "visited" as soon as it is ADDED to the queue.
    # This stops the same cell from being queued many times.
    visited = {start}

    while not queue.is_empty():
        # Take the OLDEST path from the front of the queue.
        path = queue.dequeue()
        current = path[-1]

        # Because cells are handled in level order, the first time we
        # take E off the queue, this path is the shortest one.
        if current == end:
            return path

        # Add every unvisited neighbour to the BACK of the queue.
        for neighbour in get_neighbors(maze, current[0], current[1]):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.enqueue(path + [neighbour])

    # The queue is empty and E was never reached: there is no path.
    return None


# ----------------------------------------------------------------------
# Demonstration: runs only when you start bfs.py directly.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Running BFS on the sample maze...")
    result = bfs(SAMPLE_MAZE)
    show_path(SAMPLE_MAZE, result, "BFS")
