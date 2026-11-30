"""
dfs.py
======
DEPTH-FIRST SEARCH (DFS): find a path from S to E by going as DEEP as possible
along one route before trying any other route.

HOW DFS WORKS
-------------
1. Start at S.
2. Look at the open neighbouring cells of the current cell.
3. Pick one neighbour, step onto it, and repeat from step 2.
   DFS keeps going deeper and deeper along ONE route.
4. When a route hits a dead end (or a cell it has already visited), DFS
   "backs up" to the most recent place where it still had another option,
   and tries that option instead.
5. Repeat until E is reached, or there is nowhere left to explore.

WHY DFS USES A STACK
--------------------
DFS needs to remember the places it still has to explore, and it must always
go back to the MOST RECENT one. A stack does exactly that (Last In, First Out):
  - Each time we find new neighbours, we PUSH them onto the stack.
  - We always POP the newest one, so we keep going deeper.
  - When a route dead-ends, the next pop returns the most recent unexplored
    option, so DFS backs up naturally.

HOW IT EXPLORES PATHS
---------------------
Each item on our stack is a whole PATH: a list such as
    [S, cell, cell, ..., current cell]
Popping a path tells us where we are now AND how we got there.
If the current cell is E, we are finished and return that path.
Otherwise we push a longer path for every neighbour we have not visited yet.

WHY DFS DOES NOT ALWAYS FIND THE SHORTEST PATH
----------------------------------------------
DFS commits to one direction and follows it as far as it can. It will find a
route to E if one exists, but that route may be long and winding. If DFS picks
a long corridor first, it follows that corridor to the end even when a shorter
route exists through another branch. DFS only cares about FINDING a path, not
the BEST path. (bfs.py and astar.py do look for the shortest path.)
"""

from stack import Stack
from maze import find_start, find_end, get_neighbors, SAMPLE_MAZE, show_path


def dfs(maze):
    """Find a path from S to E using Depth-First Search.

    Returns a list of (row, col) cells from the start to the end.
    Returns None if E cannot be reached.
    """
    start = find_start(maze)
    end = find_end(maze)

    # The stack holds PATHS (lists of cells), not just single cells.
    # We begin with a path that contains only the start cell.
    stack = Stack()
    stack.push([start])

    # "visited" remembers every cell we have already explored.
    # Without it, DFS could walk around in circles forever.
    visited = set()

    while not stack.is_empty():
        # Take the most recently added path off the top of the stack.
        path = stack.pop()

        # The LAST cell in the path is where we are right now.
        current = path[-1]

        # If we have already explored this cell, skip it.
        if current in visited:
            continue
        visited.add(current)

        # Have we reached the destination?
        if current == end:
            return path

        # Push a longer path for each neighbour we have not visited yet.
        # Neighbours are pushed in the order up, right, down, left.
        # The last neighbour pushed ends up on top of the stack, so DFS
        # tries that one first. This is why DFS heads in a particular direction.
        for neighbour in get_neighbors(maze, current[0], current[1]):
            if neighbour not in visited:
                stack.push(path + [neighbour])

    # The stack is empty and we never reached E: there is no path.
    return None


# ----------------------------------------------------------------------
# Demonstration: runs only when you start dfs.py directly.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Running DFS on the sample maze...")
    result = dfs(SAMPLE_MAZE)
    show_path(SAMPLE_MAZE, result, "DFS")
