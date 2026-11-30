"""
maze.py
=======
Everything about the MAZE lives in this file:
  - the sample maze
  - displaying the maze nicely in the terminal
  - finding the start (S) and the end (E)
  - checking whether a move is allowed
  - showing a path that an algorithm has found

How the maze is stored
----------------------
The maze is a 2D list: a list of rows, and each row is a list of cells.
We look up a cell with maze[row][col]. Each cell holds one of:

    0    = open path  (you can walk here)
    1    = wall       (you cannot walk here)
    'S'  = start      (where we begin)
    'E'  = end        (where we want to reach)

Positions are written as (row, col) pairs. Row 0 is the TOP row and
column 0 is the LEFT-most column.

Run this file directly to print the sample maze:
    python maze.py
"""

# Symbols used when we DISPLAY the maze in the terminal.
# The stored values (0, 1, 'S', 'E') are converted to these symbols.
WALL_SYMBOL = "#"
OPEN_SYMBOL = "."
START_SYMBOL = "S"
END_SYMBOL = "E"
PATH_SYMBOL = "*"

# A small 7 x 7 maze. Try changing a 0 to a 1 (or back) and see what happens!
SAMPLE_MAZE = [
    ['S', 0,   0,   0,   0,   0,   0],    # row 0
    [0,   1,   1,   1,   1,   1,   0],    # row 1
    [0,   0,   0,   0,   0,   1,   0],    # row 2
    [1,   1,   1,   1,   0,   1,   0],    # row 3
    [0,   0,   0,   0,   0,   1,   0],    # row 4
    [0,   1,   1,   1,   1,   1,   0],    # row 5
    [0,   0,   0,   0,   0,   0,   'E'],  # row 6
]


def find_cell(maze, symbol):
    """Search the maze and return the (row, col) where 'symbol' is found.

    We look at every row, and in each row we look at every column.
    The first match is returned.
    """
    for row in range(len(maze)):
        for col in range(len(maze[row])):
            if maze[row][col] == symbol:
                return (row, col)

    # If we get here, the symbol is not anywhere in the maze.
    raise ValueError(f"'{symbol}' was not found in the maze.")


def find_start(maze):
    """Return the (row, col) position of the start cell 'S'."""
    return find_cell(maze, 'S')


def find_end(maze):
    """Return the (row, col) position of the end cell 'E'."""
    return find_cell(maze, 'E')


def is_valid_move(maze, row, col):
    """Return True if we are allowed to step onto the cell at (row, col).

    A move is valid when BOTH of these are true:
      1. The position is inside the maze (we have not walked off the edge).
      2. The cell is not a wall.
    """
    # Check 1a: is the row number inside the maze?
    if row < 0 or row >= len(maze):
        return False

    # Check 1b: is the column number inside that row?
    if col < 0 or col >= len(maze[row]):
        return False

    # Check 2: is it a wall? Walls are stored as the number 1.
    if maze[row][col] == 1:
        return False

    return True


def get_neighbors(maze, row, col):
    """Return a list of (row, col) cells you can reach in ONE step from (row, col).

    We try four directions, always in this order: up, right, down, left.
    The order matters for DFS, because it decides which direction DFS tries first.
    """
    # Each direction is written as (change in row, change in column).
    directions = [
        (-1, 0),   # up
        (0, 1),    # right
        (1, 0),    # down
        (0, -1),   # left
    ]

    neighbors = []
    for row_change, col_change in directions:
        new_row = row + row_change
        new_col = col + col_change
        if is_valid_move(maze, new_row, new_col):
            neighbors.append((new_row, new_col))

    return neighbors


def display_maze(maze, path=None):
    """Print the maze using easy-to-read symbols.

    Conversion used:
        1   -> #  (wall)
        0   -> .  (open path)
        'S' -> S  (start)
        'E' -> E  (end)

    If a path is given, the cells on that path are drawn as * instead of '.'.
    S and E always stay visible, even when they are on the path.
    """
    # A set makes "is this cell on the path?" a quick and simple check.
    path_cells = set(path) if path else set()

    for row in range(len(maze)):
        symbols_in_row = []
        for col in range(len(maze[row])):
            cell = maze[row][col]

            if cell == 1:
                symbol = WALL_SYMBOL
            elif cell == 'S':
                symbol = START_SYMBOL
            elif cell == 'E':
                symbol = END_SYMBOL
            elif (row, col) in path_cells:
                symbol = PATH_SYMBOL
            else:
                symbol = OPEN_SYMBOL

            symbols_in_row.append(symbol)

        # Join the symbols with spaces so the picture is easier to read.
        print(" ".join(symbols_in_row))


def show_path(maze, path, algorithm_name):
    """Print the result of one algorithm: the number of moves and the maze with the path.

    'path' is the list of cells returned by DFS, BFS or A*.
    If it is None, the algorithm found no route to the end.
    """
    print(f"\n--- {algorithm_name} result ---")

    if path is None:
        print("No path found. The end cannot be reached from the start.")
        return

    # A path of 5 cells has 4 moves between them, so moves = cells - 1.
    print(f"Path found! Number of moves: {len(path) - 1}")
    display_maze(maze, path)


# ----------------------------------------------------------------------
# Quick check: runs only when you start maze.py directly.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Sample maze:\n")
    display_maze(SAMPLE_MAZE)
    print(f"\nStart is at {find_start(SAMPLE_MAZE)}")
    print(f"End is at   {find_end(SAMPLE_MAZE)}")
    print(f"Is (0, 1) a valid move? {is_valid_move(SAMPLE_MAZE, 0, 1)}")
    print(f"Is (1, 1) a valid move? {is_valid_move(SAMPLE_MAZE, 1, 1)}  (it is a wall)")
