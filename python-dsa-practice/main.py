"""
main.py
=======
The menu-driven program that ties the whole project together.

It shows the sample maze and lets you run DFS, BFS or A* on it.
Each algorithm prints the maze with its path drawn using *.

Run it with:
    python main.py
"""

from maze import SAMPLE_MAZE, display_maze, show_path
from dfs import dfs
from bfs import bfs
from astar import astar


def print_menu():
    """Print the list of options the user can choose from."""
    print("\n========== Maze Pathfinding ==========")
    print("1. Display maze")
    print("2. Solve using DFS")
    print("3. Solve using BFS")
    print("4. Solve using A*")
    print("5. Exit")
    print("======================================")


def main():
    """Keep showing the menu until the user chooses Exit."""
    maze = SAMPLE_MAZE

    print("Legend: # = wall   . = open path   S = start   E = end   * = path")

    while True:
        print_menu()
        choice = input("Enter your choice (1-5): ").strip()

        if choice == "1":
            print()
            display_maze(maze)
        elif choice == "2":
            show_path(maze, dfs(maze), "DFS")
        elif choice == "3":
            show_path(maze, bfs(maze), "BFS")
        elif choice == "4":
            show_path(maze, astar(maze), "A*")
        elif choice == "5":
            print("Goodbye! Keep experimenting.")
            break
        else:
            print("Invalid choice. Please enter a number from 1 to 5.")


if __name__ == "__main__":
    main()
