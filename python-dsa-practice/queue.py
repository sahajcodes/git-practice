"""
queue.py
========
A Queue built on top of a normal Python list.

A QUEUE follows FIFO: First In, First Out.
Think of people waiting in a line at a ticket counter:
  - New people join at the BACK of the line       (enqueue)
  - People are served from the FRONT of the line  (dequeue)
The first person in line is the first one served.

Run this file directly to see a short demonstration:
    python queue.py

About the file name
-------------------
Python has a built-in module called "queue". Our file has the same name,
so Python will import THIS file when we write "from queue import Queue"
inside this folder. That is what we want here. Just remember not to use
Python's standard queue module while you are working in this folder.

List-based queue vs collections.deque
-------------------------------------
This file stores items in a plain list. It is simple and easy to read.
The weak point: removing from the FRONT of a list (list.pop(0)) gets slow
when the list is very long, because Python has to shift every other item
one place to the left.

Python's standard library also has collections.deque ("double-ended queue").
It is designed for adding and removing at BOTH ends quickly:

    from collections import deque
    line = deque()
    line.append("Ann")       # enqueue at the back
    line.popleft()           # dequeue from the front (fast!)

For real projects, deque is the better choice. We use a list here so the
logic is easy to see.
"""


class Queue:
    """A simple queue. The FRONT of the queue is index 0 of the list."""

    def __init__(self):
        # The list holds the items in line. Index 0 is the front of the line.
        self.items = []

    def is_empty(self):
        """Return True if the queue has no items, otherwise False."""
        return len(self.items) == 0

    def enqueue(self, item):
        """Add an item to the BACK of the queue."""
        self.items.append(item)

    def dequeue(self):
        """Remove and return the item at the FRONT of the queue.

        Raises an IndexError if the queue is empty.
        """
        if self.is_empty():
            raise IndexError("dequeue() failed: the queue is empty.")
        # pop(0) removes the item at index 0, which is the front of the line.
        return self.items.pop(0)

    def front(self):
        """Return the item at the FRONT without removing it.

        Raises an IndexError if the queue is empty.
        """
        if self.is_empty():
            raise IndexError("front() failed: the queue is empty.")
        return self.items[0]

    def display(self):
        """Print the queue from front to back."""
        if self.is_empty():
            print("(the queue is empty)")
            return
        print(f"FRONT -> {self.items} <- BACK")


# ----------------------------------------------------------------------
# Demonstration: runs only when you start queue.py directly.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Queue demo: FIFO (First In, First Out) ===\n")

    queue = Queue()

    print("People join the line: Ann, Ben, Cara...")
    queue.enqueue("Ann")
    queue.enqueue("Ben")
    queue.enqueue("Cara")
    queue.display()

    print(f"\nFront of the line (next to be served): {queue.front()}")

    print("\nServing two people...")
    print(f"  served {queue.dequeue()}")   # Ann joined first, so she is served first
    print(f"  served {queue.dequeue()}")   # then Ben
    queue.display()

    print("\nDave joins the back of the line...")
    queue.enqueue("Dave")
    queue.display()

    print("\nServing everyone left...")
    while not queue.is_empty():
        print(f"  served {queue.dequeue()}")

    print("\nThe queue is empty now. Trying to serve again...")
    try:
        queue.dequeue()
    except IndexError as error:
        print(f"  Caught an error: {error}")
