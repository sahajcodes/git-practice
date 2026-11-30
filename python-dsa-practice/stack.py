"""
stack.py
========
A Stack built on top of a normal Python list.

A STACK follows LIFO: Last In, First Out.
Think of a pile of plates:
  - You put a new plate on the TOP       (push)
  - You take the plate off the TOP       (pop)
  - You look at the plate on the TOP     (peek)
The last plate you put on is the first one you take off.

Run this file directly to see a short demonstration:
    python stack.py
"""


class Stack:
    """A simple stack. The END of the Python list is used as the TOP of the stack."""

    def __init__(self):
        # Start with an empty list. It will hold every item in the stack.
        self.items = []

    def is_empty(self):
        """Return True if the stack has no items, otherwise False."""
        return len(self.items) == 0

    def push(self, item):
        """Add an item to the TOP of the stack."""
        # append() adds to the END of the list. The end is our "top".
        self.items.append(item)

    def pop(self):
        """Remove and return the item on the TOP of the stack.

        If the stack is empty there is nothing to remove, so we raise an
        IndexError (the same kind of error Python raises for an empty list).
        """
        if self.is_empty():
            raise IndexError("pop() failed: the stack is empty.")
        # pop() with no index removes the LAST item in the list (the top).
        return self.items.pop()

    def peek(self):
        """Return the item on the TOP without removing it.

        Raises an IndexError if the stack is empty.
        """
        if self.is_empty():
            raise IndexError("peek() failed: the stack is empty.")
        # Index -1 means "the last item in the list", which is the top.
        return self.items[-1]

    def display(self):
        """Print the stack, with the top item shown first."""
        if self.is_empty():
            print("(the stack is empty)")
            return

        print("  TOP")
        # reversed() walks the list from the end to the start,
        # so the top item is printed first.
        for item in reversed(self.items):
            print(f"  | {item} |")
        print("  BOTTOM")


# ----------------------------------------------------------------------
# Demonstration: this block only runs when you start stack.py directly.
# It does NOT run when another file does "from stack import Stack".
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Stack demo: LIFO (Last In, First Out) ===\n")

    stack = Stack()

    print("Pushing 10, 20 and 30...")
    stack.push(10)
    stack.push(20)
    stack.push(30)
    stack.display()

    print(f"\nPeek (look at the top without removing it): {stack.peek()}")

    print("\nPopping twice...")
    print(f"  popped {stack.pop()}")   # 30 comes out first (last in)
    print(f"  popped {stack.pop()}")   # then 20
    stack.display()

    print("\nPopping the last item...")
    print(f"  popped {stack.pop()}")

    print("\nThe stack is empty now. Trying to pop again...")
    try:
        stack.pop()
    except IndexError as error:
        print(f"  Caught an error: {error}")
