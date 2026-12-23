"""Enumerate finite windows and the boundary observation control."""

from itertools import product


def main():
    print("Window | matching prefixes | bounded histories classified")
    for window in range(7):
        matching = 0
        for prefix in product((False, True), repeat=window):
            finite = list(prefix)
            infinite_window = [prefix[index] for index in range(window)]
            if finite == infinite_window:
                matching += 1

        # At the known maximum length, every finite history returns no event.
        classified = 0
        for length in range(window + 1):
            for events in product((False, True), repeat=length):
                observation = events[window] if window < length else None
                if observation is None:
                    classified += 1
        print(f"{window:6} | {matching:16} | {classified:28}")

    print("An infinite history always returns an event at the bound.")


if __name__ == "__main__":
    main()
