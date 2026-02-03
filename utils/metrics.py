from collections import Counter

class Metrics:
    def __init__(self):
        self.counter = Counter()

    def update(self, label):
        if label:
            self.counter[label] += 1


