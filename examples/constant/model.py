"""The guide's example package: always predicts 0 (a working reference implementation)."""


class Model:
    def __init__(self, artifacts_dir):
        self.artifacts_dir = artifacts_dir

    def reset(self, seed):
        self.seed = int(seed)

    def update(self, window, now) -> int:
        return 0
