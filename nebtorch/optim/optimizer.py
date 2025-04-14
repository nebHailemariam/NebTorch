class Optimizer:
    def __init__(self):
        pass

    def __call__(self, *args, **kwds):
        return self.step()

    def step(self, *args):
        raise NotImplemented
