import numpy as np


class RandomFlip():
    def __call__(self, x):
        if np.random.uniform() > 0.5:
            return x
        else:
            return np.flip(x, 1)


class RandomCrop():
    def __init__(self, size=(28, 28)):
        self.size = size

    def __call__(self, x):
        move_size_w = x.shape[0] - self.size[0]
        move_size_h = x.shape[1] - self.size[1]
        move_x = np.random.randint(move_size_w)
        move_y = np.random.randint(move_size_h)
        return np.pad(x[move_x: self.size[0] + move_x, move_y: self.size[1] + move_y],
                      ((move_x, move_size_w - move_x), (move_y, move_size_h - move_y), (0, 0)), 'constant')


class MultipleTransforms():
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, x):
        out = x
        for transfrom in self.transforms:
            out = transfrom(out)
        return out


STANDARD_AUGMENTATIONS = MultipleTransforms([RandomCrop(), RandomFlip()])
