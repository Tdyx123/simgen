"""Reconstruct tabletop manipulation episodes in MuJoCo."""


def make(scene, **kwargs):
    from .environment import StrawberryEnv

    return StrawberryEnv(scene, **kwargs)
