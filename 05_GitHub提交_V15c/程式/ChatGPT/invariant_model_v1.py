"""Small radiometric descriptors that remove absolute intensity and camera view."""
import numpy as np

def invariant_descriptor(X):
    mu=np.maximum(X[:,642:643],.03)
    spread=np.maximum(X[:,638:639]-X[:,634:635],.02)
    qs=(X[:,630:642]-X[:,635:636])/spread
    moments=X[:,643:648]/mu
    normalized_moments=X[:,644:648]/spread
    return np.concatenate([qs,moments,normalized_moments,X[:,648:652],X[:,655:656]],1)
