"""Score a whole model with posterior-weighted NPMI."""

import numpy as np
from wintra import score_coherence

vocabulary = ["river", "lake", "stream", "goal", "pitch", "team"]
documents = [
    "river lake stream river lake".split(),
    "team goal pitch team goal".split(),
]
phi = np.array([[4, 1], [3, 1], [2, 1], [1, 4], [1, 3], [1, 2]]) / 12
theta = np.array([[0.8, 0.2], [0.2, 0.8]])

if __name__ == "__main__":
    result = score_coherence(phi, vocabulary, documents, theta=theta,
                             metric="weighted_posterior_npmi")
    print(result.value)
