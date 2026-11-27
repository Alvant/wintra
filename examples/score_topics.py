"""Score each topic with cosine SemantiC on the same fit documents."""

from wintra import score_coherence
from score_model import phi, theta, vocabulary, documents

result = score_coherence(phi, vocabulary, documents, theta=theta,
                         metric="semantic_cos")
for topic in result.topics:
    print(topic.topic_id, topic.value, topic.support_count)
