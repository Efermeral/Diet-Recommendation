import random
import math

def euclidean_distance(point1, point2):
    total = 0

    for a, b in zip(point1, point2):
        total += (a - b) ** 2

    return math.sqrt(total)


def calculate_centroid(cluster):
    if len(cluster) == 0:
        return []

    centroid = []

    for i in range(len(cluster[0])):
        mean_value = sum(point[i] for point in cluster) / len(cluster)
        centroid.append(mean_value)

    return centroid


def perform_kmeans(X_scaled, k, max_iter=100):
    random.seed(42)

    centroids = random.sample(X_scaled, k)

    for _ in range(max_iter):

        clusters = [[] for _ in range(k)]
        labels = []

        # Assign cluster
        for point in X_scaled:

            distances = [
                euclidean_distance(point, centroid)
                for centroid in centroids
            ]

            cluster_idx = distances.index(min(distances))

            clusters[cluster_idx].append(point)
            labels.append(cluster_idx)

        # Update centroid
        new_centroids = []

        for i in range(k):

            if len(clusters[i]) == 0:
                new_centroids.append(centroids[i])
            else:
                new_centroids.append(
                    calculate_centroid(clusters[i])
                )

        # Cek konvergen
        converged = True

        for old, new in zip(centroids, new_centroids):
            if euclidean_distance(old, new) > 1e-6:
                converged = False
                break

        centroids = new_centroids

        if converged:
            break

    return labels