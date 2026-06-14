import math


def euclidean_distance(a, b):
    total = 0

    for x, y in zip(a, b):
        total += (x - y) ** 2

    return math.sqrt(total)


def silhouette_score_manual(X, labels):
    n = len(X)

    if n <= 1:
        return 0

    unique_clusters = list(set(labels))

    silhouettes = []

    for i in range(n):

        current_cluster = labels[i]

        same_cluster = [
            X[j]
            for j in range(n)
            if labels[j] == current_cluster and j != i
        ]

        if len(same_cluster) == 0:
            silhouettes.append(0)
            continue

        a = sum(
            euclidean_distance(X[i], p)
            for p in same_cluster
        ) / len(same_cluster)

        b = float("inf")

        for cluster in unique_clusters:

            if cluster == current_cluster:
                continue

            other_cluster = [
                X[j]
                for j in range(n)
                if labels[j] == cluster
            ]

            if len(other_cluster) == 0:
                continue

            avg_dist = sum(
                euclidean_distance(X[i], p)
                for p in other_cluster
            ) / len(other_cluster)

            b = min(b, avg_dist)

        s = (b - a) / max(a, b)
        silhouettes.append(s)

    return sum(silhouettes) / len(silhouettes)


def davies_bouldin_manual(X, labels):
    clusters = sorted(list(set(labels)))

    centroids = []
    scatters = []

    for cluster in clusters:

        members = [
            X[i]
            for i in range(len(X))
            if labels[i] == cluster
        ]

        centroid = []

        for dim in range(len(X[0])):
            centroid.append(
                sum(p[dim] for p in members) / len(members)
            )

        centroids.append(centroid)

        scatter = sum(
            euclidean_distance(p, centroid)
            for p in members
        ) / len(members)

        scatters.append(scatter)

    R = []

    for i in range(len(clusters)):

        max_ratio = 0

        for j in range(len(clusters)):

            if i == j:
                continue

            distance = euclidean_distance(
                centroids[i],
                centroids[j]
            )

            if distance == 0:
                continue

            ratio = (
                scatters[i] + scatters[j]
            ) / distance

            max_ratio = max(max_ratio, ratio)

        R.append(max_ratio)

    return sum(R) / len(R)


def evaluate_clustering(X_scaled, labels):

    if len(set(labels)) < 2:
        return 0, 0

    silhouette = silhouette_score_manual(
        X_scaled,
        labels
    )

    dbi = davies_bouldin_manual(
        X_scaled,
        labels
    )

    return silhouette, dbi