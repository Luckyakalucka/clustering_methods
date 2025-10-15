import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth, KMeans
from sklearn.metrics import silhouette_score

log_path = "out/log.txt"
os.makedirs(os.path.dirname(log_path), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode="w"),
        logging.StreamHandler()
    ]
)

class ClusterAnalyzer:
    """Виконує кластерний аналіз (MeanShift, KMeans)"""

    def __init__(self, csv_path: str):
        self.X = pd.read_csv(csv_path, sep=';', header=None).to_numpy(dtype=float)
        logging.info(f"Дані завантажено: {self.X.shape[0]} рядків, {self.X.shape[1]} ознак")

    def mean_shift(self, quantile: float = 0.2):
        """Знаходить кількість кластерів методом зсуву середнього"""
        bandwidth = estimate_bandwidth(self.X, quantile=quantile, n_samples=len(self.X))
        ms = MeanShift(bandwidth=bandwidth)
        labels = ms.fit_predict(self.X)
        centers = ms.cluster_centers_
        n_clusters = len(np.unique(labels))
        logging.info(f"MeanShift визначив {n_clusters} кластерів")
        return labels, centers, n_clusters

    def evaluate_kmeans(self, k_range=range(2, 16)):
        """Оцінює якість KMeans кластеризації для різних k"""
        scores = []
        for k in k_range:
            labels = self.kmeans(k)[0]
            score = silhouette_score(self.X, labels)
            scores.append(score)
        optimal_k = k_range[np.argmax(scores)]
        logging.info(f"Оптимальне k за silhouette score: {optimal_k}")
        return scores, optimal_k

    def kmeans(self, n_clusters: int):
        """Кластеризація методом k-середніх"""
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(self.X)
        centers = model.cluster_centers_
        logging.info(f"KMeans завершено ({n_clusters} кластерів)")
        return labels, centers


class ClusterVisualizer:
    """Клас для побудови та збереження результатів кластеризації."""

    def __init__(self, data: np.ndarray, output_dir: str = "out/plots"):
        self.X = data
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _plot_raw_data(self, ax=None):
        ax = ax or plt.gca()
        ax.scatter(self.X[:, 0], self.X[:, 1], c='gray')
        ax.set_title("Вихідні точки")

    def _plot_mean_shift(self, ms_labels, ms_centers, ax=None):
        ax = ax or plt.gca()
        ax.scatter(self.X[:, 0], self.X[:, 1], c=ms_labels, cmap='viridis', s=30)
        ax.scatter(ms_centers[:, 0], ms_centers[:, 1], c='red', marker='X', s=200, label='Центри')
        ax.legend()
        ax.set_title("MeanShift центри кластерів")

    def _plot_silhouette(self, scores, ax=None):
        ax = ax or plt.gca()
        ax.bar(range(2, 2 + len(scores)), scores, color='teal')
        ax.set_xlabel("Кількість кластерів")
        ax.set_ylabel("Score")
        ax.set_title("Silhouette Score")

    def _plot_kmeans(self, kmeans_labels, kmeans_centers, optimal_k, ax=None):
        ax = ax or plt.gca()
        ax.scatter(self.X[:, 0], self.X[:, 1], c=kmeans_labels, cmap='tab10', s=40)
        ax.scatter(kmeans_centers[:, 0], kmeans_centers[:, 1], c='black', marker='X', s=200, label='Центри')
        ax.legend()
        ax.set_title(f"KMeans ({optimal_k} кластерів)")

    def _save_plot(self, name: str):
        path = os.path.join(self.output_dir, f"{name}.png")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        logging.info(f"Збережено графік: {path}")

    def plot_all(self, ms_labels, ms_centers, scores, kmeans_labels, kmeans_centers, optimal_k):
        """Комбінована візуалізація 2x2"""
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Результати кластеризації", fontsize=14)

        self._plot_raw_data(axs[0, 0])
        self._plot_mean_shift(ms_labels, ms_centers, axs[0, 1])
        self._plot_silhouette(scores, axs[1, 0])
        self._plot_kmeans(kmeans_labels, kmeans_centers, optimal_k, axs[1, 1])

        path = os.path.join(self.output_dir, "combined.png")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        logging.info(f"Збережено комбінований графік: {path}")

    def save_individual(self, ms_labels, ms_centers, scores, kmeans_labels, kmeans_centers, optimal_k):
        """Зберігає окремі графіки"""
        plots = {
            "raw_data": lambda: self._plot_raw_data(),
            "mean_shift": lambda: self._plot_mean_shift(ms_labels, ms_centers),
            "silhouette_scores": lambda: self._plot_silhouette(scores),
            "kmeans": lambda: self._plot_kmeans(kmeans_labels, kmeans_centers, optimal_k)
        }

        for name, plot_fn in plots.items():
            plt.figure(figsize=(6, 5))
            plot_fn()
            self._save_plot(name)


def main():
    csv_path = "input_data.csv"
    analyzer = ClusterAnalyzer(csv_path)

    ms_labels, ms_centers, _ = analyzer.mean_shift()
    scores, optimal_k = analyzer.evaluate_kmeans()
    kmeans_labels, kmeans_centers = analyzer.kmeans(optimal_k)

    visualizer = ClusterVisualizer(analyzer.X)
    visualizer.plot_all(ms_labels, ms_centers, scores, kmeans_labels, kmeans_centers, optimal_k)
    visualizer.save_individual(ms_labels, ms_centers, scores, kmeans_labels, kmeans_centers, optimal_k)


if __name__ == "__main__":
    main()
