"""Pool supplied local descriptors into a complementary SIFT retrieval feature."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from wildlife import DATA, ROOT, load, normalize


def root_sift(desc):
    desc = desc.astype(np.float32)
    return np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))


def main():
    train, _, frame, _ = load()
    for species in frame.species.unique():
        path = ROOT / f'sift_vlad_{species}.npy'
        if path.exists():
            continue
        images = frame[frame.species == species]
        rng = np.random.default_rng(3931)
        descriptors = []
        sample = []
        for index, image_id in images.id.items():
            partition = 'train' if index < len(train) else 'test'
            desc = np.load(DATA / f'sift_features_{partition}.npz' / f'{image_id}_desc.npy')
            descriptors.append(desc)
            if index < len(train) and len(desc):
                sample.append(desc[rng.choice(len(desc), min(len(desc), 30), replace=False)])
        sample = root_sift(np.concatenate(sample))
        pca = PCA(n_components=32, whiten=True, random_state=3931).fit(sample)
        codebook = MiniBatchKMeans(n_clusters=48, batch_size=2048, n_init=3,
                                    random_state=3931).fit(pca.transform(sample))
        centers = codebook.cluster_centers_
        pooled = np.zeros((len(images), centers.size), dtype=np.float32)
        print(species, 'SIFT descriptor codebook fitted', flush=True)
        for i, desc in enumerate(descriptors):
            if not len(desc):
                continue
            projected = pca.transform(root_sift(desc))
            codes = codebook.predict(projected)
            residual = projected - centers[codes]
            vlad = np.column_stack([np.bincount(codes, weights=residual[:, j], minlength=len(centers))
                                    for j in range(residual.shape[1])]).astype(np.float32)
            vlad = normalize(np.sign(vlad) * np.sqrt(np.abs(vlad)))
            pooled[i] = vlad.ravel()
        np.save(path, normalize(pooled))
        print(species, 'saved', path.name, flush=True)


if __name__ == '__main__':
    main()
