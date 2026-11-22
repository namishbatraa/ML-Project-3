# Wildlife Re-Identification

## V1: MLP + Random Forest

V1 uses the supplied features to identify individual hyenas and leopards or predict `new_individual`.

### Experiments

1. **MLP_v1 + random forest (RF):** Compared a scratch-trained MLP, an RF and mixtures of their identity scores. A separate RF predicted whether an animal was unseen. We evaluated random, burst and viewpoint splits for both species.
2. **Joint known/new MLP:** Trained a fully connected MLP to rank known identities and `new_individual` together, then compared it with MLP_v1 on the same splits.
3. **Joint MLP + RF:** Combined the joint MLP's known-identity scores with RF scores. We tested 25% and 50% RF weights and a shared-novelty control.
4. **33 versus 53 features:** Compared both MLP + RF approaches using the original 33 features and 53 features with more detailed viewpoint relationships. The 53-feature versions did not consistently improve validation results.

5. **MLP_v1 + gradient boosting (GB):** Compared the scratch-trained MLP_v1 with a histogram gradient boosting identity ranker and tested their combinations. The two rankers share a separate gradient boosting novelty detector. The implementation is in `V1/ml_proj/generalized_reid.py` and the comparison code is `V1/ml_proj/compare_rankers.py`.

### Final V1 model

The submission generator is `V1/MLP+RF.py`. It uses the MLP_v1 + RF pipeline with **33 identity features**, trained separately for each species:

- **Hyena:** 75% MLP and 25% RF identity scores.
- **Leopard:** 50% MLP and 50% RF identity scores.
- **Unseen animals:** A separate RF estimates `new_individual`; a second RF calibrator contributes 25% of the final novelty probability.

The MLP is trained from scratch with 64 and 32 hidden units, ReLU activation, He initialization, dropout, L2 regularization and identity-grouped early stopping. The identity RF uses 100 trees, maximum depth 12 and at least 25 samples per leaf.

The model uses the supplied global descriptors, SIFT matching evidence, species, viewpoint metadata and training identity labels. Its features include descriptor, PCA and linear metric similarities; gallery and viewpoint statistics; SIFT evidence; ridge scores; and nearest-neighbour votes. The `sift_cache` folder contains precomputed SIFT matching measurements used by the pipeline.

For each test image, the model ranks up to five species-valid identities or `new_individual`. The submitted V1 MLP + RF received a **public Kaggle score of 0.80558**.

## V2

Reserved for the next model version.

## V3

Reserved for the next model version.