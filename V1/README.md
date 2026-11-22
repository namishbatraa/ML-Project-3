# Wildlife re-identification: experiments and final model

## Experiments

1. **Previous MLP + random forest (RF):** Compared a scratch-trained MLP, an RF, and mixtures of their identity scores. A separate RF predicted whether an animal was unseen. We evaluated random, burst and viewpoint splits for hyenas and leopards.
2. **Joint known/new MLP:** Trained a fully connected MLP to rank known identities and `new_individual` together. We compared its results with the previous model on the same validation splits.
3. **Joint MLP + RF:** Combined the joint MLP's known-identity scores with RF scores and compared them with the previous MLP + RF. We tested 25% and 50% RF weights and a shared-novelty control.
4. **33 versus 53 features:** Compared both MLP + RF approaches with the original 33 features and with 53 features that include more detailed viewpoint relationships. The 53-feature versions did not consistently improve the validation results.

## Final model

The final submission generator is `MLP+RF.py`. It uses the previous MLP + RF pipeline with **33 identity features**, trained separately for each species:

- **Hyena:** 75% MLP and 25% RF identity scores.
- **Leopard:** 50% MLP and 50% RF identity scores.
- **Unseen animals:** a separate RF estimates `new_individual`; a second RF calibrator contributes 25% of the final novelty probability.

The MLP is a fully connected network trained from scratch with 64 and 32 hidden units, ReLU activation, He initialization, dropout, L2 regularization and identity-grouped early stopping. The identity RF uses 100 trees, maximum depth 12 and minimum 25 samples per leaf.

The model uses only the supplied global descriptors, SIFT matching evidence, species, viewpoint metadata and training identity labels. Its 33 identity features include descriptor similarities, PCA and linear metric similarities, gallery statistics, viewpoint evidence, SIFT evidence, ridge scores and nearest-neighbour votes. The `sift_cache` folder contains precomputed SIFT matching measurements used by the pipeline.

The model ranks up to five species-valid identities or `new_individual` for each test image. 
The submitted MLP + RF version received a public Kaggle score of 0.80558