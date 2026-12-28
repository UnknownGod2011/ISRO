# Paired restoration controls

This review branch starts at the head of draft PR #2, `17c21b97fb2861ff46222535dd64424e614c2a5a`. It adds dataset-independent comparison utilities for the existing [science protocol](science-protocol.md). Nothing here releases a dataset, reports field results or qualifies a device.

A spectral estimator can have favorable image error while its signed absorption error is systematically negative. Compare it on exactly the same pixels and bands as the unsmoothed input. Include thin positive structures, ordinary absence and target-absent lookalikes as separate controls. Require paired error summaries per independent group. Split by acquisition or physical specimen before drawing patches or noise replicates. Count multiple versions of one observation once.

## Additional reference methods

* Adaptive singular-value shrinkage complements the fixed-rank baseline. Center each observed band within one noisy tile. Scale by the estimated noise level and use a rectangular Frobenius shrinker. Missing centered values are set to zero only for this approximation. The white-noise model is violated by structured stripes and by incomplete observations. No optimality claim applies in that setting.
* A blind spectral predictor provides a self-supervision control. Exclude the center band from every context and fit the same ridge coefficients across a tile, with separate held-out spatial folds for prediction. Shared spatial and spectral noise can violate the independence assumption. Count unsupported outputs as raw fallbacks.

Always retain an untouched clean-input pass. Preserve invalid payloads and never interpolate across an unsupported band for a local spectral context. Keep the output population fixed before method scoring. The aggregate should retain signed errors as well as their magnitudes.

## References

- Gavish and Donoho, [Optimal Shrinkage of Singular Values](https://arxiv.org/abs/1405.7511).
- Batson and Royer, [Noise2Self](https://proceedings.mlr.press/v97/batson19a.html).
- Li, Fu and Zhang, [Spatial-Spectral Transformer](https://arxiv.org/abs/2211.14090).
