# ScalarLex — core source for anonymous review

This is a partial PyTorch source release for inspecting the model in Figure 2.
It does not include an end-to-end training, generation, or evaluation workflow.

## Reading guide

- **Local views** (`views.py`). Given a local segment, `recurrence_aware_views`
  separates trend, fluctuation, and transient content. The corresponding
  fields are `skeleton`, `rhythm`, and `event`.
- **Grouped representation** (`codec.py`, `models.py`; Eq. 1).
  `RepresentationBottleneck` projects the three views to groups of two, two,
  and one coordinates. `FiniteScalarQuantizer` maps each coordinate to a
  discrete ID and a numerical value on a fixed grid. The codec's `decoder`
  maps these values to a local latent vector, not to a complete waveform.
- **Conditional prediction** (`models.py`; Eqs. 3–4). In
  `ScalarStage1AR.forward`, a causal Transformer reads text embeddings
  and preceding units. Inside a unit, each coordinate is scored before its
  value updates the recurrent state. The final state predicts position,
  duration, offset, and amplitude (`knobs`). This excerpt shows the
  teacher-forced path, with model depth supplied explicitly.
- **Global scale** (`scale.py`; Eq. 5). `ScaleMDN` models the standardized
  mean and log standard deviation separately from the local attributes.

## Scope

These excerpts retain the core computations, with simplified interfaces.
The external text encoder, VQShape tokenizer and waveform decoder, sampling
loop, optional consistency loss, regional event executor, and calibration
are not included. The executor operates on generated sequences, not inside
the scalar predictor. No data, weights, run configurations, or results are
distributed. This package alone cannot reproduce the reported experiments.
