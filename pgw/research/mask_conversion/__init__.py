"""Mask-conversion algebra for pgw (research prototype, CPU only, numpy).

Companion code of ``research/reviews/mask-conversion-algebra.md``. Nothing here is used by the engine.

* :mod:`lwe_beaver`: server-only products under LWE (Beaver triples whose mask parts are pre-sent as
  ciphertexts), with gadget digits, worst-case noise bounds and a following int8 linear;
* :mod:`char_exp`: the exact exponential homomorphism ``x -> 2^(x/F)`` as a group character into
  ``Z_p[X]/(X^F - 2)`` (an attention-style numerator / denominator from additively masked exponents);
* :mod:`rank`: translation rank of a function on a masked input (the cost of evaluating it server-only with
  linearly homomorphic pre-sent material), Berlekamp-Massey, circulant ranks, the Fourier-extension
  construction that matches the lower bound, and multivariate (norm-coupled) rank growth;
* :mod:`rerun`: the re-run argument (a server-only procedure that outputs a fixed-mask encoding of a
  non-public-affine function leaks it);
* :mod:`cost_tables`: the cost tables of the review.

Toy parameters throughout (LWE dimensions of 64-512): they show correctness and noise growth, not security.
"""
