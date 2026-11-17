"""Recordings in, matrices out.

``recording``   ``RawRecording`` (channel data as a scanner kept them, read lazily) and
                ``MatrixRecording`` (a header and blocks x M x Q complex matrices: the one format
                the estimator's analysis reads, for real and for rehearsal recordings alike).
``verasonics``  MATLAB 7.3 files of a Verasonics Vantage (Trans, TX, TW, Receive, RcvData).
``espci``       the ESPCI Paris matrix-array files (``rfr`` and ``p``).

The readers need h5py (optional extra ``recordings``) and import it only when a file is opened.
"""
