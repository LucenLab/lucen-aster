"""From recorded traces to the raw Tx-Rx matrix the estimator works in.

frontend: quantise -> demodulate at f0 inside a range gate -> lock in over on/off frames.
It knows nothing of the forward model or of the synthesiser; it turns (M, Q, T) samples
into an (M, Q) complex matrix and says what noise that matrix carries.
"""
