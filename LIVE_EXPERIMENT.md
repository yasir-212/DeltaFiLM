# Live over-the-air test of the frozen DeltaFiLM-C pipeline (protocol for the authors' own lab)

Purpose: replace the emulated live front end (paper Sec. 9.1) by real transmissions. Run it only on equipment and
networks you own or are authorized to test.

1. Hardware. One ESP32 receiver configured exactly as in the benchmark (CSI of the LLTF, 51 used subcarriers, RSSI and
   noise floor logged per frame). Two ESP32 transmitters: Bob (legitimate) and Mallory (impostor) at 3-36 cm from
   Bob, as in the benchmark, plus a moving-receiver run (0.12-0.5 m/s).
2. Traffic. Bob sends at about 90 frames/s; Mallory at about 10 frames/s with the same source address field.
3. Power. Mallory sweeps its transmit power per frame over the ESP32 steps from -15 to +5 dB relative to Bob's
   setting (one step per frame, uniformly at random). Record the step with every frame.
4. Adaptive attack. Pre-register the rule: for every impostor frame, the attacker's best step is the one with the
   lowest frozen-DeltaFiLM-C score among the recorded steps of the same 100-ms window (an upper bound on any causal
   attacker). Report clean, random-step and adaptive-step detection at the LOCO/conformal 1% threshold.
5. Pipeline. Convert the logs with `extval/run_extval.py` (format adapter), score with the shipped checkpoints
   (`R.load_model('dfm6c', s)`, five seeds), and run the closed-loop replay of `stream_v10.py` (anchored and chain,
   q = 0.5, 0.75, 1) and `cert_alert_v20.py` for the certified station alerts.
6. Freeze this file, the analysis script and the thresholds (hash them) before the first impostor frame is recorded.
