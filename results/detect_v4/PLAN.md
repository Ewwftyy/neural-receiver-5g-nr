# Detector study v4: plan written before running (2026-11-08)

The shadow rule stays as frozen in results/detect_confirm/RULE.md (LS decodes every 10th slot;
alarm when at least 3 of the last 100 shadow slots are LS-only passes; no decisions in the first
500 slots). Nothing is tuned on v4 data. Labels: the 2-point rule against LS, from measured
post-change pass rates. All TDL streams use time-correlated channels (corr_channel.py).

## Questions and suites
1. Are the 6 misses at 1 s slow detections or real misses? Suite after3s: the v3 lost streams
   (and two fine controls) with 3 s after the change instead of 1 s. Reported: caught within 1 s
   and within 3 s.
2. Does failure nesting hold for a second architecture? Suite hybrid: the hybrid receiver
   (narrow- and wide-trained) is the monitored receiver.
3. Does it hold for other causes of failure? Suite impair: after the change, an impairment the
   receivers never saw in training: phase noise (0.3 and 1 degree per sample), IQ imbalance
   (3 dB, 15 degrees), harder PA clipping (1-2 dB), or a co-channel interferer (SIR 10 and 5 dB;
   it uses the same DMRS sequence, so it also contaminates the pilots: a worst case).
   Monitored: narrow neural, wide neural, narrow hybrid. Eb/N0 8 dB.
4. Does it hold on measured channels? Suite dichasus: DICHASUS ad25 channels (indoor, RMS delay
   spread 6-87 ns) in measurement-time order, simulated transmitter and noise. These are all
   in range, so this suite tests false alarms only.

## Comparison with Elnashar (arXiv 2605.26157), reproduced as published
R5: per slot, the fraction of coded bits whose hard decisions differ between the neural and the
classical (LS + LMMSE equaliser) LLRs; use the classical receiver for that slot when it exceeds
tau = 0.05. R5c: among disagreeing bits, use the neural receiver if it is the more confident
(median-normalised |LLR|) on more than half, otherwise the classical one; no disagreement ->
neural. Both decide slot by slot with no memory and need the classical receiver on every slot.

Policies compared on every stream (pass rate before and after the change, extra decoding cost):
always neural; always LS; R5; R5c; shadow rule (neural until the alarm, LS after it);
per-slot oracle (pass if either receiver passes; an upper bound no real policy reaches).

## Pass criteria for the shadow rule (unchanged)
at least 95% of lost runs caught (reported at 1 s and 3 s), none early; no alarm in any fine run;
in-competence LS-only rate at or below 1e-4 (95% upper bound). Failures are reported, not fixed.

## Changes after seeing data
(none yet)
