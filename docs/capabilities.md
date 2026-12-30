# Capabilities and limitations

`GET /api/v1/capabilities` reports the same information in a machine-readable form.

## What Pulso does

- **Accompaniment from audio.** Generates accompaniment for a WAV reference at 48 kHz,
  with optional pre-roll and several variations.
- **Roles.** `bass`, `drums`, `other`, `bass+drums`, `bass+other`, `drums+other` and
  `bass+drums+other`.
- **Sampling controls.** Temperature, top-k and guidance strength for style, audio and
  role, plus five ready-made performance profiles.
- **Analysis.** Tempo with a confidence status, key, duration, onset density and level.
- **Export.** WAV (16/24-bit PCM, 32-bit float) or FLAC (16/24-bit) at 44.1 or 48 kHz.

## How each part has been verified

| Part | Evidence |
| :--- | :--- |
| Offline generation | Real model on an RTX 3090, up to 600 s in one take |
| Default memory mode (FP32) | RTX 3090: about 9.6 GiB in use; 600 s generated in 409 s |
| Reduced memory mode (BF16) | RTX 3090: about 5.4 GiB in use; 600 s in 376 s. Experimental: sound quality has not been formally compared |
| Web interface | Chromium, automated; includes a phone-sized viewport |
| Two machines | Real network, with an audio file as input |
| Live session | Simulated engine and audio device, synthetic input |
| 280 ms timing compensation | Automated tests; a before/after check on a real GPU is pending |
| Beat-based pre-roll | Automated tests; a check on a real GPU is pending |

Not verified: a physical instrument in a live session, acoustic latency, GPUs other than
the RTX 3090, distributions other than Debian 13, iOS Safari and Android on real phones.

## Musical limitations

1. **Harmony is followed loosely.** In our measurements the harmonic correlation
   between the reference and the accompaniment was close to zero in every configuration
   tried, and raising the audio guidance did not improve it.
2. **Roles are hints.** A track generated with one role can contain other instruments. It
   is not a clean stem.
3. **It accompanies existing audio, but silence does not mute it.** The model can keep
   generating during rests and pauses, or come in during a silent beginning. A reference
   that is entirely silent or neutral gives unpredictable results.
4. **Tempo detection is fallible**, especially with rubato, sparse material or compound
   and irregular meters. When it is not reliable Pulso says so instead of showing a
   number, and you can enter or tap a reference tempo. That reference sizes the initial
   pre-roll; it does not control the engine's tempo during the performance.
5. **Pre-roll is offline only.** A live session can only use audio it has already heard.

## Technical limitations

1. **Live latency can build up.** After a pause in the engine, the client keeps about
   0.5 s of extra latency until the session restarts.
2. **Little real-time headroom.** On an RTX 3090 the model needs about 85 % of real time.
   Another process using the GPU can cause dropouts.
3. **One GPU job at a time.** Offline generation is rejected during a live session.
4. **The process can crash while shutting down** because of a known problem in XLA's
   cleanup. It happens after the work is finished and does not affect saved files.
5. **Ten minutes is the longest take verified.** Longer ones may work but are untested.
6. **Live audio is not encrypted.** See [authentication](authentication.md).
