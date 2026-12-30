# Roadmap

Pulso is an experimental beta maintained in spare time. This is a list of
priorities, not a schedule. Discussion and pull requests are welcome on any item.

## Now: a dependable beta

- Validate live sessions with a physical instrument and measure acoustic latency.
- Recover latency after an engine pause in live sessions.
- Confirm the timing compensation and beat-based pre-roll on real hardware with more
  material.
- Collect reports from other NVIDIA GPUs and other distributions.

## Next: musical tracking

- More reliable beat detection, with a visible confidence value.
- Compound and irregular meters (6/8, 5/4, 7/8).
- Better behavior during silences, breaks and endings.
- Smoother multitrack work: more consistent layers, solo/mute, mixing.

## Later

- Lower and better characterized end-to-end latency.
- Stronger recovery from poor networks.
- Lower memory use without audible loss.
- Better integration with Linux audio: JACK and PipeWire routing, Ardour workflows.
- English (and other) translations of the interface.

## Not planned

- Training or fine-tuning models inside Pulso.
- A hosted service or any mode that sends your audio to third parties.
