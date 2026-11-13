# CIFAR-10 task-free appearance-shift benchmark

The `cifar10` source uses the official 50,000 training and 10,000 test
examples with an independent stratified validation subset. Domain shifts
retain all ten labels and one shared classifier output.

Supported deterministic corruption policies: brightness, contrast, average
blur, channel color-shift, a fixed seeded sensor-noise pattern, and none.
The fixed-noise pattern is intentionally NOT fresh iid corruption on each
exposure. Domain 0 is always uncorrupted. Magnitude increases with
domain/(J-1), severity fraction, and `cifar_severity_scale`.

RGB tensors enter as uint8 NHWC and are transformed to float NCHW in [0,1].
A dedicated `small_cnn` architecture is provided. It is NOT part of the
original author's MNIST MLP reproduction, and full matrix FOO-VB is currently
unsupported on this CNN. The BGD diagonal posterior equation remains
unchanged.

Unit/integration tests use offline synthetic tensor fixtures; successful
execution against real CIFAR and GPU results are not claimed.
