# PC-GD-GNN

PyTorch implementation of the priority-conditioned gradient-driven graph neural
network for *Delay-Aware Joint Scheduling and Beamforming for Dynamic ISAC:
A Priority-Conditioned Gradient-Driven GNN Approach*.

Given communication and sensing channels and their task priorities, the network
produces complex transmit beams and a binary sensing schedule in one forward
pass. The default architecture uses four message-passing layers, eight hidden
channels and eight attention heads.

The CC encoder takes four features. The SC encoder takes the real and imaginary
parts of the normalized stream response and `log1p` of the aggregate echo-power
ratio, as in Eq. (27). The default model has 153,680 trainable parameters.

## Python interface

Requires Python 3.10+ and PyTorch 2.0+. Install the package from this directory
with `python -m pip install .`, or import it directly from the repository root.

Create a model with freshly initialized weights.

```python
from pc_gd_gnn import PCGDGNN

model = PCGDGNN()
```

### Inputs to `model(...)`

`B` is the batch size, `M` the number of communication users, `K` the number
of sensing targets and `N` the number of transmit antennas. Use complex64
channels with float32 real inputs for the default model. Place the model and
all input tensors on the same device. Power quantities use linear units.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `h_user` | `[B, M, N]` | Complex user channel vectors |
| `g_target` | `[B, K, N]` | Complex target channels before threshold normalization |
| `communication_weights` | `[B, M]` | Nonnegative user priorities |
| `sensing_rewards` | `[B, K]` | Target priorities. Positive values mark active targets |
| `sensing_thresholds` | `[B, K]` | Positive echo power thresholds |
| `noise_power` | scalar or `[B]` | Positive communication noise power |

Use `total_power` to set the transmit power budget and `packet_rate_scale`
to convert rates to potential packet departures. Both accept a scalar or a
tensor of shape `[B]`. The optional `queue_lengths` tensor of shape `[B, M]`
caps departures at each user's backlog.

### Outputs

The returned dictionary contains `beams` of shape `[B, M, N]`, with one
complex vector per user. The network computes the echo power relative to each
target's threshold in `sensing_ratio` and selects active targets with a ratio
of at least one in `hard_schedule`. Both have shape `[B, K]`.

Other entries include `raw_beams`, `total_power`, `physical_completion`,
the input priorities, and per-user `sinr`, `rate` (natural logarithm),
`potential_departures` and `served_packets`.

## Source

- [model.py](pc_gd_gnn/model.py) defines `PCGDGNNConfig`, the priority encoder,
  edge FiLM, complex message passing and beam readout.
- [_ops.py](pc_gd_gnn/_ops.py) implements masked attention, priority normalization,
  power projection and channel-response calculations.
