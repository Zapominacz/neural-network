## Neural network function approximation

This project follows the ["Neural Networks: Simpler Than You Think"](https://www.hamza.se/blog/neural-networks) article and extends it to approximate nonlinear functions such as `atan(x)` and `cos(x)` with a simple fully connected network.

### Requirements

- [asdf](https://asdf-vm.com) with the Python plugin installed
- [`uv`](https://docs.astral.sh/uv/) for dependency management

### Quick start

```bash
asdf install                                  # installs Python 3.12.11 from .tool-versions
uv sync                                       # creates the virtual environment and installs deps
uv run atan-train --epochs 1000 --target atan --plot-path artifacts/atan_fit.png
uv run atan-train --epochs 1000 --target cos --plot-path artifacts/cos_fit.png
uv run atan-train --epochs 1000 --target sin --plot-path artifacts/sin_fit.png
```

The CLI arguments are optional; defaults are tuned for quick experimentation. Use `--target {atan,cos,sin}` to switch between approximation tasks. When `sin` is selected the samples automatically span `[-pi, pi]`, matching the configuration described in Hamza's article.

### Sample fits

Plots below come directly from running:

```bash
uv run atan-train --epochs 2000 --log-every 200 --plot-path artifacts/cos.png --target cos
uv run atan-train --epochs 2000 --log-every 200 --plot-path artifacts/sin.png --target sin
uv run atan-train --epochs 2000 --log-every 200 --plot-path artifacts/atan.png --target atan
```

| Function | Result |
| --- | --- |
| atan | ![atan approximation](docs/plots/atan.png) |
| cos | ![cos approximation](docs/plots/cos.png) |
| sin | ![sin approximation](docs/plots/sin.png) |

