To install, clone this repo and sync its dependencies:

```bash
git clone https://github.com/rTreutlein/NL2PLN.git
cd NL2PLN
uv sync
```

`uv sync` installs PeTTaChainer directly from its GitHub repository; no sibling
checkout is required.

Have a look at `src/usage_example.py` for how to use the model.

- `nl2pln.py` is the main module that contains the NL2PLN model for training.
- `simba.py` contains training using the Simba optimizer.
- `gepa.py` contains training using the GEPA optimizer.
