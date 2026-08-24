# Quick Setup

Most of these tutorials assume you are familiar with python tools. If not, here's a quick set of commands to get you going.

If you are following the [runpod module](runpod_remote.md) then you want to set up your pod first, then run these on a remote terminal.

```bash
# Install git, python if they are not on your system, then:


# clone the repository of this tutorial
cd YOUR_DIRECTORY
git clone https://github.com/iliad-team/iliad-intensive-C.1.2.git illiad-exercises
cd illiad-exercises

# install uv
pip install uv

# Install other python packages needed
uv sync

# "activate the environment" i.e. set your command line's default python to the one you just set up.
. .venv/bin/activate


# Now you are free to run any scripts you like
python src/train.py
```

More details on uv are available in [another module](python_ml_ecosystem.md).


Sometimes you need a different version of pytorch. It's a fiddly library for reasons. I've found the simplest solution is to use uv's automode. But you can of course feed any errors into your agent and they'll probably be able to address it.

```bash
uv pip uninstall torch
uv pip install torch --torch-backend=auto
```