# Weights And Biases

Experiments can often be long running, and leave around a lot of datafiles. Weights and biases (wandb) is a popular tool for monitoring running experiments and organizing the results.

# Exercise

Set up your own account with [Weights And Biases](https://wandb.ai/site/models/) and follow their instructions to adapt `src/train.py` to record training loss. https://docs.wandb.ai/models/track/create-an-experiment

[IMG]

# Stretch Goals

Wandb also comes with sweep functionality which repeatedly runs an experiment with different parameters, recording a range of results. https://docs.wandb.ai/models/sweeps. See if you can adapt the code to sweep over a range of possible learning rates.