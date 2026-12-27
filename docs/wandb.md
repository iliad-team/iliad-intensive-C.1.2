# Weights And Biases

Experiments can often be long running, and leave around a lot of datafiles. Weights and biases (wandb) is a popular tool for monitoring running experiments and organizing the results.

# Exercise

Set up your own account with [Weights And Biases](https://wandb.ai/site/models/) and follow their instructions to adapt `src/train.py` to record training loss. https://docs.wandb.ai/models/track/create-an-experiment



```bash
$ wandb login --relogin
wandb: Logging into https://api.wandb.ai. (Learn how to deploy a W&B server locally: https://wandb.me/wandb-server)
wandb: Create a new API key at: https://wandb.ai/authorize?ref=models
wandb: Store your API key securely and do not share it.
wandb: Paste your API key and hit enter: 
wandb: Appending key for api.wandb.ai to your netrc file: /root/.netrc
wandb: W&B API key is configured. Use `wandb login --relogin` to force relogin

$ python src/solutions/wandb_train.py
...
[ckpt] saved checkpoints/final
wandb: Adding directory to artifact (checkpoints/final)... Done. 0.1s
wandb: 
wandb: Run history:
wandb:          eval/loss █▆▅▄▃▂▂▂▁▁
wandb:    eval/perplexity █▅▃▃▂▂▁▁▁▁
wandb: model/parameters_m ▁
wandb:    train/grad_norm █▇▂▁▂▃▄▄▃▅▄▆▄▄▅▄▇▅▄▆▄▅▇▄▆▆▄▆▅▅▄▅▄▅▆▅▅▅▅▆
wandb:         train/loss █▆▄▄▃▃▃▂▃▂▂▃▂▂▂▁▃▂▂▂▂▁▂▂▂▁▁▂▂▂▁▂▂▁▁▁▁▁▁▁
wandb:           train/lr ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
wandb: 
wandb: Run summary:
wandb:          eval/loss 4.25124
wandb:    eval/perplexity 70.19265
wandb: model/parameters_m 11.45376
wandb:    train/grad_norm 1.33112
wandb:         train/loss 4.85334
wandb:           train/lr 0.0003
wandb: 
wandb: 🚀 View run magic-silence-1 at: https://wandb.ai/boris-the-brave/illiad-ml-eng-track-b/runs/vs4h1wac
wandb: ⭐️ View project at: https://wandb.ai/boris-the-brave/illiad-ml-eng-track-b
wandb: Synced 5 W&B file(s), 0 media file(s), 6 artifact file(s) and 0 other file(s)
wandb: Find logs at: ./wandb/run-20260329_184856-vs4h1wac/logs
```

> [!NOTE]
> This run and its charts were recorded before a fix to the loss in the script. You should now see lower losses, with a final `eval/loss` of about 3.26.

<img src="images/wandb_charts.png" />


# Stretch Goals

Wandb also comes with sweep functionality which repeatedly runs an experiment with different parameters, recording a range of results. https://docs.wandb.ai/models/sweeps. See if you can adapt the code to sweep over a range of possible learning rates.