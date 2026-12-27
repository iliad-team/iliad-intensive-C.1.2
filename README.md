This course contains several self study modules on various ideas and techniques that introduce some of the more practical aspects of ML Research. I assume you are familiar with the basics of python and pytorch, and could write a small experiment in your field of interest with AI assistance.

We'll consider the sort of issues that you might face after you've written a first pass at an experiment, and are getting serious about getting something useful out of it, and give you some standard solutions and tools to try. The whole idea is to give you the knowledge to help guide your agents and some familiarity.


# How to use this course

I've split the course into several independent modules. Each starts from simple working code (supplied in the `src/` directory), and describes some particular enhancement to add. A tutorial is supplied for what to change, plus example solutions given in the `src/solutions/` directory. Each module also gives some further reading and stretch goals.

It's up to you how much you rely on coding agents. Feel free to have them write the majority of the code, if you feel you can still understand the purpose behind it. You may get the most value from a quick skim without any exercises at all!

I've rated modules with ⭐s for how generally useful they are. But you should consider what is likely going to be relevant to your work. E.g. If you use slurm or another HPC platform, then learning about Runpod will not be helpful. If you don't use pytorch or GPUs, then avoid that material, etc. If a module is especially useful, spend more time in the Further Reading and Stretch Goal sections.

# Prerequisites

Familiar with Python and pytorch, git, and coding agents.

Most of the modules build off a training loop example, it helps to be comfortable with what that's typically like in torch.

If you don't start with the [runpod module](docs/runpod_remote.md), you should be comfortable running things on your laptop or Google Colab. The [setup](docs/setup.md) instructions may help either way.

If you have a windows machine, you may find some instructions are less accurate.

# Modules

## [Runpod + VSCode Remote Extension](docs/runpod_remote.md) ⭐⭐⭐⭐⭐

It's straightforward to run things on your laptop or Google Colab, but sooner or later, you'll need hardware with particular GPUs, that you can leave running for extended periods. This module shows you how to rent an instance from a cloud service, and easily work with it via VSCode (or Cursor).

## [Weights and biases](docs/wandb.md) ⭐⭐⭐⭐

Experiments can often be long running, and leave around a lot of datafiles. Weights and biases (wandb) is a popular tool for monitoring running experiments and organizing the results.

## [Distributed Computing](docs/distributed_computing.md) ⭐⭐

Experiments under realistic conditions often involve large models or amounts of data. This module discusses the concerns you are likely to face, gives a brief intro to managing memory, and introduces torch.distributed, a way of spreading work between multiple GPUs.

## [Concurrent Computing](docs/concurrent_computing.md) ⭐⭐

Sometimes, your code is slow, but it's bottlenecked by something *other* than GPUs. This module introduces multithreading, which can resolve many of these issues. It discusses some of the performance issues you may see, and appropriate responses.

## [The Python and ML Ecosystem](docs/python_ml_ecosystem.md) ⭐⭐⭐

Given an empty project, agents often rely on the built in python tooling. But python has a huge amount of packages available. This module introduces some of the common ones. You'll have simpler, more robust code.

## [Publishing Your Project](docs/publishing_your_project.md) ⭐⭐

Your paper is written up, but you'd like to make sure others can use what you've got. This module gives a short checklist of tooling to make this smooth.