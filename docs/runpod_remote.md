# Runpod + VSCode Remote Extension

Motivation:

It's straightforward to run things on your laptop of Google Colab, but sooner of later, you'll need hardware with particular GPUs, that you can leave running for extended periods. This module shows you how to rent an instance from a cloud service, and easily work with it via VSCode (or Cursor).

Using ssh and VS Code Remote as described is suitable for quite a few use cases. But another common way of accessing compute is using a "HPC clusters", which expect you to organize your work into jobs, and you rarely get long term access to a fixed amount of hardware, which is not covered here.

# Exercise

For small scale and independent research, it is common to rent machines from cloud service providers. These supply a range of machines (called instances, or nodes). To run operations on these machines you must send connect to them and send instructions in a command-line terminal. This gets annoying quickly, so typically you'll interact with these machines through the Remote-SSH extension of VSCode, which makes working on these instances feel very similar to working on your local machine.

For this tutorial, we use a provider called Runpod who are pretty reliable. But there are many providers to choose from. Runpod calls individual instances "pods", but this is not universal terminology.

## Getting a Runpod Account

Sign up at https://console.runpod.io/ and top up $10.

In-person, the TAs should have a shared account you can use instead.

## Setting up SSH

Before creating a pod, you need to follow these instructions so you will be
able to connect to it. 

Do section "Generate an SSH Key and Add it to your Account" from https://docs.runpod.io/pods/configuration/use-ssh.

⚠️ If you are using a shared account, be careful not to delete other entries in User Settings Public SSH Keys.

## Getting a Runpod Instance

You can deploy a new pod at https://console.runpod.io/deploy.

Here, you can select what GPU(s) your instance will have and other details.

For now, select something cheap and available, such as an A40.

You can leave most settings unchanged, here are the settings most relevant to you:

 * Pod Name: You should change this to something including your own name, and your planned usage. E.g. `adam-dev`.
 * GPU Type / Count: Self explanatory
 * Template: Presets for a number of important settings. 
  
   * Image: This determines what is pre-installed on your instance

 * Region: You'll find your instance more responsive if you are in the same region as it.
 * Network volume: a Runpod feature to allow sevaral pods to share the same disk storage, allowing easy transfer of files.

 
Edit the template, and increase the Container Disk to 50GB. The default is often a bit small, and the cost is negligable.

Then hit the Deploy On-Demand button.

<img src="images/runpod_deploy.png" />

After a bit of time, you should be able to see your instance in the [list of pods](https://console.runpod.io/pods).

<img src="images/runpod_pod_list.png" />

⚠️ Remember to Stop **and Terminate** your pod when you are done, as Runpod will be billing you until you do so. 

⚠️ Stopping a pod deletes all data not in the `/workspace` folder, and Terminating a pod will delete even that, unless it's a network storage. So be careful!


## Connecting to a Pod with VS Code

Install VSCode if you don't already have it. Cursor is also a popular choice, which is a VSCode clone with integrated AI assistants. 

Then follow the instructions here, skipping any SSH setup you've already done.

https://docs.runpod.io/pods/configuration/connect-to-ide


## Next Steps

The runpod docs end with opening the empty `/workspace` directory.

You know you are successful if you the bottom left looks similar to this:

<img src="images/vscode_remote_indicator.png" />

Now you can browse and create files in VSCode, and open a terminal from the menu.

From here, you should find out how to clone this repository (https://github.com/BorisTheBrave/illiad-ml-eng-track-b.git) into the remote, and open it as a folder.

Use the built-in terminal open a remote termianl. a python command. You should be able to run `uv run src/train.py` to run the training script used by some other modules. After doing so, you may need to run VS Code's command "Python: Select Interpreter" to select the newly created environment (`./.venv/bin/python`). uv is described more in [another module](python_ml_ecosystem.md).

# Stretch Goals

VSCode is very powerful, and has a lot of features and extensions to install. Tryout either the Claude Code extension for VS Code, or Cursor. These are great ways to get integrate your editor with coding agents.

VSCode has some tutorials on useful shortcuts and other amterial (https://code.visualstudio.com/docs/introvideos/basics).

You may also wish to learn some basic Linux terminal commands, as there are still times when they come in handy.

