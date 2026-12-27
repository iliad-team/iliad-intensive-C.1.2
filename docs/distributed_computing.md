
# Distributed Computing

Experiments under realistic conditions often involve large models or amounts of data. This module discusses the concerns you are likely to face, gives a brief intro to managing memory, and introduces torch.distributed, a way of spreading work between multiple GPUs.

You should probably work through the [Runpod exercise](runpod_remote.md) before this one, as you'll need easy access to a machine with multiple GPUs.


> [!NOTE]
> This module is only really applicable if your code is using GPUs directly, or you are trying to configure packages/tools like [huggingface.Trainer](https://huggingface.co/learn/llm-course/chapter3/3)/[vLLM](https://docs.vllm.ai/en/latest/) which do so for you. Otherwise, consider reading the [Concurrent Computing](concurrent_computing.md) module instead.

# Background

GPUs, or more generally hardware accelerators, are pieces of hardware that connect to your computer. Unlike your CPU (the main computer processor), they are optimized for doing very large, repetitive operations, such as matrix multiplication. They are essentially fully independent computers - they each have their own processors, and their own memory (also called VRAM or sometimes HBM), clocks, schedulers and other bits.

pytorch manages many of the details. A given `pytorch.Tensor` object stores the data either on your CPU (main computer processor), or another device. When you do operations with that tensor, pytorch will send the operation to the device the data is stored on, and if necessary wait for the result to complete. pytorch tries hard to make operations behave and feel similar regardless of what device is doing what.

Despite this abstraction, making efficient use of hardware accelerators is an enormous topic. But there's two ways that this complexity tends to intrude on even simple projects as your experiments get larger:

1) Your experiments start to take too long, and you need the performance boost of using multiple GPUs.
2) Your experiments consume too much memory, particularly for large models, and fail to run.

There are various forms of "parallelism" that are now standard patterns for addressing these. In the exercise, we'll use Distributed Data Parallelism, which can be an effective way to make use of multiple GPUs in situations where memory is not a constraint. Other forms of parallelism, notably Tensor Parallelism or Fully Sharded Data Parallelism, are better for memory constraints, but harder to use.

## Managing Memory

Sooner or later, you'll find your python script crashes because you've allocated too much memory. Typically you'll see an error message like `RuntimeError: CUDA error: out of memory`. 

Using multiple GPUs can get you access to more memory, but it's complicated and expensive. Let's review some of your options to avoid it before we do the exercise.

Every tensor occupies memory on the device that the tensor is on. You can move tensors between devices with [`to`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html). Typically your largest allocations will be from:
* Input data
* The model parameters themselves
* Gradients, the main mechanism of pytorch's [automatic differentiation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html). Usually the same size as the model.
* Optimizer state, usually a multiple of the model size.
* Activations, intermediate tensors that are kept around during gradient calculations. These are influenced by both model size and data size

The last 3 are for training tasks only.

You can estimate the size of any tensor by multiplying its size (number of elements) by the width of the datatype (e.g. `float32` contains 4 bytes). But it's usually easier to use a tool like `nvidia-smi` or `gpustat` to directly see how much memory in total is being used. Once you get near the total available, the program will probably fail immediately.

Larger models mean more memory used for everything, and there is little that can be done about that. Modern GPUs have increasing amounts of memory in them to help deal with this, though frequently you'll find the larger more modern models have prices out of proportion to just their memory as they also contain more powerful processors and more fancy internals.

On the other hand, the memory consumed by your data (and activations) is more straightforward to manipulate. Keep as much stored on your CPU memory, disk, or on the internet as possible (as these storages are much more abundant), and only load a single batch at a time into the GPU. Conversely, any results should be accumulated or moved off the GPU once computed.

Thus simply tuning the batch size to be smaller is the easiest intervention here. This trades off memory for some efficiency, as GPUs are typically more efficient with larger batches. Thus pick the largest batch size that your GPU can tolerate and only reach for torch.distributed when you've got to batch size 1.

Batch size can sometimes alter the actual behaviour of your experiment, if you are doing a gradient step after each batch. In this case, use gradient accumulation instead, which decouples the amount of data evaluated at once (the micro-batch) from the main training loop (the batch).

## torch.distributed and Distributed Data Parallel


The execution of **`torch.distributed`** takes some getting used to. It runs n different processes of your python program, each operating in lock step. Hence when you write a print statement, you'll see `n` lines printed. If you want something to happen once, you must check the **rank** of your current process, which will be an integer between 0 and n-1. 

Typically torch.distributed runs one process for each GPU available, and uses special functions to transfer or shard data across different processes. [PyTorch has a good tutorial on these functions](https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html), but they're not always needed as torch also comes with modules that handle most of it for you.

**Distributed Data Parallel** (DDP) is one of the most basic distributed setups. In this case, each GPU holds an identical copy of the model, but each receives a different batch of data. When it comes to training, the gradients from each GPU need to be averaged, then distributed back to each GPU, an operation called all-reduce. DDP is effective for using larger batches or speeding computation, but it won't help much lowering the memory usage of a large model.

torch supplies a module for DDP that wraps an existing pytorch model. It handles the gradient reduction, so you can mostly treat it like a normal torch model. But you are responsible for ensuring each GPU receives different input data. In the example solution, this is handled by a `DistributedSampler`, which shuffles the data and gives each GPU its own part, but this isn't the only way.

# Exercise

In this exercise, we'll adapt the `src/train.py` to use `torch.distributed`, and configure it to run Distributed Data Parallel.

Follow this tutorial for getting DDP and torch.distributed working on `src/train.py`. 

**https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html**

You can omit the last two sections: Model Parallelism is for larger models than this exercise, and torchrun mostly becomes useful when distributing over multiple machines.

> [!NOTE]
> If you get error `torch.distributed.DistNetworkError: The server socket has failed to listen on any local network address`, then torch.distributed has failed to clean up properly. Kill any running processes with `killall python`.

To see any performance benefit, you'll need to rent a machine with at least two GPUs. 

## Example

For easy comparisons, you can run your code while restricting the available GPUs: type `CUDA_VISIBLE_DEVICES=0 <your usual run command>` and the code will only use the first GPU in the system.

To make a fair comparison when running with two GPUs, we halve the batch size. That way each step is doing as much work as before, just faster. 

```bash
$ nvidia-smi -L
GPU 0: NVIDIA A40 (UUID: GPU-4920aac8-bb15-e692-88cb-866e317391e6)
GPU 1: NVIDIA A40 (UUID: GPU-ace3f7f0-3fe9-6dbd-01b9-0342b213cd76)

$ time CUDA_VISIBLE_DEVICES=0 python src/solutions/ddp_train.py --max-steps 300 --batch-size 200
...
[eval] step  300 | val_loss 4.6315 | ppl 102.67
real    1m33.097s

$ time CUDA_VISIBLE_DEVICES=0,1 python src/solutions/ddp_train.py --max-steps 300 --batch-size 100
...
[eval] step  300 | val_loss 4.6033 | ppl 99.82
real    0m55.109s
```

We could also have kept the same per-gpu batch size, then there would be no speedup, but each batch would make further progress in training (lower validation loss).

```bash
$ time CUDA_VISIBLE_DEVICES=0,1 python src/solutions/ddp_train.py --max-steps 300 --batch-size 200
...
[eval] step  300 | val_loss 4.5349 | ppl 93.22
real    1m34.388s
```

> [!NOTE]
> These runs were recorded before a fix to the loss in the scripts. You should now see losses that are about 1 lower (around 3.5). The comparison stays the same.

# Stretch Goals

* Try to get a multi-machine setup working with torchrun.
* Try [PyTorch's tutorial](https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html) on writing distributed applications.


# Further Reading

* https://bssw.io/blog_posts/a-gentle-introduction-to-gpu-programming
* https://docs.modular.com/mojo/manual/gpu/architecture/
* https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html
