
# Distributed Computing

Experiments under realistic conditions often involve large models or amounts of data. This module discusses the concerns you are likely to face, gives a brief intro to managing memory, and introduces torch.distributed a way of spreading work between multiple GPUs.

You should probably work through the [Runpod exercise](runpod_remote.md) before this one, as you'll need easy access to a machine with multiple GPUs.

Note: This module is only really applicable if your code is using GPUs directly, or you are trying to configure packages/tools like [hugginface.Trainer](https://huggingface.co/learn/llm-course/chapter3/3)/[vLLM](https://docs.vllm.ai/en/latest/) which do so for you. Otherwise, consider reading the [Concurrent Computing](concurrent_computing.md) module instead.

# Background

GPUs, or more generally hardware accelerators, are pieces of hardware that connect to your computer. Unlike your CPU (the main computer processor), they are optimized for doing very large, repetitive operations, such as matrix multiplication. They are essentially fully independent computers - they each have their own processors, and their own memory (also called VRAM or sometimes HBM), clocks, schedulers and other bits.

pytorch manages much of the details. A given `pytorch.Tensor` object stores the data either your CPU (main computer processor), or another device. When you do operations with that tensor, pytorch will send the operation to the device the data is stored on, and if necessary wait for the result to complete. pytorch tries hard to make operations behave and feel similar regardless of what device is doing what.

Despite this abstraction, making efficient use of hardware accelerators is an enormous topic. But there's two ways that this complexity tends to intrude on even simple projects as your experiments get larger:

1) Your experiments start to take too long, and you need the performance boost of using multiple GPUs.
2) Your experiments consume too much memory, particularly for large models, and fail to run.

There are various forms of "parallelism" that are now standard patterns for addressing these. In the exercise, we'll use Distributed Data Parallelism, which can be an effective way to make use of multiple GPUs in situations where memory is not a constraint. Other forms of parallelism, notably Tensor Paralleism or Fully Shareded Data Parallelism, are better for memory constraints, but harder to use.

## Managing Memory

Sooner or later, you'll find your python script crashes because you've allocated too much memory. Typically you'll see an error message like `RuntimeError: CUDA error: out of memory`. 

Using multiple GPUs can get you access to more memory, but it's complicated and expensive. Let's review some of your options to avoid it before we do the excerise.

Every tensor occupies memory on the device that the tensor is on. You can move tensors between devices with [`to`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html). Typicaly your largest allocations will be from:
* Input data
* The model parameters itself
* Gradients, the main mechanism of pytorch's [automatic differentiation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html). Usually the same size of the model.
* Optimizer state, usually a multiple of the model size.
* Activations, intermediate tensors that are kept around during gradient calculations. These are influenced by both model size and data size

The last 3 are for training tasks only.

You can estimate the size of any tensor by multiplying it's size (number of elements) by the width of the datatype (e.g. `float32` contains 4 bytes). But it's usually easier to use a tool like `nvidia-smi` or `gpustat` to directly see how much memory in total is being used. Once you get near the total available, the program will probably fail immediately.

Larger models means more memory used for everything, and there is little that can be done about that. Modern GPUs have increasing amounts of memory in them to help deal with this, though frequently you'll find the larger more modern models have prices out of proportion to just their memory as they also contain more powerful processors and more fancy internals.

On the other hand, the memory consumed by your data (and activations) is more straighforward to manipulate. Keep as much stored on your CPU memory, disk, or on the internet as possible (as these storages are much more abundant), and only load a single batch at a time into the GPU. Conversely, any results should be accumulated or moved off the GPU once computed.

Thus simply tuning the batch size to be smaller is the easiest intervention here. This trades off memory for some efficiency, as GPUs are typically more efficient with larger batches. Thus pick the largest batch size that your GPU can tolerate and only reach for torch.distributed when you've got to batch size 1.

Batch size can sometimes alter the actual behaviour of your experiment, if you are doing a gradient step after each batch. In this case, use gradient accumulation instead, which decouples the amount of data evaluated at once (the micro-batch) from the main training loop (the batch).

## torch.distributed and Distributed Data Parallel


The execution of **`torch.distributed`** takes some getting used to. It runs n different processes of your python program, each operating in lock step. Hence when you write a print statement, you'll see `n` lines printed. If you want something to happen once, you must check the rank of your current process, which will be an integer between 0 and n-1. 

Typically torch.distributed runs one process for each GPU available, and use special functions to transfer or shard data across different processes. [ARENA has a good tutorial on these functions](https://learn.arena.education/chapter0_fundamentals/03_optimization/3-distributed-training/), but they're not always needed as torch also comes with modules that handle most of it for you.

**Distributed Data Parallel** (DDP) is one of the most basic distributed setups. In this case, each GPU holds an identical copy of the model, but the batch of data to be run is subdivided, and a fraction sent to each machine (called **sharding**). That means you can use it to distribute computation, but it won't help much lowering the memory usage of a large model.

torch's module for DDP handles most of the complexity for you. It wraps a model, so that internally when you use it:
* Subdivides the batch and sends each shard to a GPU (**broadcasting**)
* Runs the model per-GPU
* Concatenates the results on the master gpu (**gathering**)
* For training: sums the per-GPU gradients, and copies to all gpus (**all-reduce**), then apply identical gradient updates on each GPU

# Exercise

In this exercise, we'll adapt the `src/train.py` to use `torch.distributed`, and configure it to run Distributed Data Parallel.

Follow this tutorial for getting DDP and torch.distributed working on `src/train.py`. 

**https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html**

You can omit the last two sections: Model Paralleism is for larger models than this exercise, and torchrun mostly becomuse useful when distributing over mutiple machines.

To see any performance benefit, you'll need to rent a machine with at least two GPUs. 

In ideal cases, you should see things twice as fast. Play around with the batch size - larger batches should be possible because only fraction of the batch is on each GPU. For easy comparisons, you can run your code while restricting the available GPUs: type `CUDA_VISIBLE_DEVICES=0 <your usual run command>` and the code will only use the first GPU in the system.


## Example

```bash
root@c8c62732cc16:~/illiad-ml-eng-track-b# nvidia-smi -L
GPU 0: NVIDIA A40 (UUID: GPU-4920aac8-bb15-e692-88cb-866e317391e6)
GPU 1: NVIDIA A40 (UUID: GPU-ace3f7f0-3fe9-6dbd-01b9-0342b213cd76)

(simple-project) root@c8c62732cc16:~/illiad-ml-eng-track-b# time python src/solutions/ddp_train.py --max-steps 100
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
parameters: 11.45M
`loss_type=None` was set in the config but it is unrecognized. Using the default loss: `ForCausalLMLoss`.
We strongly recommend passing in an `attention_mask` since your input_ids may be padded. See https://huggingface.co/docs/transformers/troubleshooting#incorrect-output-when-padding-tokens-arent-masked.
You may ignore this warning if your `pad_token_id` (50256) is identical to the `bos_token_id` (50256), `eos_token_id` (50256), or the `sep_token_id` (None), and your input is not padded.
step   20 | train_loss 9.1044
step   40 | train_loss 7.6095
step   60 | train_loss 6.4364
step   80 | train_loss 6.3126
step  100 | train_loss 5.8680
[eval] step  100 | val_loss 5.8352 | ppl 342.15
Writing model shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  9.42it/s]
[ckpt] saved checkpoints/final

real    0m15.266s
user    0m14.526s
sys     0m2.027s


# Further Reading

* https://bssw.io/blog_posts/a-gentle-introduction-to-gpu-programming
* https://docs.modular.com/mojo/manual/gpu/architecture/
* https://learn.arena.education/chapter0_fundamentals/03_optimization/3-distributed-training/
