
# Distributed Computing

Experiments under realistic conditions often involve large models or amounts of data. This module discusses the concerns you are likely to face, gives a brief intro to managing memory, and introduces torch.distributed a way of spreading work between multiple GPUs.

This module is only really applicable if your code is using GPUs directly, or you are trying to configure libraries/tools like hugginface.Trainer/vLLM which do so for you. Otherwise, consider reading the [Concurrent Computing](concurrent_computing.md) module instead.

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

# Exercise

# Further Reading

* https://bssw.io/blog_posts/a-gentle-introduction-to-gpu-programming
* https://docs.modular.com/mojo/manual/gpu/architecture/