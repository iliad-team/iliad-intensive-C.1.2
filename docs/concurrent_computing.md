# Concurrent Computing

Sometimes, your code is slow, but it's bottlenecked by something *other* than GPUs. This module introduces multithreading, which can resolve many of these issues. It discusses some of the performance issues you may see, and appropriate responses.

> [!NOTE]
> Note the terms concurrent, distributed and parallel have specific technical meanings not discussed here.

## Background

When your experiment starts to slow, one of the easiest ways to make it faster is to do lots of things simultaneously. Sometimes that is not possible - training a model for example, has a certain amount of sequentiality as each batch must follow the next.

But very commonly you have experiments which are [**embarrassingly parallel**](https://en.wikipedia.org/wiki/Embarrassingly_parallel), i.e. you have lots of completely independent things you want to do. You might be sweeping over a set of parameters, or perhaps repeating an experiment with a different random seed.

To figure out if parallelism is for you, you first need to identify the bottleneck, which is commonly one of:
* [High GPU Usage](#high-gpu-usage)
* [High CPU Usage](#high-cpu-usage)
* [Input/Output operations](#inputoutput-operations)
* [Waiting on an API](#waiting-on-an-api)

### High GPU Usage

Any usage above 30% can be considered a bottleneck - it's impossible to see 100% compute usage of GPUs as overheads like data transfer get in the way.

If you are bottlenecked by GPU performance, see [Distributed Computing](distributed_computing.md). 

### High CPU Usage

Your CPU contains many cores which are capable of independent computation, but unless you are explicit about using them, a python program will only use one.

You can improve this using multiprocessing, for example with [ProcessPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor), which is used much like the ThreadPoolExecutor described below. This is the easiest way for your python program to access all cores of your CPU. Multithreading rarely helps here, as normally only one thread at a time can run python code.

But before doing so, ask yourself what operations you are doing that actually *need* a lot of CPU based compute.
* Can you run the same thing on a GPU? It will be orders of magnitude faster.
* Is the operation itself written in normal python (e.g. using `for` loops)? Python is incredibly slow. You'll benefit from using a library (such as numpy)

The most common source of CPU bottlenecks in ML code is processing datasets and tokenizing. The libraries for these usually come with multithreading or multiprocessing options for you.

### Input/Output operations

Reading/writing data, from disk or from the web, can be a slow process, and is bottlenecked by the speed of your storage device/network bandwidth. Typically, adding some parallelism here can help eliminate some inefficiencies from overheads such as latency, but won't move the needle much. Try multithreading with a relatively low count, like 8.

### Waiting on an API

Often you'll be calling a third party service, particularly for inference. These services have a lot of beefy servers backing them, so can handle a lot of simultaneous requests. As they typically charge per usage, adding parallelism will just get you the same results faster, but at identical cost. Win!

In practice, they put in rate limits to stop you hitting their servers too hard. Using these APIs is often a matter of tweaking parallelism, retry counts and sleeps to get the desired results.

## Parallelism in Python

Unfortunately, Python is a rather fractured ecosystem when it comes to parallelism. There are several different techniques for multithreading and it's also common to see multiprocessing techniques too.

I recommend you pick one of the two approaches, and use it consistently. Consider adding it to your `AGENTS.md` file.

* [ThreadPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor) - maintains a pool of N worker threads, you submit work to the pool, then wait for it to all be done. Dead simple, foolproof, but has some limitations for more complex concurrency operations
* [asyncio](https://docs.python.org/3/library/asyncio.html) - rapidly switches between different tasks depending on what work needs doing (inside a single thread). Much more flexible, but it scatters `async` and `await` keywords over your *entire* codebase, and it's only good for IO and waiting, it won't give any benefit to CPU intensive code.

You probably don't need multiprocessing at all, except for CPU intensive python code and [multi-gpu support](distributed_computing.md). 

## Exercise

> [!NOTE]
> I ran out of time and this exercise is not great, sorry!


In `src/eval.py` is a simple script for performing a TruthfulQA eval on a given model, calling the model by API. Realistically, you'd probably use [Inspect](https://inspect.aisi.org.uk/) to do this and not a python script, but this is an example.


Because we're calling a remote service, we should be able to crank up the parallelism. But you cannot set it too high or else you'll be rate limited (rejected by the server). Unfortunately, this is difficult to experiment with in a tutorial - the service providers are very aggressive with rate limiting for free or low tier accounts.

Nonetheless you are welcome to try. Get the script working. You'll need an API key for a model to run against, which should be filled into your `.env` file. See the [dotenv section of Python Tooling](python_ml_ecosystem.md). Then update it to use a ThreadPoolExecutor to concurrently call the service.




