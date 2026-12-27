# The Python and ML Ecosystem

Given an empty project, agents often rely on the built in python tooling. But python has a huge amount of packages available. This module introduces some of the common ones.

You don't need to be familiar with many of these. But you should know they exist, so you are prepared to use them if they come up.

Often it's useful to have a common *starting project* with useful tooling pre-installed, so you don't need to think about it. You can find a large and very opinionated one at https://github.com/safety-research/safety-tooling/.

I start with python generic tools, and move on to more ML and AI specific ones nearer the end.


## Package management: [uv](https://docs.astral.sh/uv/)

To install any python package, you need a package manager. The built in one is pretty bad, nearly everyone uses a tool called uv instead. It's very fast, has a good design, and has every feature you might need.

All the code in this repository is designed for use with `uv`. You can tell because there is a `pyproject.toml` file detailing dependencies and uv config, and a `uv.lock` recording the exact package versions I used when I set things up. You usually don't need to touch these files directly, uv will manage them.

### Exercise

This repo is already set up with `uv` and you used it when following the [setup](setup.md) instructions. Try adding/removing some packages.

## Secrets management: [dotenv](https://pypi.org/project/python-dotenv/)

Often, you'll need to grant your software permission to do something on your behalf. The most common way of doing this is by API keys. These are secret strings that operate a bit like passwords - any software that possesses the key can act on your behalf in some way. They are sometimes configurable to limit the extent of permissions granted. Examples include HF_TOKEN for saving/loading data with huggingface, and OPENAI_API_KEY for connecting to OpenAI's models.

Obviously, putting these strings inside your code would be a bad idea - when you publish on github, you'll be sharing your secret to the world!

Instead, secrets should always be passed into your program from elsewhere. Commonly, this uses a technique called environment variables. These are a standardized way of passing additional data into a program when it starts, and you can usually identify them because they are ALL_CAPS_LIKE_THIS.

To simply run a program with environment variables, you can simply do one of

```bash
# Set MY_ENV_VAR for just this run
MY_ENV_VAR=my_secret python my_program.py

# Set MY_ENV_VAR for this terminal session
export MY_ENV_VAR=my_secret
python my_program.py
```

But both of these are temporary. Setting up your system to [permanently remember the settings](https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety#h_a1ab3ba7b2) is a bit annoying and usually a bad idea.

Instead, python package dotenv supplies a middle ground. You save your secrets in a file called `.env` which is put at the root of your repo, **but excluded from git and from agents**. dotenv will load this file, and treat it as if you'd actually set up the env var as above.

```python
from dotenv import load_dotenv
import os

# Load from the .env file
load_dotenv()

# Actually read an environment variable
my_env_var = os.environ["MY_ENV_VAR"]
my_env_var = os.environ.get("MY_ENV_VAR", "default value")
```


> [!NOTE]
> I've only really scratched the surface of security concerns here. Please speak to a professional if you have a greater need to protect things.

## Managing configuration objects: [dataclass](https://docs.python.org/3/library/dataclasses.html) or [pydantic](https://docs.pydantic.dev/latest/)

Unless you are careful, AI coded code can end up looking like this:

```python
def train(cfg):
    if not isinstance(cfg, dict):
        raise TypeError(f"cfg must be a dict, got {type(cfg).__name__}")
    try:
        sample_args = cfg["sample_args"]
    except KeyError as e:
        raise KeyError("cfg must contain key 'sample_args'") from e
    if not isinstance(sample_args, dict):
        raise TypeError(
            f"cfg['sample_args'] must be a dict, got {type(sample_args).__name__}"
        )
    try:
        n = sample_args["num_steps"]
    except KeyError as e:
        raise KeyError(
            "cfg['sample_args'] must contain key 'num_steps'"
        ) from e
    if type(n) is bool or not isinstance(n, int):
        raise TypeError(
            "cfg['sample_args']['num_steps'] must be an int "
            f"(got {type(n).__name__})"
        )
```

Wouldn't this be better?

```python
def train(cfg: Config):
    n = cfg.sample_args.num_steps
```

In the first case, `cfg` is a `dict`. Dicts are a very convenient way of storing data. But they are too flexible - an agent sees them, and it cannot be certain what the dict is going to contain. What you need is a way to declare exactly what cfg can and cannot contain. Then any code using it needs to have far fewer checks, and additionally, anyone reading the code (human or agent) will be able to easily figure out what data is available without having to read a lot of code.

> [!NOTE]
> Classes are used for a lot more than data in python. But your agent will have better intuitions about other use cases.

There's two popular packages for storing data in a typed class. 

**dataclasses** is built in to python, and is a fairly simple mechanism:

```python
from dataclasses import dataclass

# Define the dataclasses
@dataclass
class SampleArgs:
    num_steps: int
    batch_size: int = 8
    lr: float = 0.01

# Create a dataclass from a dict
sample_args_dict = {'num_steps': 100}
sample_args = SampleArgs(**sample_args_dict)

# dataclasses come with many handy features
print(sample_args)
# Prints "SampleArgs(num_steps=100, batch_size=8, lr=0.01)"
```

The dataclass will check that there are no extra fields and fill in any missing default values.

You can add `: int` after a field to hint that it contains an int, but dataclasses will not actually check this. This makes dataclass somewhat awkward for nested classes.

Instead, I prefer **pydantic**, which operates very similarly:

```python
from pydantic import BaseModel

class SampleArgs(BaseModel):
    num_steps: int
    batch_size: int = 8
    lr: float = 0.01


class Config(BaseModel):
    sample_args: SampleArgs
    name: str | None = None

config_dict = {'sample_args': {'num_steps': 100}}

cfg = Config.model_validate(config_dict)

print(cfg)
# sample_args=SampleArgs(num_steps=100, batch_size=8, lr=0.01) name=None


Config(sample_args={})
# ValidationError: 1 validation error for Config
# sample_args.num_steps
#   Field required [type=missing, input_value={}, input_type=dict]
```

Pydantic will check each field against the given type, including having other pydantic models. It has lots of settings customizing the validation and class.

Pydantic is especially excellent when loading json or yaml files, as it will check *up front* that everything is correct. That stops you having confusing errors halfway through a run, when you discover a field is missing. By default it silently ignores unknown fields, though, such as a misspelled `batch_size`. To get an error for those too, set `model_config = ConfigDict(extra="forbid")` in each class.

```python
from pathlib import Path
import yaml

def load_cfg(path: str | Path) -> Config:
    cfg = yaml.safe_load(Path(path).read_text())
    return Config(**cfg)

```

> [!CAUTION]
> Both pydantic and dataclasses support *default values* for your fields. These are ok to use, but it's a bad idea to ever change defaults. 
> This will retroactively change the meaning of your old config files, and will cause a lot of confusion.



### Exercise

Update `src/train.py` from dataclasses to pydantic. Add some validation (e.g. lr should be greater than 0) and load the config from a yaml file instead of the commandline. Create an example config file and use it.


## yaml

yaml is a very popular file format for storing configuration. It's designed to be easily read and updated in text editors. It gets translated to a nested series of python dict and list objects.

```yaml
name: test

sampler_args:
  num_steps: 20

schedule:
  - progress: 0
    lr: 0.01
  - progress: 50
    lr: 0.005
  - progress: 100
    lr: 0.001
```

Could be loaded into python as:

```python
import yaml

with open("cfg.yaml", "r") as f:
    cfg = yaml.safe_load(f)
```

giving an object like
```python
{
    "name": "test",
    "sampler_args": {
        "num_steps": 20
    },
    "schedule": [
        {
            "progress": 0,
            "lr": 0.01,
        },
        {
            "progress": 50,
            "lr": 0.005,
        },
        {
            "progress": 100,
            "lr": 0.001,
        },
    ]
}
```

yaml has some advanced features, but they are almost never used in practice.

### Exercise

Do the exercise from the pydantic section.

## [tqdm](https://github.com/tqdm/tqdm)

tqdm adds progress bars to ongoing work. It's very simple to use:

```python
from tqdm import tqdm
for i in tqdm(range(10000)):
    ...
```

```
76%|████████████████████████        | 7568/10000 [00:33<00:10, 229.00it/s]
```

Use this liberally. There's nothing worse than running an experiment, discovering it is taking longer than expected, but having no idea if it's worth killing or not.

Some tips:

1) you can import `from tqdm.auto import tqdm`. This behaves identically, but it'll show a nicer display in notebooks and other tools that support it.

2) You can set environment variable `TQDM_DISABLE=1` to disable all tqdm output. This can be useful in situations where the tqdm output starts spamming.

### Exercise

Add tqdm to `src/train.py`. You may want to use the `total` keyword argument of tqdm.


## [ruff](https://docs.astral.sh/ruff/)

ruff is a linter/formatter for python code. It will automatically neaten up your code for you, e.g. standardizing whitespace, ordering imports, etc. [black](https://black.readthedocs.io/en/stable/) is a popular alternative.

While this sounds cosmetic, this is actually pretty important once you start working on a project in collaboration with others. By having consistent formatting, you are less likely to run into merge conflicts and the uniform style will make it easier to read each other's code.

Typically, you'd ask your agent to set up ruff lint and formatter, with a pre-commit hook and github action (so that it runs every time you commit, and github will also check it).

## Huggingface

Hugging face supplies an excellent set of packages for ML work. However, they are often designed around "standard" ML operations, so you may not get as much mileage out of them as you hope.

Huggingface is also a repository for storing datasets, models and other artifacts, you can read more on that in [Publishing Your Project](publishing_your_project.md). 

The key packages to know

* [transformers](https://huggingface.co/docs/transformers/index) - implementations of every open source model architecture. Not the fastest or most flexible, but an excellent common ground
* [datasets](https://huggingface.co/docs/datasets/index) - efficiently load and manipulate large collections of data
* [PEFT](https://huggingface.co/docs/peft/index) - Parameter Efficient Fine Tuning. This integrates LoRA into the transformers library. This is an effective way to fine tune models.
* [accelerate](https://huggingface.co/docs/accelerate/usage_guides/explore) - handles some of the faff around supporting different / multiple devices.


### Exercise

Change `train.py` to load a pre-trained model instead of random weights. Then training is essentially fine tuning and much more effective.

## [TransformerLens](https://transformerlensorg.github.io/TransformerLens/)

Like huggingface transformers, this is a library supplying standard open source models. But the model internals are deliberately exposed in a way that is convenient for inspection and intervention.

This is one of the primary tools used by Mechanistic Interpretability researchers, and will be covered more on a different day of the Iliad Intensive.

Other libraries that are strong for Mechanistic Interpretability include
* [NNsight](https://nnsight.net/) - describe your intervention with python code, then submit it to a cluster
* [SAELens](https://github.com/decoderesearch/SAELens) - transformerlens, but for sparse auto-encoders.
* [pyvene](https://github.com/stanfordnlp/pyvene) - apply interventions to any pytorch module
* [mishax](https://github.com/google-deepmind/mishax) - make targeted edits to any other python package (advanced)

## [Inspect](https://inspect.aisi.org.uk/)

[Inspect](https://inspect.aisi.org.uk/) lets you run evaluations against models. Evaluations are banks of questions designed to check model behaviour. The results are recorded in traces that can be easily viewed and shared.

As inspect can be run against local models as well as inference APIs, it can be used to evaluate the results of experiments too.

## [vLLM](https://docs.vllm.ai/en/stable/)

[vLLM](https://docs.vllm.ai/en/stable/) is an inference engine for LLMs. You'll find it much easier and faster to use than, say, writing python code using huggingface transformers. It supports a variety of model architectures, and supports custom weights and LoRAs. But it doesn't let you intervene or inspect internals, limiting its use for mech interp.

You can use `vllm serve` to expose a standard API for your model. That lets you plug in any other tool, such as inspect.

[ollama](https://ollama.com/) is an alternative to vllm. 

## [LiteLLM](https://docs.litellm.ai/)

[LiteLLM](https://docs.litellm.ai/) gives a consistent routing layer so you can call different model suppliers (e.g. openai, anthropic) without having to write custom code for each one. You can also use [inspect](https://inspect.aisi.org.uk/), which has a [similar feature](https://inspect.aisi.org.uk/models.html#model-api) inside.

[openrouter](https://openrouter.ai/) offers a similar service, but as an API rather than a python package. This saves you from having to make a separate account with each provider, but they charge for this service.

## Further reading

I highly recommend [Tips and Code for Empirical Research Workflows](https://www.alignmentforum.org/posts/6P8GYb4AjtPXx6LLB/tips-and-code-for-empirical-research-workflows) for a more opinionated getting started guide.