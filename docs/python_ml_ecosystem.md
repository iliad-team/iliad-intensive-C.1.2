# The Python and ML Ecosystem

Given an empty project, agents often rely on the built in python tooling. But python has a huge amount of packages available. This module introduces some of the common ones.

You don't need to be familiar with many of these. But you should know they exist, so you are prepared to use them if they come up.

Often it's useful to have a common *starting project* with useful tooling pre-installed, so you don't need think about it. You can find a large and very opinionated one at https://github.com/safety-research/safety-tooling/.


## Package management: [uv](https://docs.astral.sh/uv/)

To install any python package, you need a package manager. The built in one is pretty bad, nearly everyone uses a tool called uv instead. It's very fast, has a good design, and has every feature you might need.

All the code in this repository is designed for use with `uv`. You can tell because there is a `pyproject.toml` file detailing dependencies and uv config, and a `uv.lock` recording the exact package versions I used when I set things up. You usually don't need to touch these files directly, uv will manage them.

### Exercise

This repo is already set up with `uv` and you used it when following the [setup](setup.md) instructions. Try adding/removing some packages.

## Secrets management: [dotenv](https://pypi.org/project/python-dotenv/)

Often, you'll need to grant your software permission to do something on your behalf. The most common way of doing this is by API keys. These are secret strings that operate a bit like passwords - any software that posses the key can act on your behalf in some way. They are sometimes configurable to limit the extent of permissions granted. Examples include HF_TOKEN for saving/loading data with huggingface, and OPENAI_API_KEY for connecting to OpenAI's models.

Obviously, putting these strings inside your code would be a bad idea - when you publish on github, you'll be sharing your seecret to the world!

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
```


> [!NOTE]
> I've only really scratched the surface of security concerns here. Please speak to a professional if you have a greater need to protect things.

### Exercise

[TODO]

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

In the first case, `cfg` is a `dict`. Dicts are a very convient way of storing data. But they are too flexible - an agent sees them, and it cannot be certain what the dict is going to contain. What you need is a way to declare exactly what cfg can and cannot contain. Then any code using it needs to have far fewer checks, and additionally, anyone reading the code (human or agent) will be able to easily figure out what data is available without having to read a lot of code.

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

# dataclasses come with may handy features
print(sample_args)
# Prints "SampleArgs(num_steps=100, batch_size=8, lr=0.01)"
```

The dataclass will check that there are no extra fields and fill in any missing default values.

You can add `: int` after a field to hint that it contains an int, but dataclasse will not actually check this. This makes dataclass somewhat awkward for nested classes.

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

Pydantic is especially excellent when loading json or yaml files, as it will check *up front* that everything is correct. That stops you having confusing errors halfway through a run, when you discover a field is missing.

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
    "name": "test"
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

### Exericse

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

2) You can set enviroment variable `TQDM_DISABLE=1` to disable all tqdm output. This can be useful in situations where the tqdm output starts spamming.

### Exercise

Add tqdm to `src/train.py`. You may want to use the `count` keyword argument of tqdm.


## [ruff](https://docs.astral.sh/ruff/)

ruff is a linter/formatter for python code. It will automatically neaten up your code for you, e.g. standardizing whitespace, ordering imports, etc. [black](https://black.readthedocs.io/en/stable/) is a popular alternative.

While this sounds cosmetic, this is actually pretty important once you start working on a project with collaboration with others. By having consistent formatting, you are less likely to run into merge conflicts and the uniform style will make it easier to read each others code.

Typically, you'd ask your agent to set up ruff lint and formater, with a pre-commit hook and github action (so that it runs every time you commit, and github will also check it).


## Further reading


I highly recommend [Tips and Code for Empirical Research Workflows](https://www.alignmentforum.org/posts/6P8GYb4AjtPXx6LLB/tips-and-code-for-empirical-research-workflows) for a more opinionated getting started guide.