
# Publishing Your Project

Your paper is written up, but you'd like to make sure others can use what you've got. This module gives a short checklist of tooling to make this smooth.

Contents:

- [Publishing Code](#publishing-code)
- [Publishing Data](#publishing-data)
- [Publishing Website](#publishing-website)

## Publishing Code

Github is used almost ubiquitously. As you are probably already using this for your own work, there's not much to do beyond polishing the repo.

### Check the author

You should have git configured with a reasonable username and email. These are publicly visible.

```
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

If you didn't remember to do this, you'll need to do a "history rewriting" operation on git to update it retrospectively.

### Adding a README

Add a README.md. This file is the first document shown to new users, so it should open with the name and purpose of the project. Then (ideally) include a section on how to get started, any useful commands, and a link to anything relevant. `.md` files are Markdown files, they are text files with some simple formatting options.

### License

Merely publishing code is called "source available". Typically you'd also include a LICENSE file to give permission for others to use, reproduce and modify the code. Popular options are:

* [MIT License](https://opensource.org/license/mit) - Maximally permissive, as long as users include the license and attribution. [Unlicense](https://unlicense.org/) goes even further
* [GPL License](https://opensource.org/license/gpl-3.0) - Widely used for software projects, this license requires modifications are also GPL Licensed. Not recommended for research code.
* [No License](https://choosealicense.com/no-permission/) - this is the default if you don't supply anything. But it's worth spelling out in your README, as most users are not familiar with the relevant law.

### Secrets

Do not include any personal or secret information in your repository. It can be read from past commits, even if you've subsequently deleted it.

Instead put secrets in a `.env` file as described in the [dotenv section of Python Tooling](python_ml_ecosystem.md). List `.env` in  `.gitignore` to avoid accidentally including it. Include a `.env.example` file that contains the same keys, but no actual values.

### Readability

Now is a good time to clean up the project. 
* Move the python files to a `src` directory or folder named after the project. Organize most other files into subdirectories
* Run `uv sync` to check your project's dependencies are correctly set up
* Configure and run `ruff` as described in [Python Tooling](python_ml_ecosystem.md)

### Anonymization

For peer review, it's often not safe to link to a github repo. The simplest solution is to use tools like https://anonymous.4open.science/ which will host a redacted copy you can link to.

## Publishing Data

Do not use git or github for publishing any large files. It is not designed for this, and will swiftly cause problems. Instead, use huggingface. Huggingface has generous free limits for uploads, and comes with a neat web interface for exploring your uploaded data.

It's fine to include config files in git as they are often small. But you should usually also copy any config files and save them with the data generated from them - this acts as a useful record of the generation process.

### Publishing Models

pytorch models can be saved with [`torch.save`](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). torch.save is convenient, but janky, and slow. Consider using safetensors for larger models. transformer models can be saved with `save_pretrained`. This records a bit more data than torch's default and uses safetensors, and is intended to be used with `from_pretrained` (though the weights can be loaded directly too).

If you want resumable checkpoints, you'll also need to save optimizer state, and any additional state of your program.

Consider adding a [Model Card](https://huggingface.co/docs/hub/en/model-cards) with some details of your model. Or at least a README with a link to your source code repo / write up.

### Publishing Datasets

Most python libraries support publishing directly to Huggingface, and agents will usually do the right thing. For larger datasets, ensure you are uploading Parquet files, not a text format like csv.


## Publishing Website

It's perfectly fine to not have a website. Consider chucking a few `.md` files in your github repo, and call it a day. That's what you are reading now!

But sometimes you want more presentation than that. Building complex web applications is out of scope, and can get quite involved, but here are some hosting options that can get you off the ground quickly.

## [github pages](https://docs.github.com/en/pages)

Seeing as you already have github set up, this is your simplest option. It is designed for static sites i.e. the site is just a collection of files that the browser loads and displays. This is suitable for blogs, articles. You can even host locally interactive content such as charts with widgets or scrollable content. But it becomes awkward for more complex sites that want to save stuff as well as load.

Using github pages is pretty straightforward - you create a separate repo, and github will host the files in main branch verbatim for you, if you add an empty file called `.nojekyll`. Their docs talk a lot about tooling, like Jekyll, to create the website, but I recommend getting an agent to make what you like directly, they are very strong in this domain.

## [netlify](https://www.netlify.com/)

Netlify also monitors a github repo and publishes changes to a website. But the sites can have steps involved in publishing, and can have **backend** services such as storing data or doing processing.

Use this when you reach the limits of a static site.

## [huggingface spaces](https://huggingface.co/docs/hub/spaces)

I'm not such a huge fan of this approach, but they are probably the easiest host to use if you wish to host an ugly web application that is fully written in python.
