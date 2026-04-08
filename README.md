# Sasmit's Blog

Personal learning notes and technical write-ups, built with [Hugo](https://gohugo.io/) and the [PaperMod](https://github.com/adityatelange/hugo-PaperMod) theme.

**Live site:** [https://sasopsy.github.io/sasmitblog/](https://sasopsy.github.io/sasmitblog/)

## Local preview

```bash
git submodule update --init --recursive
hugo server -D
```

Open the URL Hugo prints (usually `http://localhost:1313/`). Use `-D` to include draft posts.

## Build

```bash
hugo --gc --minify
```

Output is written to `public/`. Deployment to GitHub Pages is handled by `.github/workflows/hugo.yaml` on push to `main`.
