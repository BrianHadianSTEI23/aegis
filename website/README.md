# Academic Project Website — Project 1 (`aegis`)

This repository's GitHub Pages site is configured to deploy directly from `main` branch root (`/`):
- Live URL: `https://brianhadianstei23.github.io/aegis/`
- Entry point: `../index.html` (with `../.nojekyll` for direct static serving of `paper/build/paper.pdf` and `website/assets/`)
- Static assets: `assets/css/style.css`, `assets/js/main.js`, `assets/images/fig*.png`

## Local Preview

```bash
cd /home/brian-hadian/vs-code-data/Python/aegis
python3 -m http.server 8000
# Open http://localhost:8000/
```
