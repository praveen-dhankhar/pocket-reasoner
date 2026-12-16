# Pocket Reasoner web demo

Runs Run B (q4f16_1, MLC) fully in the browser with WebLLM on WebGPU (docs/08).

```bash
npm install
npm run dev      # needs VITE_MODEL_URL, see below
npm run build    # production build; reads .env.production
```

`VITE_MODEL_URL` says where the weights are:

- **Deployed:** the public Hub repo, set in `.env.production`.
- **Local test before uploading:** download the MLC folder from the Kaggle `mlc` kernel into
  `build/mlc/`, then

  ```bash
  M=pocket-reasoner-0.6b-runB-q4f16_1-MLC
  mkdir -p web/local-models/$M/resolve
  ln -sfn ../../../../build/mlc/$M web/local-models/$M/resolve/main
  echo "VITE_MODEL_URL=/$M/resolve/main/" > web/.env.development.local
  ```

  WebLLM only accepts a model URL that contains `/resolve/<branch>/` (it appends `resolve/main/`
  otherwise), hence the folder layout. `local-models/` is served by `npm run dev` only and
  never copied into `dist/`; both it and the `.local` env file are git-ignored.
