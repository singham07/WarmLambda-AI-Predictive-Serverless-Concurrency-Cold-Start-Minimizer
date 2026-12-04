# Frontend

The frontend is a React and Vite application. Its source, dependencies,
development scripts, and public assets are contained in this directory.

```text
frontend/
├── public/       # Favicon and static public assets
├── scripts/      # Design constraint checks
└── src/
    ├── lib/      # API client, formatting, history, and plan helpers
    ├── pages/    # Dashboard, results, method, privacy, terms, and 404 pages
    └── styles/   # Design tokens, base rules, and reusable components
```

Run the development server from this directory with `npm run dev`. The app uses
`VITE_API_URL` when set and otherwise connects to the local backend at
`http://localhost:8000`. Run `npm run check` and `npm run build` before sharing
a production build. To copy a production build into FastAPI's static directory,
use `npm run build:api`.
