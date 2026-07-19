# Employee Monitoring Frontend (Vite + React + TypeScript)

Production-focused frontend for the v2.0 employee monitoring backend.

## What This Frontend Includes

- Video upload and analysis trigger flow
- Metrics dashboard comparing v1.0 vs v2.0 improvements
- Frame-by-frame analysis with state and confidence visualization
- Report generator with downloadable analysis summary
- Zustand-powered state store for analysis data
- API client aligned with backend endpoints
- ESLint + Vitest test setup

## Backend Compatibility

The frontend expects these backend routes:

- `POST /api/upload-video`
- `POST /api/analyze-video`
- `GET /api/deployment-report`
- `GET /api/improvement-plan`
- `GET /api/results/:videoId`
- `POST /api/generate-report/:videoId`

Set backend URL through env:

```bash
VITE_API_BASE_URL=http://localhost:8000
```

Use the provided `.env.example` as template.

## Scripts

- `npm run dev`: start dev server
- `npm run build`: type-check + production build
- `npm run preview`: preview production bundle
- `npm run lint`: run ESLint
- `npm run test`: run Vitest once
- `npm run test:watch`: run Vitest in watch mode

## Quick Start

```bash
npm install
npm run dev
```

## Testing and Improvements Coverage

- Store-level tests validate baseline and improved metrics logic.
- Dashboard and reports visualize v2.0 improvements:
- Confidence filtering
- Ensemble voting support
- Temporal smoothing impact
- Reduced anomaly/false-positive projections

## Build Status

- TypeScript build: passing
- Vite production build: passing
- ESLint: passing
