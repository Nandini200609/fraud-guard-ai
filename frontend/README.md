# FraudGuard AI frontend
React + TypeScript + Tailwind + Recharts + React Router.

    npm install && npm run dev

**Demo mode:** with `VITE_API_BASE_URL` empty, every service call in `src/services/api.ts` returns tagged sample data from `src/data/demo.ts`, and the UI shows demo badges. Copy `.env.example` to `.env` and set the FastAPI URL to go live; then adjust the endpoint paths (marked TODO) and the form fields in `src/data/formSchema.ts`.
