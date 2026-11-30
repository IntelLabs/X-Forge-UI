import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { lazy, StrictMode, Suspense, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import { Layout } from "./components/Layout";
import "./index.css";
import { Kernels } from "./pages/Kernels";
import { Runs } from "./pages/Runs";
import { Spinner } from "./components/ui";

// Pages with a code editor load Monaco; keep it out of the tables' first paint.
const NewRun = lazy(() => import("./pages/NewRun").then((m) => ({ default: m.NewRun })));
const RunDetailPage = lazy(() => import("./pages/RunDetail").then((m) => ({ default: m.RunDetailPage })));
const SettingsPage = lazy(() => import("./pages/Settings").then((m) => ({ default: m.SettingsPage })));
const OptimizeModel = lazy(() => import("./pages/OptimizeModel").then((m) => ({ default: m.OptimizeModel })));
const Templates = lazy(() => import("./pages/Templates").then((m) => ({ default: m.Templates })));
const L = (el: ReactNode) => <Suspense fallback={<Spinner />}>{el}</Suspense>;

const queryClient = new QueryClient({
  defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 1 } },
});

const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: "/", element: <Kernels /> },
      { path: "/runs", element: <Runs /> },
      { path: "/runs/:id", element: L(<RunDetailPage />) },
      { path: "/new", element: L(<NewRun />) },
      { path: "/model", element: L(<OptimizeModel />) },
      { path: "/templates", element: L(<Templates />) },
      { path: "/templates/:name", element: L(<Templates />) },
      { path: "/settings", element: L(<SettingsPage />) },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
