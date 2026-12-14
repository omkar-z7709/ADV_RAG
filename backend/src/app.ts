import express from "express";
import cors from "cors";

import healthRouter from "./routes/health.routes.js";

const app = express();

// Global middleware
app.use(cors());
app.use(express.json());

// Application routes
app.use(healthRouter);

export default app;
