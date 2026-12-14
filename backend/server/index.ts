import "dotenv/config";
import { createServer } from "node:http";

import app from "../src/app.js";

const PORT = Number(process.env.PORT) || 3000;

const server = createServer(app);

server.listen(PORT, "0.0.0.0", () => {
  console.log(`HTTP server running on port ${PORT}`);
});
